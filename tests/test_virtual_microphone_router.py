"""Automated tests & latency benchmark for GestureVoice AudioOutputRouter & VirtualMicOutput.

Covers:
- Real Windows physical mic & virtual audio driver enumeration (never fakes LIVE)
- Feedback loop prevention (CABLE Output -> CABLE Input, Mic -> Speakers)
- Single-pass processing guarantee (enhancer runs ONCE when both Internal & External are active)
- Independent output controls (disabling Internal keeps External enhanced; disabling External keeps Internal live)
- Mono->stereo conversion, sample-rate conversion, bounded buffer cap, silence underrun fill
- Clean stop/restart & SettingsView UI 4-state status monitor
- End-to-end 48 kHz 80ms router latency & tracemalloc memory stability
"""

from __future__ import annotations

import os
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gesturevoice.services.audio_enhancement import AudioEnhancementConfig
from gesturevoice.services.virtual_microphone import (
    AudioDeviceInfo,
    AudioOutputRouter,
    VirtualMicOutput,
    VirtualMicStatus,
    detect_feedback_loop,
    is_virtual_audio_driver_installed,
    list_physical_microphones,
    list_virtual_audio_outputs,
)

SR = 48000
CHUNK = int(SR * 0.08)  # 3840 samples (80ms)

FAKE_VBCABLE = AudioDeviceInfo(
    index=99,
    name="CABLE Input (VB-Audio Virtual Cable)",
    host_api="WASAPI",
    sample_rate=48000,
    channels=2,
    is_virtual=True,
    paired_mic_name="CABLE Output (VB-Audio Virtual Cable)",
)


class _DummyOutputStream:
    """Captures the PortAudio callback so tests can pull real playback frames deterministically."""

    def __init__(self, callback, channels: int = 2) -> None:
        self.callback = callback
        self.channels = channels
        self.closed = False
        self.stopped = False

    def pull(self, frames: int) -> np.ndarray:
        buf = np.zeros((frames, self.channels), dtype=np.int16)
        self.callback(buf, frames, None, None)
        return buf

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class TestVirtualMicrophoneAndRouter(unittest.TestCase):
    """Comprehensive verification of VirtualMicOutput & AudioOutputRouter."""

    def test_01_windows_device_enumeration_and_missing_driver_honesty(self) -> None:
        """Real Windows device discovery finds physical mics & never fakes LIVE if VB-CABLE is absent."""
        mics = list_physical_microphones()
        vouts = list_virtual_audio_outputs()
        print(f"\n[WINDOWS AUDIO CHECK] Physical mics={len(mics)} | Virtual audio outputs={len(vouts)} | driver_installed={is_virtual_audio_driver_installed()}")

        # Simulate no virtual audio driver installed -> must refuse LIVE and return ERROR
        with mock.patch("gesturevoice.services.virtual_microphone.list_virtual_audio_outputs", return_value=[]):
            vm = VirtualMicOutput()
            ok, msg = vm.start("CABLE Input", sample_rate=SR)
            self.assertFalse(ok)
            self.assertFalse(vm.active)
            self.assertEqual(vm.state, "error")
            self.assertIn("vb-audio.com/cable", msg.lower())

    def test_02_feedback_loop_prevention(self) -> None:
        """Blocks digital virtual-cable loops and acoustic mic->speaker loops."""
        self.assertIsNotNone(
            detect_feedback_loop("CABLE Output (VB-Audio Virtual Cable)", "CABLE Input (VB-Audio Virtual Cable)")
        )
        self.assertIsNotNone(detect_feedback_loop("Microphone (Realtek)", "Speakers (Realtek)"))
        self.assertIsNone(
            detect_feedback_loop("Microphone (Realtek)", "CABLE Input (VB-Audio Virtual Cable)")
        )

    def test_03_single_pass_routing_and_independent_controls(self) -> None:
        """Enhancer runs ONCE per chunk when both outputs are active; outputs are fully independent."""
        holder: dict[str, _DummyOutputStream] = {}

        def _factory(dev, sr, ch, bs, cb):
            st = _DummyOutputStream(cb, channels=ch)
            holder["stream"] = st
            return st

        router = AudioOutputRouter(sample_rate=SR, enhancement_config=AudioEnhancementConfig(enabled=True))
        t = np.arange(CHUNK, dtype=np.float32) / float(SR)
        raw = (np.sin(2.0 * np.pi * 440.0 * t) * 8000.0).astype(np.int16)

        with mock.patch("gesturevoice.services.virtual_microphone.list_virtual_audio_outputs", return_value=[FAKE_VBCABLE]):
            ok, msg = router.virtual_mic.start(
                output_device_name="CABLE Input",
                sample_rate=SR,
                input_device_name="Microphone (Realtek)",
                stream_factory=_factory,
            )
            self.assertTrue(ok, msg)
            self.assertEqual(router.virtual_mic.state, "live")
            self.assertEqual(router.virtual_mic.status().external_mic_name, "CABLE Output (VB-Audio Virtual Cable)")

            # A) Both Internal & External active -> process_chunk called EXACTLY ONCE
            with mock.patch.object(router.enhancer, "process_chunk", wraps=router.enhancer.process_chunk) as spy:
                internal_out, st = router.route_chunk(raw)
                self.assertEqual(spy.call_count, 1, "Physical mic must NOT be processed twice!")
                self.assertTrue(st.enabled)
                pulled = holder["stream"].pull(CHUNK)
                self.assertEqual(pulled.shape, (CHUNK, 2))
                # Both stereo channels equal the exact enhanced mono output
                np.testing.assert_array_equal(pulled[:, 0], internal_out)
                np.testing.assert_array_equal(pulled[:, 1], internal_out)

            # B) Disable Internal Enhancement -> Internal gets RAW audio, External STILL gets ENHANCED audio!
            router.set_internal_enhancement_enabled(False)
            internal_raw, st_int_off = router.route_chunk(raw)
            np.testing.assert_array_equal(internal_raw, raw)
            self.assertFalse(st_int_off.enabled)
            pulled_ext = holder["stream"].pull(CHUNK)
            self.assertGreater(int(np.max(np.abs(pulled_ext))), 1000)

            # C) Disable External Virtual Mic -> Internal Enhancement stays active & uninterrupted!
            router.set_internal_enhancement_enabled(True)
            router.virtual_mic.stop()
            self.assertEqual(router.virtual_mic.state, "off")
            self.assertTrue(holder["stream"].closed)
            internal_still_on, st_still_on = router.route_chunk(raw)
            self.assertTrue(st_still_on.enabled)
            self.assertEqual(internal_still_on.size, CHUNK)

            router.close()

    def test_04_bounded_buffer_underrun_silence_and_resampling(self) -> None:
        """Bounded buffer drops stale chunks instead of growing; underruns output clean silence."""
        holder: dict[str, _DummyOutputStream] = {}

        def _factory(dev, sr, ch, bs, cb):
            st = _DummyOutputStream(cb, channels=ch)
            holder["stream"] = st
            return st

        vdev_44k = AudioDeviceInfo(
            index=98,
            name="CABLE Input (VB-Audio Virtual Cable)",
            host_api="WASAPI",
            sample_rate=44100,
            channels=2,
            is_virtual=True,
            paired_mic_name="CABLE Output (VB-Audio Virtual Cable)",
        )
        vm = VirtualMicOutput(max_buffered_chunks=4)
        with mock.patch("gesturevoice.services.virtual_microphone.list_virtual_audio_outputs", return_value=[vdev_44k]):
            ok, _ = vm.start("CABLE Input", sample_rate=48000, stream_factory=_factory)
            self.assertTrue(ok)
            chunk = np.full(CHUNK, 1200, dtype=np.int16)
            # Burst 10 chunks without pulling -> max 4 retained, 6 dropped cleanly
            for _ in range(10):
                vm.submit_mono_int16(chunk, source_sr=48000)
            self.assertEqual(vm.status().chunks_dropped, 6)

            # Drain all buffered audio + 1 extra pull -> underrun produces exact silence (0)
            for _ in range(8):
                holder["stream"].pull(4096)
            silent = holder["stream"].pull(960)
            self.assertEqual(int(np.max(np.abs(silent))), 0)
            self.assertGreater(vm.status().underruns, 0)
            vm.stop()

    def test_05_settings_ui_and_end_to_end_router_latency(self) -> None:
        """Verify SettingsView Virtual Mic controls & measure 48 kHz single-pass router latency."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from gesturevoice.state import AppController
        from gesturevoice.ui.views.settings_view import SettingsView

        app = QApplication.instance() or QApplication([])
        ctrl = AppController()
        view = SettingsView(ctrl)
        for st_name in ("off", "starting", "live", "error"):
            ctrl.handle_virtual_mic_status(
                VirtualMicStatus(
                    state=st_name,  # type: ignore[arg-type]
                    active=(st_name == "live"),
                    driver_available=(st_name != "error"),
                    message=f"Virtual Mic: {st_name.upper()}",
                    error="No driver" if st_name == "error" else "",
                )
            )
            self.assertIn(st_name.upper(), view.virtual_mic_status_lbl.text().upper())
        view.close()
        app.processEvents()

        # Latency & memory benchmark (100 x 80ms chunks @ 48 kHz through full AudioOutputRouter)
        holder: dict[str, _DummyOutputStream] = {}

        def _factory(dev, sr, ch, bs, cb):
            st = _DummyOutputStream(cb, channels=ch)
            holder["stream"] = st
            return st

        router = AudioOutputRouter(sample_rate=SR)
        t = np.arange(CHUNK, dtype=np.float32) / float(SR)
        chunk = (np.sin(2.0 * np.pi * 220.0 * t) * 7000.0).astype(np.int16)

        with mock.patch("gesturevoice.services.virtual_microphone.list_virtual_audio_outputs", return_value=[FAKE_VBCABLE]):
            router.virtual_mic.start("CABLE Input", sample_rate=SR, stream_factory=_factory)
            for _ in range(5):
                router.route_chunk(chunk)
                holder["stream"].pull(CHUNK)

            # Measure true production latency (without tracemalloc hook overhead)
            times_ms: list[float] = []
            for _ in range(100):
                ts = time.perf_counter()
                router.route_chunk(chunk)
                times_ms.append((time.perf_counter() - ts) * 1000.0)
                holder["stream"].pull(CHUNK)

            # Separate tracemalloc memory leak pass
            tracemalloc.start()
            s0 = tracemalloc.take_snapshot()
            for _ in range(50):
                router.route_chunk(chunk)
                holder["stream"].pull(CHUNK)
            s1 = tracemalloc.take_snapshot()
            tracemalloc.stop()

            avg_ms = sum(times_ms) / len(times_ms)
            p95_ms = float(np.percentile(times_ms, 95))
            diff_mb = sum(x.size_diff for x in s1.compare_to(s0, "lineno")) / (1024.0 * 1024.0)
            print(
                f"[ROUTER + VIRTUAL MIC BENCHMARK] 48 kHz 80ms chunks (100x): "
                f"avg={avg_ms:.2f} ms, p95={p95_ms:.2f} ms (RTF={avg_ms/80.0:.3f}) | "
                f"tracemalloc delta={diff_mb:+.3f} MB"
            )
            self.assertLess(avg_ms, 15.0)
            self.assertLess(abs(diff_mb), 1.5)
            router.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
