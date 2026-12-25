"""Comprehensive automated tests & 720p NV12 benchmark for GestureVoice Virtual Camera.

Covers Part 9 & Part 10 scenarios: start/stop, rapid cycles, missing driver error state,
device-in-use contention, aspect-ratio cover-crop, invalid frame recovery, AI Background
Replacement, Invisibility Cloak, AI Auto Framing, voice commands, 4-state UI badges,
bounded latest-frame threaded delivery, shutdown cleanup, and 720p FPS/latency/memory.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gesturevoice.services.auto_framing_engine import AutoFramingEngine, FaceBox
from gesturevoice.services.background_engine import BackgroundReplacementEngine
from gesturevoice.services.invisibility_engine import InvisibilityEngine
from gesturevoice.services.virtual_camera import (
    _FRAME_HEADER_SIZE,
    _STATE_READY,
    _QueueHeader,
    OBSVirtualCamOutput,
    VirtualCamStatus,
    _fit_frame_aspect,
    get_obs_virtualcam_dll_path,
    is_obs_virtualcam_installed,
)
from gesturevoice.services.voice_intents import grammar_phrases, parse_voice_intent

TEST_MAP_NAME = "OBSVirtualCamVideo_GestureVoiceUnitTest"


def _make_720p_frame(color: tuple[int, int, int] = (40, 120, 210)) -> np.ndarray:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = color
    cv2.rectangle(frame, (100, 100), (400, 350), (220, 240, 255), -1)
    return frame


class TestVirtualCameraCore(unittest.TestCase):
    """Core start/stop, error handling, aspect ratio, and resource cleanup tests."""

    def test_01_and_02_start_send_verify_shared_memory_and_stop(self) -> None:
        """Scenarios 1, 2 & 12: Start, write NV12 frame into ring buffer, stop & release."""
        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP_NAME):
            vcam = OBSVirtualCamOutput(1280, 720, 30)
            ok, msg = vcam.start(1280, 720, 30, require_driver=False, threaded=False)
            self.assertTrue(ok, msg)
            self.assertEqual(vcam.state, "live")
            self.assertTrue(vcam.active)

            frame = _make_720p_frame()
            self.assertTrue(vcam.send_rgb(frame))
            st = vcam.status()
            self.assertEqual(st.state, "live")
            self.assertEqual(st.width, 1280)
            self.assertEqual(st.height, 720)
            self.assertEqual(st.frames_sent, 1)

            # Inspect shared memory from an external reader's perspective
            mm = mmap.mmap(-1, ctypes.sizeof(_QueueHeader), tagname=TEST_MAP_NAME, access=mmap.ACCESS_READ)
            try:
                hdr = _QueueHeader.from_buffer_copy(mm.read(ctypes.sizeof(_QueueHeader)))
                self.assertEqual(hdr.state, _STATE_READY)
                self.assertEqual(hdr.cx, 1280)
                self.assertEqual(hdr.cy, 720)
                self.assertEqual(hdr.type, 0)
                self.assertGreaterEqual(hdr.read_idx, 1)
            finally:
                mm.close()

            vcam.stop()
            self.assertEqual(vcam.state, "off")
            self.assertFalse(vcam.active)

            # Verify OS shared-memory handle is completely released
            h = ctypes.windll.kernel32.OpenFileMappingW(0x0004, False, TEST_MAP_NAME)
            self.assertEqual(h, 0, "Shared memory handle leaked after stop()")

    def test_03_rapid_start_stop_cycles(self) -> None:
        """Scenario 3: Starting and stopping 10 times repeatedly with zero leaks."""
        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP_NAME):
            vcam = OBSVirtualCamOutput()
            frame = _make_720p_frame()
            for _ in range(10):
                ok, msg = vcam.start(1280, 720, 30, require_driver=False, threaded=True)
                self.assertTrue(ok, msg)
                self.assertTrue(vcam.submit_rgb(frame))
                vcam.stop()
                self.assertEqual(vcam.state, "off")

    def test_04_backend_unavailable_refuses_fake_live(self) -> None:
        """Scenario 4: Missing OBS Virtual Camera driver transitions to ERROR (never false LIVE)."""
        with (
            mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP_NAME),
            mock.patch("gesturevoice.services.virtual_camera.is_obs_virtualcam_installed", return_value=False),
        ):
            vcam = OBSVirtualCamOutput()
            ok, msg = vcam.start(1280, 720, 30, require_driver=True)
            self.assertFalse(ok)
            self.assertFalse(vcam.active)
            self.assertEqual(vcam.state, "error")
            self.assertIn("obsproject.com", msg.lower())

    def test_05_device_already_in_use_contention(self) -> None:
        """Contention: Second instance cannot hijack an active Virtual Camera mapping."""
        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP_NAME):
            vcam1 = OBSVirtualCamOutput()
            vcam2 = OBSVirtualCamOutput()
            ok1, _ = vcam1.start(1280, 720, 30, require_driver=False)
            self.assertTrue(ok1)
            try:
                ok2, msg2 = vcam2.start(1280, 720, 30, require_driver=False)
                self.assertFalse(ok2)
                self.assertEqual(vcam2.state, "error")
                self.assertIn("already in use", msg2.lower())
                # First stream remains healthy
                self.assertTrue(vcam1.send_rgb(_make_720p_frame()))
            finally:
                vcam2.stop()
                vcam1.stop()

    def test_aspect_ratio_preservation_and_invalid_frame_recovery(self) -> None:
        """4:3 input is cover-cropped to 16:9 without stretching; repeated bad frames trigger ERROR."""
        # Draw a square in center of a 4:3 frame (640x480)
        src_4_3 = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(src_4_3, (270, 190), (370, 290), (255, 255, 255), -1)  # 100x100 square
        fitted = _fit_frame_aspect(src_4_3, 1280, 720)
        self.assertEqual(fitted.shape, (720, 1280, 3))
        ys, xs = np.where(fitted[:, :, 0] > 128)
        box_w = int(xs.max() - xs.min())
        box_h = int(ys.max() - ys.min())
        # Square must remain ~1:1 (ratio ~1.0, NOT stretched to 1.33!)
        self.assertAlmostEqual(box_w / max(1, box_h), 1.0, delta=0.05)

        # Repeated invalid frames transition Virtual Cam safely to ERROR
        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP_NAME):
            vcam = OBSVirtualCamOutput()
            ok, _ = vcam.start(1280, 720, 30, require_driver=False)
            self.assertTrue(ok)
            try:
                bad_frame = np.zeros((10, 10), dtype=np.uint8)  # 2D grayscale -> invalid
                for _ in range(5):
                    self.assertFalse(vcam.send_rgb(bad_frame))
                self.assertEqual(vcam.state, "error")
                self.assertFalse(vcam.active)
            finally:
                vcam.stop()


class TestVirtualCameraIntegrations(unittest.TestCase):
    """Scenarios 6, 7, 8, 11 & UI/Voice integration tests."""

    def test_06_07_08_ai_effects_streaming_integration(self) -> None:
        """Scenarios 6, 7 & 8: Stream AI Background Replacement, Invisibility Cloak, and Auto Framing."""
        frame = _make_720p_frame()
        bg = BackgroundReplacementEngine()
        inv = InvisibilityEngine()
        af = AutoFramingEngine(detect_fn=lambda _: [FaceBox(0.35, 0.30, 0.14, 0.15)])
        af.set_mode("single")

        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP_NAME):
            vcam = OBSVirtualCamOutput()
            ok, msg = vcam.start(1280, 720, 30, require_driver=False)
            self.assertTrue(ok, msg)
            try:
                # 6. Switch AI Background modes while streaming
                bg.set_blur("medium")
                out_blur, _ = bg.apply(frame)
                self.assertTrue(vcam.send_rgb(out_blur))

                bg.set_remove_background((0, 255, 0))
                out_rem, _ = bg.apply(frame)
                self.assertTrue(vcam.send_rgb(out_rem))

                # 7. Activate Invisibility Cloak while streaming
                inv.start_background_capture(countdown_s=0.0)
                for _ in range(9):
                    inv.apply(frame)
                inv.set_enabled(True)
                out_inv, inv_st = inv.apply(frame)
                self.assertTrue(inv_st.enabled)
                self.assertTrue(vcam.send_rgb(out_inv))

                # 8. Activate AI Auto Framing while streaming
                out_af, af_st = af.apply(frame)
                self.assertTrue(af_st.enabled)
                self.assertTrue(vcam.send_rgb(out_af))

                self.assertEqual(vcam.status().frames_sent, 4)
            finally:
                vcam.stop()
                af.close()
                inv.close()
                bg.close()

    def test_voice_commands_and_4state_ui(self) -> None:
        """Voice commands parse cleanly & CameraViewCard renders OFF/STARTING/LIVE/ERROR badges."""
        grammar = {p.lower() for p in grammar_phrases()}
        self.assertEqual(parse_voice_intent("start virtual camera").action, "vcam_on")
        self.assertEqual(parse_voice_intent("stop virtual camera").action, "vcam_off")
        self.assertIn("start virtual camera", grammar)
        self.assertIn("stop virtual camera", grammar)

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from gesturevoice.state import AppController
        from gesturevoice.ui.widgets.camera_view import CameraViewCard

        app = QApplication.instance() or QApplication([])
        ctrl = AppController()
        card = CameraViewCard(ctrl)

        for state, expected_badge in [
            ("off", "Virtual Cam: OFF"),
            ("starting", "Virtual Cam: STARTING"),
            ("live", "Virtual Cam: LIVE"),
            ("error", "Virtual Cam: ERROR"),
        ]:
            ctrl.handle_virtual_cam_telemetry(
                VirtualCamStatus(
                    state=state,  # type: ignore[arg-type]
                    active=(state == "live"),
                    backend_available=True,
                    fps=30.0 if state == "live" else 0.0,
                    error="Simulated error" if state == "error" else "",
                )
            )
            self.assertEqual(card.vcam_state_badge.text(), expected_badge)

        card.close()
        app.processEvents()


class TestVirtualCameraPerformance(unittest.TestCase):
    """Scenario 10: Long-running 720p NV12 throughput, latency, frame drops, and memory stability."""

    def test_10_long_running_720p_nv12_benchmark(self) -> None:
        """Measure actual 720p NV12 FPS, per-frame latency, drops, and tracemalloc delta."""
        frame = _make_720p_frame()
        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP_NAME):
            vcam = OBSVirtualCamOutput(1280, 720, 30)
            ok, msg = vcam.start(1280, 720, 30, require_driver=False, threaded=False)
            self.assertTrue(ok, msg)
            try:
                # Warmup
                for _ in range(5):
                    vcam.send_rgb(frame)

                tracemalloc.start()
                snap0 = tracemalloc.take_snapshot()
                n_frames = 180
                latencies_ms: list[float] = []
                t0 = time.perf_counter()
                for _ in range(n_frames):
                    ts = time.perf_counter()
                    self.assertTrue(vcam.send_rgb(frame))
                    latencies_ms.append((time.perf_counter() - ts) * 1000.0)
                elapsed = time.perf_counter() - t0
                snap1 = tracemalloc.take_snapshot()
                tracemalloc.stop()

                fps = n_frames / max(1e-6, elapsed)
                avg_ms = sum(latencies_ms) / len(latencies_ms)
                p95_ms = float(np.percentile(latencies_ms, 95))
                diff_mb = sum(s.size_diff for s in snap1.compare_to(snap0, "lineno")) / (1024.0 * 1024.0)

                print(
                    f"\n[720p VCAM BENCHMARK] Sync NV12 Ring Write ({n_frames} frames): "
                    f"avg={avg_ms:.2f} ms, p95={p95_ms:.2f} ms ({fps:.1f} FPS) | "
                    f"drops={vcam.status().frames_dropped} | tracemalloc delta={diff_mb:+.3f} MB"
                )
                print(
                    f"[SYSTEM DRIVER CHECK] OBS Virtual Camera installed={is_obs_virtualcam_installed()} "
                    f"| DLL={get_obs_virtualcam_dll_path()}"
                )
                self.assertGreater(fps, 60.0)
                self.assertLess(abs(diff_mb), 2.0)
            finally:
                vcam.stop()

            # Also test threaded bounded latest-frame writer under bursty load
            ok_t, msg_t = vcam.start(1280, 720, 30, require_driver=False, threaded=True)
            self.assertTrue(ok_t, msg_t)
            try:
                t_start = time.perf_counter()
                for _ in range(60):
                    vcam.submit_rgb(frame)
                submit_ms = (time.perf_counter() - t_start) * 1000.0
                time.sleep(0.15)
                st_t = vcam.status()
                print(
                    f"[720p VCAM BENCHMARK] Async Bounded Latest-Frame Submit (60 burst frames): "
                    f"caller_total={submit_ms:.2f} ms ({submit_ms/60.0:.3f} ms/call) | "
                    f"sent={st_t.frames_sent}, dropped_stale={st_t.frames_dropped}"
                )
                self.assertLess(submit_ms, 50.0, "submit_rgb blocked caller thread")
                self.assertGreater(st_t.frames_sent, 0)
            finally:
                vcam.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
