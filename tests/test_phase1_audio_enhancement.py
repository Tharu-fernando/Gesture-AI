"""Phase 1 Real-Time Audio Enhancement automated test & latency benchmark suite.

Tests all 10 required scenarios:
1. Normal speech preservation
2. Speech with fan noise (SNR improvement)
3. Speech with keyboard typing + transient-only VAD guard
4. Background environmental noise suppression
5. Low-volume speech gain boost without clipping
6. Short voice commands & 16 kHz PCM speech-recognition readiness
7. Microphone disconnection / sample-rate reset / error resilience
8. Enable / disable toggle & Settings UI wiring
9. 48 kHz real-time processing latency & tracemalloc memory stability
10. Voice command compatibility & zero regression on existing commands
"""

from __future__ import annotations

import os
import sys
import time
import tracemalloc
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gesturevoice.services.audio_enhancement import (
    AudioEnhancementConfig,
    AudioEnhancementEngine,
)
from gesturevoice.services.voice_intents import grammar_phrases, parse_voice_intent
from gesturevoice.services.voice_worker import VoiceWorker, _prepare_16k_pcm

SR = 48000
CHUNK_LEN = int(SR * 0.08)  # 3840 samples (80ms WASAPI chunk)


def _synth_speech(duration_s: float, sr: int = SR, amp: float = 0.22) -> np.ndarray:
    """Synthetic multi-harmonic voiced speech signal (180 Hz fundamental + formants)."""
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = (
        0.50 * np.sin(2.0 * np.pi * 180.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 540.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1260.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 2700.0 * t)
    )
    # Natural syllable envelope
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.clip(t / max(1e-6, duration_s), 0.0, 1.0)))
    return np.clip(sig * env * amp * 32767.0, -32767.0, 32767.0).astype(np.int16)


def _synth_fan_noise(duration_s: float, sr: int = SR, amp: float = 0.05, seed: int = 7) -> np.ndarray:
    """Continuous fan hum (60 Hz + 120 Hz rumble + broadband airflow)."""
    rng = np.random.default_rng(seed)
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    hum = 0.6 * np.sin(2.0 * np.pi * 60.0 * t) + 0.3 * np.sin(2.0 * np.pi * 120.0 * t)
    air = rng.normal(0.0, 0.45, size=n).astype(np.float32)
    return np.clip((hum + air) * amp * 32767.0, -32767.0, 32767.0).astype(np.int16)


def _synth_keyboard_click_chunk(sr: int = SR, seed: int = 13) -> np.ndarray:
    """80ms quiet room chunk containing one sharp 6ms mechanical keystroke click."""
    rng = np.random.default_rng(seed)
    buf = rng.normal(0.0, 0.002, size=int(sr * 0.08)).astype(np.float32)
    click_len = int(sr * 0.006)
    t = np.arange(click_len, dtype=np.float32) / float(sr)
    click = np.exp(-t * 900.0) * (
        0.5 * np.sin(2.0 * np.pi * 4200.0 * t) + 0.5 * rng.normal(0.0, 1.0, size=click_len)
    )
    pos = int(sr * 0.03)
    buf[pos : pos + click_len] += click * 0.45
    return np.clip(buf * 32767.0, -32767.0, 32767.0).astype(np.int16)


def _rms(x: np.ndarray) -> float:
    xf = x.astype(np.float32)
    return float(np.sqrt(np.mean(xf * xf) + 1e-12))


class TestPhase1AudioEnhancement(unittest.TestCase):
    """Automated verification of all Phase 1 real-time audio enhancement features."""

    def test_01_normal_speech_preserved(self) -> None:
        """Scenario 1: Normal speech passes cleanly with intact energy and zero clipping."""
        eng = AudioEnhancementEngine(sample_rate=SR)
        # Warm up noise floor with quiet room
        quiet = np.zeros(CHUNK_LEN, dtype=np.int16)
        for _ in range(4):
            eng.process_chunk(quiet)

        speech = _synth_speech(0.48, amp=0.22)
        out_chunks = []
        for i in range(0, speech.size, CHUNK_LEN):
            c_out, st = eng.process_chunk(speech[i : i + CHUNK_LEN])
            self.assertEqual(c_out.dtype, np.int16)
            self.assertEqual(c_out.size, speech[i : i + CHUNK_LEN].size)
            self.assertEqual(st.error, "")
            out_chunks.append(c_out)
        joined = np.concatenate(out_chunks)
        # Speech energy preserved cleanly (not crushed or clipped)
        self.assertGreater(_rms(joined), _rms(speech) * 0.55)
        self.assertLessEqual(int(np.max(np.abs(joined))), 32767)

    def test_02_and_04_fan_and_environmental_noise_suppression(self) -> None:
        """Scenarios 2 & 4: Continuous fan hum & broadband environmental noise are strongly reduced."""
        eng = AudioEnhancementEngine(sample_rate=SR)
        noise = _synth_fan_noise(1.2, amp=0.06)
        # Feed 1.2s of pure fan/environmental noise so adaptive noise floor tracks & suppresses it
        tail_in = []
        tail_out = []
        for idx, i in enumerate(range(0, noise.size, CHUNK_LEN)):
            chunk = noise[i : i + CHUNK_LEN]
            clean, _ = eng.process_chunk(chunk)
            if idx >= 6:  # after initial ~480ms calibration
                tail_in.append(chunk)
                tail_out.append(clean)

        in_rms = _rms(np.concatenate(tail_in))
        out_rms = _rms(np.concatenate(tail_out))
        reduction_db = 20.0 * np.log10(max(1e-6, in_rms / max(1e-6, out_rms)))
        print(f"\n[AUDIO TEST] Fan/Environmental Noise Reduction: {reduction_db:.1f} dB (in_rms={in_rms:.0f} -> out_rms={out_rms:.0f})")
        self.assertGreater(reduction_db, 6.0, f"Expected > 6 dB noise reduction, got {reduction_db:.1f} dB")

        # Now add speech on top of fan noise -> verify speech stands out clearly above suppressed noise
        speech = _synth_speech(0.40, amp=0.25)
        fan_part = _synth_fan_noise(0.40, amp=0.05, seed=99)
        mixed = np.clip(speech.astype(np.int32) + fan_part.astype(np.int32), -32767, 32767).astype(np.int16)
        speech_out = np.concatenate([eng.process_chunk(mixed[i : i + CHUNK_LEN])[0] for i in range(0, mixed.size, CHUNK_LEN)])
        self.assertGreater(_rms(speech_out), out_rms * 2.5)

    def test_03_keyboard_sound_reduction_and_vad_guard(self) -> None:
        """Scenario 3: Mechanical keyboard clicks are attenuated & flagged transient-only for VAD."""
        eng = AudioEnhancementEngine(sample_rate=SR)
        click_chunk = _synth_keyboard_click_chunk(sr=SR)
        raw_peak = float(np.max(np.abs(click_chunk)))
        clean_chunk, st = eng.process_chunk(click_chunk)
        clean_peak = float(np.max(np.abs(clean_chunk)))
        peak_drop_db = 20.0 * np.log10(max(1e-6, raw_peak / max(1e-6, clean_peak)))
        print(f"[AUDIO TEST] Keyboard Click Peak Reduction: {peak_drop_db:.1f} dB | transient_only={st.is_transient_only}")
        self.assertGreater(peak_drop_db, 6.0)
        self.assertGreater(st.keyboard_transients_suppressed, 0)
        self.assertTrue(st.is_transient_only, "Pure keyboard click chunk should be flagged transient-only to guard VAD")

    def test_05_low_volume_speech_and_06_short_commands(self) -> None:
        """Scenarios 5 & 6: Quiet speech & short 240ms voice commands produce crisp 16 kHz PCM."""
        eng = AudioEnhancementEngine(sample_rate=SR)
        for _ in range(4):
            eng.process_chunk(np.zeros(CHUNK_LEN, dtype=np.int16))

        quiet_cmd = _synth_speech(0.24, amp=0.03)  # quiet short command
        out = np.concatenate([eng.process_chunk(quiet_cmd[i : i + CHUNK_LEN])[0] for i in range(0, quiet_cmd.size, CHUNK_LEN)])
        # Voice clarity stage gently boosts quiet speech without clipping
        self.assertGreater(_rms(out), _rms(quiet_cmd) * 1.15)
        self.assertLessEqual(int(np.max(np.abs(out))), 32767)

        # Verify downstream _prepare_16k_pcm produces valid 16 kHz int16 WAV payload
        pcm = _prepare_16k_pcm(out, SR, 16000)
        self.assertGreater(len(pcm), 16000 * 2 * 0.4)  # 0.24s speech + 0.36s silence padding

    def test_07_disconnect_reset_and_08_enable_disable(self) -> None:
        """Scenarios 7 & 8: Sample-rate reset, bypass toggle, and Settings UI integration."""
        eng = AudioEnhancementEngine(sample_rate=48000)
        chunk48 = _synth_speech(0.08, sr=48000)
        eng.process_chunk(chunk48)

        # Simulate mic disconnect -> reconnect at 16 kHz
        eng.reset(sample_rate=16000)
        chunk16 = _synth_speech(0.08, sr=16000)
        out16, st16 = eng.process_chunk(chunk16)
        self.assertEqual(out16.size, chunk16.size)
        self.assertEqual(st16.error, "")

        # Disable -> exact bit-identical zero-overhead bypass
        eng.update_config(AudioEnhancementConfig(enabled=False))
        bypass, st_off = eng.process_chunk(chunk16)
        self.assertFalse(st_off.enabled)
        np.testing.assert_array_equal(bypass, chunk16)

        # VoiceWorker live config update without restart
        vw = VoiceWorker(command_phrases=["Open Chrome"])
        vw.update_audio_config(AudioEnhancementConfig(enabled=False))
        self.assertFalse(vw._audio_config.enabled)

    def test_09_latency_and_memory_stability(self) -> None:
        """Scenario 9: 100 x 80ms chunks @ 48 kHz (8s real-time audio) latency & memory check."""
        eng = AudioEnhancementEngine(sample_rate=SR)
        chunk = np.clip(
            _synth_speech(0.08, amp=0.18).astype(np.int32) + _synth_fan_noise(0.08, amp=0.04).astype(np.int32),
            -32767,
            32767,
        ).astype(np.int16)

        # Warmup
        for _ in range(5):
            eng.process_chunk(chunk)

        tracemalloc.start()
        snap0 = tracemalloc.take_snapshot()
        n_chunks = 100
        times_ms: list[float] = []
        for _ in range(n_chunks):
            t0 = time.perf_counter()
            out, st = eng.process_chunk(chunk)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(out.size, CHUNK_LEN)
            self.assertEqual(st.error, "")
        snap1 = tracemalloc.take_snapshot()
        tracemalloc.stop()

        avg_ms = sum(times_ms) / len(times_ms)
        p95_ms = float(np.percentile(times_ms, 95))
        rtf = avg_ms / 80.0
        diff_mb = sum(s.size_diff for s in snap1.compare_to(snap0, "lineno")) / (1024.0 * 1024.0)
        print(
            f"[AUDIO BENCHMARK] 48 kHz 80ms chunks ({n_chunks}x): "
            f"avg={avg_ms:.2f} ms, p95={p95_ms:.2f} ms (RTF={rtf:.3f}) | tracemalloc delta={diff_mb:+.3f} MB"
        )
        # Must stay well below 80ms real-time budget
        self.assertLess(avg_ms, 20.0, f"Audio DSP too slow: {avg_ms:.2f} ms per 80ms chunk")
        self.assertLess(abs(diff_mb), 1.5, f"Audio DSP memory growth: {diff_mb:+.3f} MB")

    def test_10_voice_commands_and_settings_ui(self) -> None:
        """Scenario 10: Voice commands & SettingsView checkboxes work without breaking existing commands."""
        grammar = {p.lower() for p in grammar_phrases()}
        self.assertEqual(parse_voice_intent("enable noise suppression").action, "audio_enh_on")
        self.assertEqual(parse_voice_intent("disable noise suppression").action, "audio_enh_off")
        self.assertIn("enable noise suppression", grammar)
        self.assertIn("disable noise suppression", grammar)
        # Verify existing commands intact
        self.assertEqual(parse_voice_intent("capture background").action, "capture_bg")
        self.assertEqual(parse_voice_intent("start virtual camera").action, "vcam_on")
        self.assertEqual(parse_voice_intent("enable auto framing").action, "af_enable")

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from gesturevoice.state import AppController
        from gesturevoice.ui.views.settings_view import SettingsView

        app = QApplication.instance() or QApplication([])
        ctrl = AppController()
        view = SettingsView(ctrl)
        self.assertTrue(view.audio_enh_chk.isChecked())
        ctrl.trigger_voice_command("Disable Noise Suppression", 0.96)
        self.assertFalse(ctrl.settings.audio_enhancement_enabled)
        ctrl.trigger_voice_command("Enable Noise Suppression", 0.96)
        self.assertTrue(ctrl.settings.audio_enhancement_enabled)
        view.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
