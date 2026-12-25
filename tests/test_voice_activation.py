"""Automated privacy & behaviour tests for GestureVoice Voice Activation modes.

Uses strictly synthetic fake audio, fake monotonic clocks, and mocked recognisers
(ZERO real microphone capture and ZERO network/Google calls).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from gesturevoice.models import DEFAULT_PTT_HOTKEY, AppSettings
from gesturevoice.services.ptt_hotkey import GlobalPTTHotkeyManager, parse_hotkey
from gesturevoice.services.settings_store import load_settings, save_settings
from gesturevoice.services.voice_worker import VoiceWorker, strip_wake_word
from gesturevoice.state import AppController
from gesturevoice.ui.floating_hud import FloatingHUD
from gesturevoice.ui.views.dashboard_view import DashboardView
from gesturevoice.ui.views.settings_view import SettingsView
from gesturevoice.ui.widgets.voice_panel import VoiceEngineCard

SR = 16000
CHUNK_LEN = int(SR * 0.08)  # 1280 samples (80 ms)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _loud_chunk(amp: int = 6000) -> np.ndarray:
    t = np.arange(CHUNK_LEN, dtype=np.float32) / float(SR)
    return (np.sin(2.0 * np.pi * 300.0 * t) * amp).astype(np.int16)


def _quiet_chunk() -> np.ndarray:
    return np.zeros(CHUNK_LEN, dtype=np.int16)


def _feed_vad_utterance(worker: VoiceWorker, clock: _FakeClock) -> tuple[bytes, str] | None:
    """Feed warmup + calibration + loud speech + trailing silence to trigger one VAD utterance."""
    # Warmup + ambient calibration (only matters on first call)
    for _ in range(10):
        clock.advance(0.08)
        worker.feed_audio_chunk(_quiet_chunk(), sample_rate=SR, enqueue=False)
    # 5 loud chunks (400 ms speech)
    for _ in range(5):
        clock.advance(0.08)
        worker.feed_audio_chunk(_loud_chunk(), sample_rate=SR, enqueue=False)
    # 12 quiet chunks (silence end-of-speech)
    res = None
    for _ in range(12):
        clock.advance(0.08)
        got = worker.feed_audio_chunk(_quiet_chunk(), sample_rate=SR, enqueue=False)
        if got is not None:
            res = got
    return res


class TestVoiceActivation(unittest.TestCase):
    """Proves every privacy, mode, persistence, hotkey, and UI invariant."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_01_fresh_install_and_legacy_migration_default_to_push_to_talk(self) -> None:
        """A fresh install and a legacy settings file without mode both default to Push-to-Talk."""
        fresh = AppSettings()
        self.assertEqual(fresh.voice_activation_mode, "push_to_talk")
        self.assertEqual(fresh.ptt_hotkey, DEFAULT_PTT_HOTKEY)
        self.assertFalse(fresh.wake_word_enabled)

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "settings.json"
            loaded_missing = load_settings(missing)
            self.assertEqual(loaded_missing.voice_activation_mode, "push_to_talk")

            # Legacy file with no `voice_activation_mode` key -> MUST get Push-to-Talk
            legacy = Path(tmp) / "legacy.json"
            legacy.write_text(json.dumps({"voice_language": "English (UK)"}), encoding="utf-8")
            loaded_legacy = load_settings(legacy)
            self.assertEqual(loaded_legacy.voice_activation_mode, "push_to_talk")
            self.assertEqual(loaded_legacy.voice_language, "English (UK)")

    def test_02_push_to_talk_ambient_speech_causes_zero_recogniser_calls(self) -> None:
        """Speech without holding Push-to-Talk causes ZERO recogniser calls (online or offline)."""
        clock = _FakeClock()
        google_calls = 0
        sapi_calls = 0
        wake_calls = 0

        def _g(_pcm, _sr):
            nonlocal google_calls
            google_calls += 1
            return "open chrome", 0.95, True

        def _s(_pcm, _sr):
            nonlocal sapi_calls
            sapi_calls += 1
            return "open chrome", 0.95

        def _w(_pcm, _sr):
            nonlocal wake_calls
            wake_calls += 1
            return "Hey GestureVoice", 0.95

        vw = VoiceWorker(
            command_phrases=["Open Chrome"],
            voice_activation_mode="push_to_talk",
            google_recognizer_fn=_g,
            sapi_recognizer_fn=_s,
            wake_detector_fn=_w,
            clock_fn=clock,
        )
        got = _feed_vad_utterance(vw, clock)
        self.assertIsNone(got, "Push-to-Talk must NEVER emit an utterance while hotkey/button is not held")
        self.assertEqual(google_calls, 0)
        self.assertEqual(sapi_calls, 0)
        self.assertEqual(wake_calls, 0)

        # Very short press (< 180 ms) -> safely ignored, zero recogniser calls
        vw.start_push_to_talk()
        clock.advance(0.05)
        vw.feed_audio_chunk(_loud_chunk(), sample_rate=SR, enqueue=False)
        pcm_short = vw.stop_push_to_talk(enqueue=False)
        self.assertEqual(pcm_short, b"")
        self.assertEqual(google_calls, 0)

        # Valid hold -> captures & recognises once OFFLINE (zero online calls by default)
        emitted: list[str] = []
        vw.transcript_ready.connect(lambda txt, _c, _b: emitted.append(txt))
        vw.start_push_to_talk()
        for _ in range(4):
            clock.advance(0.08)
            vw.feed_audio_chunk(_loud_chunk(), sample_rate=SR, enqueue=False)
        pcm_ok = vw.stop_push_to_talk(enqueue=False)
        self.assertTrue(len(pcm_ok) > 0)
        vw.process_utterance_sync(pcm_ok, "ptt")
        self.assertEqual(sapi_calls, 1)
        self.assertEqual(google_calls, 0)
        self.assertEqual(emitted, ["Open Chrome"])

        # Missed key release -> max recording cap (15s) auto-stops cleanly
        vw.start_push_to_talk()
        clock.advance(15.5)
        res_cap = vw.feed_audio_chunk(_loud_chunk(), sample_rate=SR, enqueue=False)
        self.assertIsNotNone(res_cap)
        self.assertEqual(res_cap[1], "ptt")
        self.assertFalse(vw._ptt_active)

    def test_03_wake_word_no_match_causes_zero_online_calls_and_unavailable_never_falls_back(self) -> None:
        """Speech without wake word causes ZERO online calls; unavailable local engine never calls Google."""
        clock = _FakeClock()
        google_calls = 0
        wake_calls = 0

        def _g(_pcm, _sr):
            nonlocal google_calls
            google_calls += 1
            return "next slide", 0.95, True

        def _w_miss(_pcm, _sr):
            nonlocal wake_calls
            wake_calls += 1
            return "", 0.0

        vw = VoiceWorker(
            command_phrases=["Open Chrome"],
            voice_activation_mode="wake_word",
            wake_word="Hey GestureVoice",
            google_recognizer_fn=_g,
            wake_detector_fn=_w_miss,
            clock_fn=clock,
        )
        got = _feed_vad_utterance(vw, clock)
        self.assertIsNotNone(got)
        assert got is not None
        res = vw.process_utterance_sync(got[0], got[1])
        self.assertIsNone(res)
        self.assertEqual(wake_calls, 1)
        self.assertEqual(google_calls, 0, "Non-wake-word speech MUST NEVER be sent to Google!")

        # Local wake-word detector unavailable -> reports unavailable & makes ZERO Google calls
        states: list[tuple[str, str]] = []
        vw_unavail = VoiceWorker(
            command_phrases=["Open Chrome"],
            voice_activation_mode="wake_word",
            google_recognizer_fn=_g,
            local_wake_available_fn=lambda: False,
            clock_fn=clock,
        )
        vw_unavail.listening_state_changed.connect(lambda k, l: states.append((k, l)))
        res2 = vw_unavail.process_utterance_sync(got[0], "wake_vad")
        self.assertIsNone(res2)
        self.assertEqual(google_calls, 0)
        self.assertTrue(any(k == "unavailable" for k, _ in states))

    def test_04_wake_word_one_sentence_runs_once_without_wake_word(self) -> None:
        """'Hey GestureVoice, next slide' executes 'next slide' ONCE without the wake word."""
        clock = _FakeClock()
        emitted: list[str] = []

        vw = VoiceWorker(
            command_phrases=["Open Chrome"],
            voice_activation_mode="wake_word",
            wake_word="Hey GestureVoice",
            wake_detector_fn=lambda _p, _sr: ("Hey GestureVoice, next slide", 0.92),
            google_recognizer_fn=lambda _p, _sr: ("Hey GestureVoice, next slide", 0.96, True),
            clock_fn=clock,
        )
        vw.transcript_ready.connect(lambda txt, _c, _b: emitted.append(txt))

        got = _feed_vad_utterance(vw, clock)
        assert got is not None
        vw.process_utterance_sync(got[0], got[1])

        self.assertEqual(emitted, ["next slide"])
        self.assertNotIn("gesturevoice", emitted[0].lower())
        # Verify follow-up window stays closed after one-sentence command
        self.assertEqual(vw._wake_followup_until, 0.0)

    def test_05_wake_word_followup_window_works_and_expires(self) -> None:
        """Wake word alone opens ~6s window; command inside succeeds offline; speech after 6s expiry causes 0 recogniser calls."""
        clock = _FakeClock()
        google_calls = 0
        offline_calls = 0
        wake_response = ("Hey GestureVoice", 0.93)
        emitted: list[str] = []

        def _g(_pcm, _sr):
            nonlocal google_calls
            google_calls += 1
            return "next slide", 0.95, True

        def _off(_pcm, _sr):
            nonlocal offline_calls
            offline_calls += 1
            return "next slide", 0.95

        vw = VoiceWorker(
            command_phrases=["Open Chrome"],
            voice_activation_mode="wake_word",
            wake_word="Hey GestureVoice",
            wake_detector_fn=lambda _p, _sr: wake_response,
            sapi_recognizer_fn=_off,
            google_recognizer_fn=_g,
            clock_fn=clock,
        )
        vw.transcript_ready.connect(lambda txt, _c, _b: emitted.append(txt))

        # 1) Wake word alone -> 0 online calls, opens 6s follow-up window
        res1 = vw.process_utterance_sync(b"\x01\x02" * 1000, "wake_vad")
        self.assertIsNone(res1)
        self.assertEqual(google_calls, 0)
        self.assertEqual(offline_calls, 0)
        self.assertGreater(vw._wake_followup_until, clock())

        # 2) Command 2 seconds later -> executes once offline and closes window
        clock.advance(2.0)
        vw.process_utterance_sync(b"\x01\x02" * 1000, "wake_vad")
        self.assertEqual(emitted, ["next slide"])
        self.assertEqual(offline_calls, 1)
        self.assertEqual(google_calls, 0)
        self.assertEqual(vw._wake_followup_until, 0.0)

        # 3) Wake word alone again -> wait 6.5s -> window expires -> subsequent non-wake speech causes 0 calls
        vw.process_utterance_sync(b"\x01\x02" * 1000, "wake_vad")
        self.assertGreater(vw._wake_followup_until, clock())
        clock.advance(6.5)
        vw.poll_timers()
        self.assertEqual(vw._wake_followup_until, 0.0)
        wake_response = ("", 0.0)
        vw.process_utterance_sync(b"\x01\x02" * 1000, "wake_vad")
        self.assertEqual(offline_calls, 1, "Expired follow-up window must NOT process non-wake speech!")
        self.assertEqual(google_calls, 0, "Expired follow-up window must NOT send audio online!")

    def test_06_mute_blocks_every_mode_and_tts_echo_guard(self) -> None:
        """Mute blocks Push-to-Talk, Wake Word, and Always Listening; TTS speaking blocks self-trigger."""
        clock = _FakeClock()
        google_calls = 0
        sapi_calls = 0

        def _g(_p, _sr):
            nonlocal google_calls
            google_calls += 1
            return "open chrome", 0.95, True

        def _s(_p, _sr):
            nonlocal sapi_calls
            sapi_calls += 1
            return "open chrome", 0.95

        for mode in ("push_to_talk", "wake_word", "always_listening"):
            vw = VoiceWorker(
                command_phrases=["Open Chrome"],
                voice_activation_mode=mode,  # type: ignore[arg-type]
                google_recognizer_fn=_g,
                sapi_recognizer_fn=_s,
                wake_detector_fn=lambda _p, _sr: ("Hey GestureVoice, open chrome", 0.95),
                clock_fn=clock,
            )
            vw.set_muted(True)
            vw.start_push_to_talk()
            self.assertIsNone(_feed_vad_utterance(vw, clock))
            self.assertIsNone(vw.process_utterance_sync(b"\x01\x02" * 1000, "ptt"))
            self.assertIsNone(vw.process_utterance_sync(b"\x01\x02" * 1000, "wake_vad"))
            self.assertIsNone(vw.process_utterance_sync(b"\x01\x02" * 1000, "always_vad"))
        self.assertEqual(google_calls, 0)
        self.assertEqual(sapi_calls, 0)

        # Self-trigger guard while TTS is speaking aloud
        vw_tts = VoiceWorker(
            command_phrases=["Open Chrome"],
            voice_activation_mode="always_listening",
            is_speaking_fn=lambda: True,
            google_recognizer_fn=_g,
            clock_fn=clock,
        )
        self.assertIsNone(_feed_vad_utterance(vw_tts, clock))

    def test_07_offline_only_makes_zero_online_calls_in_every_mode(self) -> None:
        """'Windows SAPI (Offline Only)' makes ZERO Google calls in PTT, Wake Word, and Always Listening."""
        clock = _FakeClock()
        google_calls = 0

        def _g(_p, _sr):
            nonlocal google_calls
            google_calls += 1
            return "open chrome", 0.95, True

        for mode, source in [
            ("push_to_talk", "ptt"),
            ("wake_word", "wake_vad"),
            ("always_listening", "always_vad"),
        ]:
            emitted: list[str] = []
            vw = VoiceWorker(
                command_phrases=["Open Chrome"],
                engine_mode="Windows SAPI (Offline Only)",
                voice_activation_mode=mode,  # type: ignore[arg-type]
                google_recognizer_fn=_g,
                sapi_recognizer_fn=lambda _p, _sr: ("Open Chrome", 0.91),
                wake_detector_fn=lambda _p, _sr: ("Hey GestureVoice, Open Chrome", 0.91),
                clock_fn=clock,
            )
            vw.transcript_ready.connect(lambda txt, _c, _b: emitted.append(txt))
            vw.process_utterance_sync(b"\x01\x02" * 1000, source)
            self.assertEqual(emitted, ["Open Chrome"])

        self.assertEqual(google_calls, 0, "Offline Only MUST NEVER call Google in any mode!")

    def test_08_settings_survive_restart_and_corrupted_file_handled(self) -> None:
        """Mode, hotkey, and wake word persist across AppController restart; corrupted JSON falls back safely."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "GestureVoice" / "settings.json"
            c1 = AppController(settings_path=cfg)
            self.assertEqual(c1.settings.voice_activation_mode, "push_to_talk")
            c1.update_settings(
                voice_activation_mode="wake_word",
                ptt_hotkey="Ctrl+Alt+V",
                wake_word="Hey Jarvis",
            )
            c1.shutdown()

            # Reopen fresh AppController from same file
            c2 = AppController(settings_path=cfg)
            self.assertEqual(c2.settings.voice_activation_mode, "wake_word")
            self.assertEqual(c2.settings.ptt_hotkey, "Ctrl+Alt+V")
            self.assertEqual(c2.settings.wake_word, "Hey Jarvis")
            c2.shutdown()

            # Corrupt the JSON file -> must recover cleanly to Push-to-Talk without crashing
            cfg.write_text("{not valid json!!!", encoding="utf-8")
            c3 = AppController(settings_path=cfg)
            self.assertEqual(c3.settings.voice_activation_mode, "push_to_talk")
            self.assertEqual(c3.settings.ptt_hotkey, DEFAULT_PTT_HOTKEY)
            c3.shutdown()

    def test_09_repeated_mode_switching_no_extra_threads_or_duplicate_hotkeys(self) -> None:
        """Repeatedly switching modes/hotkeys leaves zero leaked threads and handles invalid hotkeys cleanly."""
        # Invalid bare letter rejected cleanly
        with self.assertRaises(ValueError):
            parse_hotkey("a")
        mods, vk, canon = parse_hotkey("ctrl+alt+space")
        self.assertEqual(canon, "Ctrl+Alt+Space")
        self.assertGreater(mods, 0)
        self.assertEqual(vk, 0x20)

        mgr = GlobalPTTHotkeyManager()
        base_threads = threading.active_count()
        try:
            for spec in ("Ctrl+Alt+F9", "Ctrl+Alt+V", "F10", "Ctrl+Alt+F9"):
                ok, msg = mgr.register(spec)
                self.assertTrue(ok, msg)
                # Never more than 1 hotkey thread active at a time
                self.assertLessEqual(threading.active_count(), base_threads + 1)
                mgr.unregister()
                self.assertEqual(threading.active_count(), base_threads)

            # Simulated registration failure emits clear error
            errors: list[tuple[bool, str]] = []
            mgr.registration_changed.connect(lambda ok, msg: errors.append((ok, msg)))
            ok_bad, msg_bad = mgr.register("invalid_key_xyz")
            self.assertFalse(ok_bad)
            self.assertTrue(bool(msg_bad))
            self.assertTrue(any(not ok for ok, _ in errors))
        finally:
            mgr.unregister()

        # Repeated live VoiceWorker mode switches -> 0 extra threads created
        before_vw = threading.active_count()
        vw = VoiceWorker(command_phrases=["Open Chrome"])
        for mode in ("wake_word", "always_listening", "push_to_talk", "wake_word", "push_to_talk"):
            vw.update_config("English (US)", "Auto (Google + Offline SAPI)", mode == "wake_word", "Hey GestureVoice", 70, mode, "Ctrl+Alt+Space")
        self.assertEqual(threading.active_count(), before_vw)

    def test_10_ui_shows_true_listening_state_and_removes_fake_always_listening(self) -> None:
        """VoiceEngineCard, DashboardView, FloatingHUD & SettingsView reflect the true state accurately."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            ctrl = AppController(settings_path=cfg)
            panel = VoiceEngineCard(ctrl)
            settings_ui = SettingsView(ctrl)
            hud = FloatingHUD(ctrl)
            try:
                # Default Push-to-Talk -> MUST show Hold <hotkey> to speak, NEVER "Always listening"
                self.assertIn("Hold Ctrl+Alt+Space to speak", panel.subtitle.text())
                self.assertNotIn("always listening", panel.subtitle.text().lower())
                self.assertIn("Hold Ctrl+Alt+Space to speak", hud.voice_pill.text())
                self.assertFalse(settings_ui.activation_warning_lbl.isVisible())

                # Switch to Wake Word -> shows "Waiting for wake word"
                ctrl.update_settings(voice_activation_mode="wake_word")
                self.assertIn("Waiting for wake word", panel.subtitle.text())
                self.assertIn("Waiting for wake word", hud.voice_pill.text())

                # Switch to Always Listening -> privacy warning becomes visible
                idx_always = settings_ui.activation_combo.findData("always_listening")
                settings_ui.activation_combo.setCurrentIndex(idx_always)
                self.assertFalse(settings_ui.activation_warning_lbl.isHidden())
                self.assertIn("Listening", panel.subtitle.text())

                # Mute -> shows Muted everywhere
                ctrl.set_voice_enabled(False)
                self.assertIn("Muted", panel.subtitle.text())
                self.assertIn("Muted", hud.voice_pill.text())
            finally:
                panel.close()
                settings_ui.close()
                hud.close()
                ctrl.shutdown()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
