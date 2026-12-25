"""Automated offline-first speech recognition & privacy tests for GestureVoice.

Strictly blocks ALL socket/network access at the stdlib level so any accidental
online call fails immediately. Uses mocked engines + the real bundled Vosk model
with synthetic silence/noise — never uses a real microphone or live internet.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from gesturevoice.models import AppSettings
from gesturevoice.services.settings_store import load_settings_with_meta
from gesturevoice.services.speech_engines import (
    OFFLINE_MODEL_CATALOG,
    OfflineLanguageModelSpec,
    OpenAIWhisperOnlineBackup,
    SpeechResult,
    VoskOfflineRecognizer,
    download_language_model,
    is_language_available_offline,
    is_risky_command,
    is_stop_command,
    resolve_offline_model_path,
)
from gesturevoice.services.voice_worker import VoiceWorker
from gesturevoice.state import AppController
from gesturevoice.ui.views.settings_view import SettingsView
from gesturevoice.ui.widgets.voice_panel import VoiceEngineCard


def _blocked_network(*_args, **_kwargs):
    raise AssertionError("NETWORK ACCESS IS STRICTLY BLOCKED IN OFFLINE SPEECH TESTS!")


class TestOfflineSpeechRecognition(unittest.TestCase):
    """Proves all offline-default, privacy, migration, safety, and resilience invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        # Hard-block all outbound network sockets and urllib calls during every test
        self._p_create_conn = mock.patch.object(socket, "create_connection", side_effect=_blocked_network)
        self._p_sock_connect = mock.patch.object(socket.socket, "connect", side_effect=_blocked_network)
        self._p_urlopen = mock.patch.object(urllib.request, "urlopen", side_effect=_blocked_network)
        self._p_create_conn.start()
        self._p_sock_connect.start()
        self._p_urlopen.start()

    def tearDown(self) -> None:
        self._p_urlopen.stop()
        self._p_sock_connect.stop()
        self._p_create_conn.stop()

    def test_01_fresh_install_uses_offline_engine_by_default(self) -> None:
        """A fresh install defaults to Offline (private) with honest offline UI indicator."""
        fresh = AppSettings()
        self.assertEqual(fresh.voice_engine_mode, "offline_private")
        self.assertFalse(fresh.online_backup_consented)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            with mock.patch("gesturevoice.state.has_secret", return_value=False):
                ctrl = AppController(settings_path=cfg)
                panel = VoiceEngineCard(ctrl)
                try:
                    self.assertEqual(ctrl.settings.voice_engine_mode, "offline_private")
                    self.assertFalse(ctrl.needs_offline_migration_notice)
                    self.assertEqual(ctrl.voice_engine_indicator, "Offline - audio stays on this PC")
                    self.assertEqual(panel.engine_indicator_lbl.text(), "Offline - audio stays on this PC")
                finally:
                    panel.close()
                    ctrl.shutdown()
                    self.app.processEvents()

        # Verify bundled English Vosk model exists on disk for first-launch offline use
        model_path = resolve_offline_model_path("English (US)")
        self.assertIsNotNone(model_path, "Bundled English Vosk model must be present for zero-internet launch")
        self.assertTrue(is_language_available_offline("English (US)"))

    def test_02_offline_private_makes_zero_network_calls_even_on_failure_or_unclear(self) -> None:
        """'Offline (private)' makes ZERO online calls across every mode even when offline fails or is unsure."""
        online_calls = 0

        def _online_spy(_pcm: bytes, _sr: int) -> SpeechResult:
            nonlocal online_calls
            online_calls += 1
            return SpeechResult(
                text="open chrome", confidence=0.95, min_word_conf=0.95, is_unclear=False, backend="OpenAI Whisper API"
            )

        for offline_result in (
            SpeechResult(is_unclear=True, backend="Offline (Vosk)"),
            SpeechResult(is_unclear=True, backend="Offline (Vosk)", error="Model read failure"),
            SpeechResult(text="", confidence=0.0, is_unclear=True, backend="Offline (Vosk)"),
        ):
            for mode, source in (
                ("push_to_talk", "ptt"),
                ("wake_word", "wake_vad"),
                ("always_listening", "always_vad"),
            ):
                emitted: list[str] = []
                vw = VoiceWorker(
                    command_phrases=["Open Chrome"],
                    engine_mode="offline_private",
                    online_backup_consented=True,  # Even if previously consented, offline_private MUST NEVER call online
                    voice_activation_mode=mode,  # type: ignore[arg-type]
                    offline_recognizer_fn=lambda _p, _sr, r=offline_result: r,
                    online_recognizer_fn=_online_spy,
                    wake_detector_fn=lambda _p, _sr: ("Hey GestureVoice, open chrome", 0.90),
                )
                vw.transcript_ready.connect(lambda t, _c, _b: emitted.append(t))
                res = vw.process_utterance_sync(b"\x01\x02" * 1600, source)
                if mode == "wake_word":
                    self.assertEqual(online_calls, 0)
                else:
                    self.assertIsNone(res)
                    self.assertEqual(emitted, [])
                    self.assertEqual(online_calls, 0)

        self.assertEqual(online_calls, 0, "Offline (private) MUST NEVER invoke online backup!")

    def test_03_old_google_first_settings_migrate_to_offline_and_notify_once(self) -> None:
        """Legacy Google-first settings migrate to offline_private and notify the user exactly once."""
        for legacy_value in ("Auto (Google + Offline SAPI)", "Google Speech (Online Only)"):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = Path(tmp) / "settings.json"
                cfg.write_text(
                    json.dumps(
                        {
                            "voice_engine_mode": legacy_value,
                            "voice_language": "English (US)",
                            "voice_activation_mode": "push_to_talk",
                        }
                    ),
                    encoding="utf-8",
                )
                settings, migrated = load_settings_with_meta(cfg)
                self.assertTrue(migrated)
                self.assertEqual(settings.voice_engine_mode, "offline_private")
                self.assertFalse(settings.offline_migration_notice_shown)

                with mock.patch("gesturevoice.state.has_secret", return_value=False):
                    ctrl = AppController(settings_path=cfg)
                    self.assertTrue(ctrl.needs_offline_migration_notice)
                    ctrl.mark_offline_migration_notice_shown()
                    self.assertFalse(ctrl.needs_offline_migration_notice)
                    ctrl.shutdown()

                    # Second startup must NOT show the notice again and stays offline_private
                    ctrl2 = AppController(settings_path=cfg)
                    self.assertEqual(ctrl2.settings.voice_engine_mode, "offline_private")
                    self.assertFalse(ctrl2.needs_offline_migration_notice)
                    ctrl2.shutdown()

    def test_04_online_backup_requires_both_consent_and_credentials_and_never_stores_plaintext(self) -> None:
        """Online backup cannot run without BOTH user consent and CredMan credentials; keys never hit settings.json."""
        fake_credman: dict[str, str] = {}

        def _save_secret(target: str, secret: str) -> bool:
            fake_credman[target] = secret
            return True

        def _del_secret(target: str) -> bool:
            fake_credman.pop(target, None)
            return True

        def _has_secret(target: str) -> bool:
            return bool(fake_credman.get(target, ""))

        # Case A: Mode = online backup, consent = False, credentials = present -> BLOCKED
        online_calls = 0

        def _spy(_pcm: bytes, _sr: int) -> SpeechResult:
            nonlocal online_calls
            online_calls += 1
            return SpeechResult(
                text="open chrome", confidence=0.9, min_word_conf=0.9, is_unclear=False, backend="OpenAI Whisper API"
            )

        vw_no_consent = VoiceWorker(
            command_phrases=["Open Chrome"],
            engine_mode="offline_then_online_backup",
            online_backup_consented=False,
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(is_unclear=True),
            online_recognizer_fn=_spy,
        )
        self.assertFalse(vw_no_consent._can_use_online_backup())
        self.assertEqual(vw_no_consent.current_engine_indicator()[0], "Offline - audio stays on this PC")
        self.assertIsNone(vw_no_consent.process_utterance_sync(b"\x01\x02" * 1600, "ptt"))
        self.assertEqual(online_calls, 0)

        # Case B: Mode = online backup, consent = True, credentials = MISSING -> BLOCKED
        backup_no_key = OpenAIWhisperOnlineBackup(cred_loader=lambda: "")
        vw_no_key = VoiceWorker(
            command_phrases=["Open Chrome"],
            engine_mode="offline_then_online_backup",
            online_backup_consented=True,
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(is_unclear=True),
            online_backup=backup_no_key,
        )
        self.assertFalse(vw_no_key._can_use_online_backup())
        self.assertEqual(vw_no_key.current_engine_indicator()[0], "Offline - audio stays on this PC")
        self.assertIsNone(vw_no_key.process_utterance_sync(b"\x01\x02" * 1600, "ptt"))

        # Case C: Direct OpenAIWhisperOnlineBackup call without consent or key returns error & touches 0 network
        res_no_consent = backup_no_key.transcribe(b"\x01\x02" * 1600, user_consented=False)
        self.assertTrue(res_no_consent.is_unclear)
        self.assertTrue(bool(res_no_consent.error))
        res_no_cred = backup_no_key.transcribe(b"\x01\x02" * 1600, user_consented=True)
        self.assertTrue(res_no_cred.is_unclear)
        self.assertTrue(bool(res_no_cred.error))

        # Case D: Saving key via AppController stores ONLY in Credential Manager, NEVER in settings.json
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            with (
                mock.patch("gesturevoice.state.save_secret", side_effect=_save_secret),
                mock.patch("gesturevoice.state.delete_secret", side_effect=_del_secret),
                mock.patch("gesturevoice.state.has_secret", side_effect=_has_secret),
            ):
                ctrl = AppController(settings_path=cfg)
                self.assertTrue(ctrl.set_online_speech_key("sk-test-super-secret-key-9999"))
                ctrl.update_settings(online_backup_consented=True, voice_engine_mode="offline_then_online_backup")
                raw_json = cfg.read_text(encoding="utf-8")
                self.assertNotIn("sk-test-super-secret-key-9999", raw_json)
                self.assertIn("Online - audio is sent to OpenAI Whisper API", ctrl.voice_engine_indicator)

                # Removing the key immediately reverts mode back to offline_private
                ctrl.set_online_speech_key("")
                self.assertEqual(ctrl.settings.voice_engine_mode, "offline_private")
                self.assertEqual(ctrl.voice_engine_indicator, "Offline - audio stays on this PC")
                ctrl.shutdown()

    def test_05_unclear_speech_silence_and_noise_run_nothing_and_risky_commands_require_high_confidence(self) -> None:
        """Unclear speech, real silence, and noise run no command; risky actions use stricter thresholds; free text intact."""
        # Part 1: Real bundled Vosk model on pure silence and synthetic white noise -> MUST NOT trigger any command
        vosk_engine = VoskOfflineRecognizer(language="English (US)")
        ok, err = vosk_engine.load()
        self.assertTrue(ok, f"Bundled Vosk model failed to load: {err}")
        try:
            silence_pcm = np.zeros(16000, dtype=np.int16).tobytes()
            r_sil = vosk_engine.recognize_pcm(silence_pcm, 16000)
            self.assertTrue(r_sil.is_unclear)
            self.assertEqual(r_sil.text, "")

            rng = np.random.default_rng(42)
            noise_pcm = rng.integers(-2200, 2200, size=16000, dtype=np.int16).tobytes()
            r_noise = vosk_engine.recognize_pcm(noise_pcm, 16000)
            self.assertTrue(r_noise.is_unclear, f"Random noise must not emit clear command, got: {r_noise}")
        finally:
            vosk_engine.close()

        # Part 2: Unclear speech in VoiceWorker emits "I didn't catch that" and runs NO command
        emitted: list[str] = []
        hyps: list[str] = []
        vw = VoiceWorker(
            command_phrases=["Open Chrome", "Stop"],
            engine_mode="offline_private",
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(
                text="", confidence=0.22, is_unclear=True, backend="Offline (Vosk)"
            ),
        )
        vw.transcript_ready.connect(lambda t, _c, _b: emitted.append(t))
        vw.hypothesis_ready.connect(hyps.append)
        self.assertIsNone(vw.process_utterance_sync(b"\x01\x02" * 1600, "ptt"))
        self.assertEqual(emitted, [])
        self.assertTrue(any("didn't catch that" in h.lower() for h in hyps))

        # Part 3: Risky actions require stricter confidence (>= 0.78); Stop accepts quick reliable match (>= 0.50);
        #         Free-text keeps exact words!
        self.assertTrue(is_risky_command("close window"))
        self.assertTrue(is_risky_command("lock screen"))
        self.assertTrue(is_risky_command("type transfer 500 dollars"))
        self.assertFalse(is_risky_command("next slide"))
        self.assertTrue(is_stop_command("Stop"))

        emitted_risky: list[str] = []
        vw_risky = VoiceWorker(
            command_phrases=["Close window", "Stop"],
            engine_mode="offline_private",
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(
                text="close window", confidence=0.68, min_word_conf=0.65, is_unclear=False, backend="Offline (Vosk)"
            ),
        )
        vw_risky.transcript_ready.connect(lambda t, _c, _b: emitted_risky.append(t))
        # Marginal confidence (0.68) on risky command MUST be rejected!
        self.assertIsNone(vw_risky.process_utterance_sync(b"\x01\x02" * 1600, "ptt"))
        self.assertEqual(emitted_risky, [])

        # Fast "Stop" at 0.58 confidence MUST succeed quickly
        emitted_stop: list[str] = []
        vw_stop = VoiceWorker(
            command_phrases=["Stop"],
            engine_mode="offline_private",
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(
                text="stop", confidence=0.58, min_word_conf=0.58, is_unclear=False, backend="Offline (Vosk)"
            ),
        )
        vw_stop.transcript_ready.connect(lambda t, _c, _b: emitted_stop.append(t))
        vw_stop.process_utterance_sync(b"\x01\x02" * 1600, "ptt")
        self.assertEqual(emitted_stop, ["Stop"])

        # Free-text keeps exact user words intact
        emitted_free: list[str] = []
        vw_free = VoiceWorker(
            command_phrases=["Open Chrome"],
            engine_mode="offline_private",
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(
                text="search for spicy ramen recipe",
                confidence=0.91,
                min_word_conf=0.88,
                is_unclear=False,
                backend="Offline (Vosk)",
            ),
        )
        vw_free.transcript_ready.connect(lambda t, _c, _b: emitted_free.append(t))
        vw_free.process_utterance_sync(b"\x01\x02" * 1600, "ptt")
        self.assertEqual(emitted_free, ["search for spicy ramen recipe"])

    def test_06_online_timeout_does_not_freeze_or_double_run_command(self) -> None:
        """Online backup timeout recovers cleanly without freezing and NEVER executes any command twice."""
        online_calls = 0
        emitted: list[str] = []
        hyps: list[str] = []

        # Scenario A: Offline succeeds -> online backup is NEVER called, command runs ONCE
        def _online_should_not_run(_p: bytes, _sr: int) -> SpeechResult:
            nonlocal online_calls
            online_calls += 1
            return SpeechResult(
                text="next slide", confidence=0.95, min_word_conf=0.95, is_unclear=False, backend="OpenAI Whisper API"
            )

        vw_ok = VoiceWorker(
            command_phrases=["Next slide"],
            engine_mode="offline_then_online_backup",
            online_backup_consented=True,
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(
                text="next slide", confidence=0.92, min_word_conf=0.90, is_unclear=False, backend="Offline (Vosk)"
            ),
            online_recognizer_fn=_online_should_not_run,
        )
        vw_ok.transcript_ready.connect(lambda t, _c, _b: emitted.append(t))
        vw_ok.process_utterance_sync(b"\x01\x02" * 1600, "ptt")
        self.assertEqual(emitted, ["Next slide"])
        self.assertEqual(online_calls, 0, "Online backup must ONLY run when offline is unclear!")

        # Scenario B: Offline is unclear -> online backup times out -> returns cleanly, emits 0 commands
        backup_timeout = OpenAIWhisperOnlineBackup(timeout_s=1.0, cred_loader=lambda: "sk-fake")
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            r_to = backup_timeout.transcribe(b"\x01\x02" * 1600, user_consented=True)
            self.assertTrue(r_to.is_unclear)
            self.assertIn("timed out", r_to.error.lower())

        emitted_to: list[str] = []
        vw_to = VoiceWorker(
            command_phrases=["Next slide"],
            engine_mode="offline_then_online_backup",
            online_backup_consented=True,
            offline_recognizer_fn=lambda _p, _sr: SpeechResult(is_unclear=True),
            online_recognizer_fn=lambda _p, _sr: SpeechResult(
                is_unclear=True, backend="OpenAI Whisper API", error="Online backup timed out."
            ),
        )
        vw_to.transcript_ready.connect(lambda t, _c, _b: emitted_to.append(t))
        vw_to.hypothesis_ready.connect(hyps.append)
        self.assertIsNone(vw_to.process_utterance_sync(b"\x01\x02" * 1600, "ptt"))
        self.assertEqual(emitted_to, [])
        self.assertTrue(any("didn't catch that" in h.lower() or "timed out" in h.lower() for h in hyps))

    def test_07_missing_or_damaged_model_gives_clear_message_and_no_crash(self) -> None:
        """Missing/damaged Vosk models and corrupted/cancelled downloads give clear errors with zero crashes."""
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Missing model directory
            missing_dir = Path(tmp) / "does-not-exist"
            eng_missing = VoskOfflineRecognizer(language="English (US)", model_path=missing_dir)
            ok, msg = eng_missing.load()
            self.assertFalse(ok)
            self.assertIn("missing or damaged", msg.lower())
            r_miss = eng_missing.recognize_pcm(b"\x01\x02" * 1600, 16000)
            self.assertTrue(r_miss.is_unclear)
            self.assertTrue(bool(r_miss.error))

            # 2) Damaged model directory (missing am/conf/graph)
            damaged_dir = Path(tmp) / "damaged-vosk-model"
            damaged_dir.mkdir(parents=True)
            (damaged_dir / "README").write_text("corrupted", encoding="utf-8")
            eng_damaged = VoskOfflineRecognizer(language="English (US)", model_path=damaged_dir)
            ok_d, msg_d = eng_damaged.load()
            self.assertFalse(ok_d)
            self.assertIn("missing or damaged", msg_d.lower())

            # 3) VoiceWorker reports error cleanly without crashing
            vw = VoiceWorker(
                command_phrases=["Stop"],
                engine_mode="offline_private",
                offline_recognizer=eng_damaged,
            )
            self.assertIsNone(vw.process_utterance_sync(b"\x01\x02" * 1600, "ptt"))

            # 4) Downloader checksum mismatch cleans up damaged archive safely
            bad_zip_bytes = b"corrupt-zip-payload"
            good_sha = hashlib.sha256(b"expected-different-bytes").hexdigest()
            fake_spec = OfflineLanguageModelSpec(
                language="TestLang",
                lang_code="tl",
                model_dir_name="vosk-model-small-test-0.1",
                download_url="https://example.invalid/test.zip",
                approx_mb=1,
                sha256=good_sha,
            )

            class _FakeResp:
                headers = {"Content-Length": str(len(bad_zip_bytes))}
                _sent = False

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def read(self, _n=-1):
                    if self._sent:
                        return b""
                    self._sent = True
                    return bad_zip_bytes

            with (
                mock.patch.dict(OFFLINE_MODEL_CATALOG, {"TestLang": fake_spec}),
                mock.patch("urllib.request.urlopen", return_value=_FakeResp()),
            ):
                ok_dl, msg_dl, path_dl = download_language_model("TestLang", target_root=Path(tmp))
                self.assertFalse(ok_dl)
                self.assertIsNone(path_dl)
                self.assertIn("checksum", msg_dl.lower())
                self.assertFalse((Path(tmp) / fake_spec.model_dir_name).exists())

            # 5) Downloader rejects non-HTTPS URLs
            http_spec = OfflineLanguageModelSpec(
                language="InsecureLang",
                lang_code="il",
                model_dir_name="vosk-model-insecure",
                download_url="http://example.invalid/insecure.zip",
                approx_mb=1,
                sha256=good_sha,
            )
            with mock.patch.dict(OFFLINE_MODEL_CATALOG, {"InsecureLang": http_spec}):
                ok_http, msg_http, _p = download_language_model("InsecureLang", target_root=Path(tmp))
                self.assertFalse(ok_http)
                self.assertIn("https", msg_http.lower())

            # 6) Cancelled download aborts cleanly without leaving partial files
            cancel_ev = threading.Event()
            cancel_ev.set()
            with (
                mock.patch.dict(OFFLINE_MODEL_CATALOG, {"TestLang": fake_spec}),
                mock.patch("urllib.request.urlopen", return_value=_FakeResp()),
            ):
                ok_c, msg_c, _p = download_language_model("TestLang", target_root=Path(tmp), cancel_event=cancel_ev)
                self.assertFalse(ok_c)
                self.assertIn("cancel", msg_c.lower())
                self.assertFalse((Path(tmp) / f".{fake_spec.model_dir_name}.download.zip").exists())

    def test_08_no_code_path_uses_builtin_google_key_or_speech_recognition(self) -> None:
        """Static scan proves ZERO code paths in gesturevoice/ call recognize_google or import speech_recognition."""
        pkg_root = ROOT / "gesturevoice"
        offenders: list[str] = []
        for py_file in sorted(pkg_root.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "speech_recognition" or alias.name.startswith("speech_recognition."):
                            offenders.append(f"{py_file}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module and (
                        node.module == "speech_recognition" or node.module.startswith("speech_recognition.")
                    ):
                        offenders.append(f"{py_file}: from {node.module} import ...")
                elif isinstance(node, ast.Attribute) and node.attr == "recognize_google":
                    offenders.append(f"{py_file}:{node.lineno}: .recognize_google")
                elif isinstance(node, ast.Name) and node.id == "recognize_google":
                    offenders.append(f"{py_file}:{node.lineno}: recognize_google")
        self.assertEqual(offenders, [], f"Forbidden Google/SpeechRecognition references found: {offenders}")

    def test_09_settings_ui_marks_offline_languages_and_disables_online_without_key(self) -> None:
        """SettingsView marks languages accurately and disables online backup when no API key is saved."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            with mock.patch("gesturevoice.state.has_secret", return_value=False):
                ctrl = AppController(settings_path=cfg)
                ui = SettingsView(ctrl)
                try:
                    # Online backup option MUST be disabled when no API key is stored
                    model = ui.voice_engine_combo.model()
                    self.assertFalse(model.item(1).isEnabled())
                    self.assertEqual(ui.engine_status_lbl.text(), "Offline - audio stays on this PC")

                    # English (US) marked Offline ready; Spanish marked Unavailable offline (unless already downloaded)
                    en_idx = ui.lang_combo.findData("English (US)")
                    self.assertGreaterEqual(en_idx, 0)
                    self.assertIn("Offline ready", ui.lang_combo.itemText(en_idx))

                    es_idx = ui.lang_combo.findData("Spanish")
                    self.assertGreaterEqual(es_idx, 0)
                    if not is_language_available_offline("Spanish"):
                        self.assertIn("Unavailable offline", ui.lang_combo.itemText(es_idx))
                        ui.lang_combo.setCurrentIndex(es_idx)
                        # Must NEVER silently switch to online
                        self.assertEqual(ctrl.settings.voice_engine_mode, "offline_private")
                        self.assertEqual(ctrl.voice_engine_indicator, "Offline - audio stays on this PC")
                finally:
                    ui.close()
                    ctrl.shutdown()
                    self.app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
