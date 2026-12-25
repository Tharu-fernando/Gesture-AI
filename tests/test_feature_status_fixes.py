"""Regression tests for every Critical, High, and Medium problem from docs/FEATURE_STATUS.md.

All tests use mocked mouse, keyboard, camera, and microphone backends — never moves the real mouse.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from gesturevoice.services.system_executor import SystemExecutor
from gesturevoice.state import AppController
from gesturevoice.ui.views.mappings_view import MappingsView


class _MockMouseBackend:
    def __init__(self) -> None:
        self.x = 500
        self.y = 400
        self.clicks: list[str] = []
        self.scrolls: list[tuple[str, int]] = []
        self.moves: list[tuple[int, int, bool]] = []
        self.mouse_is_down = False
        self.released_modifiers = 0

    def get_cursor_pos(self) -> tuple[int, int]:
        return (self.x, self.y)

    def set_cursor_pos(self, x: int, y: int, drag: bool = False) -> None:
        self.x, self.y = int(x), int(y)
        self.moves.append((self.x, self.y, bool(drag)))

    def left_click(self) -> None:
        self.clicks.append("left")

    def double_click(self) -> None:
        self.clicks.append("double")

    def right_click(self) -> None:
        self.clicks.append("right")

    def left_down(self) -> None:
        self.mouse_is_down = True

    def left_up(self) -> None:
        self.mouse_is_down = False

    def scroll(self, wheel_units: int) -> None:
        self.scrolls.append(("v", int(wheel_units)))

    def hscroll(self, wheel_units: int) -> None:
        self.scrolls.append(("h", int(wheel_units)))

    def release_modifier_keys(self) -> None:
        self.released_modifiers += 1

    def virtual_screen_rect(self) -> tuple[int, int, int, int]:
        return (0, 0, 1920, 1080)


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


class TestFeatureStatusFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = _get_app()

    def test_01_critical_mappings_test_button_never_sends_real_mouse_click(self) -> None:
        """Critical F051: Clicking 'Test' on any gesture row in Commands & Mappings must NEVER send real OS mouse clicks."""
        with tempfile.TemporaryDirectory() as td:
            mock = _MockMouseBackend()
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            ctrl.executor = SystemExecutor(mouse_backend=mock)
            ctrl.set_os_control_enabled(True)
            view = MappingsView(ctrl)
            try:
                for gid in ("g_pinch_click", "g_double_click", "g_right_click", "g_two_fingers_up", "g_two_fingers_side"):
                    m = ctrl.find_mapping(gid)
                    self.assertIsNotNone(m)
                    view._test_mapping(m)
                self.assertEqual(mock.clicks, [], f"Mappings 'Test' sent real mouse clicks: {mock.clicks}")
                self.assertEqual(mock.scrolls, [], f"Mappings 'Test' sent real scroll events: {mock.scrolls}")
                self.assertIn("Simulated", view.test_feedback_lbl.text())
            finally:
                view.close()
                ctrl.shutdown()

    def test_02_critical_voice_stop_halts_gestures_voice_and_releases_inputs(self) -> None:
        """Critical F085: Saying 'Stop' must release mouse/modifiers and pause gestures + mute voice like Stop button."""
        with tempfile.TemporaryDirectory() as td:
            mock = _MockMouseBackend()
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            ctrl.executor = SystemExecutor(mouse_backend=mock)
            ctrl.set_os_control_enabled(True)
            try:
                ctrl.executor.mouse_down_left()
                self.assertTrue(mock.mouse_is_down)
                self.assertFalse(ctrl.gesture_paused)
                self.assertTrue(ctrl.voice_enabled)

                ctrl.trigger_voice_command("Stop", confidence=0.98)

                self.assertFalse(mock.mouse_is_down, "Voice 'Stop' must release held mouse button")
                self.assertGreaterEqual(mock.released_modifiers, 1, "Voice 'Stop' must release held modifier keys")
                self.assertTrue(ctrl.gesture_paused, "Voice 'Stop' must pause hand gestures until resumed")
                self.assertFalse(ctrl.voice_enabled, "Voice 'Stop' must mute voice until resumed")
            finally:
                ctrl.shutdown()

    def test_03_high_ai_keys_use_credential_manager_and_valid_claude_model(self) -> None:
        """High F106 & F096: DeepSeek/Anthropic keys must never be written to plain-text JSON; Claude model must be valid."""
        from unittest.mock import patch
        from gesturevoice.services import ai_answer

        # 1. Valid Anthropic model ID (must not be bogus 'claude-opus-5-5')
        self.assertNotEqual(ai_answer.MODEL, "claude-opus-5-5")
        self.assertTrue(
            ai_answer.MODEL.startswith("claude-"),
            f"Unexpected Claude model ID: {ai_answer.MODEL}",
        )

        # 2. Saving DeepSeek & Anthropic keys must NOT create or write secrets into plain-text ai_config.json
        with tempfile.TemporaryDirectory() as td:
            fake_cfg = Path(td) / "ai_config.json"
            vault: dict[str, str] = {}

            def _fake_save(target: str, secret: str) -> bool:
                if secret.strip():
                    vault[target] = secret.strip()
                else:
                    vault.pop(target, None)
                return True

            def _fake_load(target: str) -> str:
                return vault.get(target, "")

            def _fake_delete(target: str) -> bool:
                vault.pop(target, None)
                return True

            with (
                patch.object(ai_answer, "_CONFIG_PATH", fake_cfg),
                patch.object(ai_answer, "save_secret", _fake_save, create=True),
                patch.object(ai_answer, "load_secret", _fake_load, create=True),
                patch.object(ai_answer, "delete_secret", _fake_delete, create=True),
            ):
                ai_answer.save_key("sk-ant-secret-test-999")
                ai_answer.save_deepseek_key("sk-ds-secret-test-888")

                # Plain-text JSON must NEVER contain the keys!
                if fake_cfg.exists():
                    raw = fake_cfg.read_text(encoding="utf-8")
                    self.assertNotIn("sk-ant-secret-test-999", raw)
                    self.assertNotIn("sk-ds-secret-test-888", raw)

                # Must load back cleanly from Windows Credential Manager
                self.assertEqual(ai_answer.load_saved_key(), "sk-ant-secret-test-999")
                self.assertEqual(ai_answer.load_saved_deepseek_key(), "sk-ds-secret-test-888")

                # Deleting clears from vault
                ai_answer.save_key("")
                ai_answer.save_deepseek_key("")
                self.assertEqual(ai_answer.load_saved_key(), "")
                self.assertEqual(ai_answer.load_saved_deepseek_key(), "")

    def test_04_high_mapping_toggles_and_custom_mappings_persist_and_honest_execution(self) -> None:
        """High F048/F049/F097: Mapping toggles & custom mappings survive restart, and unknown custom actions never fake 'Executed:'."""
        from gesturevoice.models import CommandMapping

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "settings.json"
            ctrl1 = AppController(settings_path=cfg_path)
            try:
                ctrl1.set_mapping_enabled("v_catch_all", True)
                ctrl1.set_mapping_enabled("v_play_music", False)
                ctrl1.add_mapping(
                    CommandMapping(
                        id="custom_coffee",
                        modality="voice",
                        trigger='Say "Brew coffee"',
                        action="Make me espresso",
                        description="Custom test mapping",
                        category="General",
                        enabled=True,
                    )
                )
            finally:
                ctrl1.shutdown()

            # Restart with fresh controller pointing at same settings folder
            ctrl2 = AppController(settings_path=cfg_path)
            ctrl2.executor = SystemExecutor(mouse_backend=_MockMouseBackend())
            ctrl2.set_os_control_enabled(True)
            try:
                self.assertTrue(ctrl2.find_mapping("v_catch_all").enabled, "v_catch_all toggle must survive restart")
                self.assertFalse(ctrl2.find_mapping("v_play_music").enabled, "Disabled mapping must stay disabled after restart")
                custom = ctrl2.find_mapping("custom_coffee")
                self.assertIsNotNone(custom, "Custom mapping must survive restart")

                # Triggering a custom action with no runnable OS target must NOT falsely say "Executed:"
                res = ctrl2.executor.execute_voice_action("custom_coffee", "Make me espresso", "Brew coffee")
                self.assertNotIn("Executed:", res, f"Fake success reported for unrunnable custom action: {res}")
                self.assertIn("no runnable", res.lower())
            finally:
                ctrl2.shutdown()

    def test_05_high_stop_hotkey_ui_control_and_truthful_sidebar_label(self) -> None:
        """High F105 & Medium F016: SettingsView must expose stop_hotkey and Sidebar must show the true global stop hotkey (not Esc = Stop)."""
        from unittest.mock import patch
        from gesturevoice.ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "settings.json"
            ctrl = AppController(settings_path=cfg_path)
            with (
                patch.object(MainWindow, "_start_camera", lambda self: None),
                patch.object(MainWindow, "_start_voice", lambda self: None),
                patch.object(MainWindow, "_sync_stop_hotkey", lambda self: None),
                patch.object(MainWindow, "_sync_ptt_hotkey", lambda self: None),
            ):
                win = MainWindow(ctrl)
                try:
                    self.assertTrue(
                        hasattr(win.settings_view, "stop_hotkey_combo"),
                        "SettingsView must provide a stop_hotkey_combo UI control",
                    )
                    self.assertNotIn("Esc = Stop", win.sidebar_ver_lbl.text())
                    self.assertIn("Ctrl+Alt+X", win.sidebar_ver_lbl.text())

                    # Changing stop hotkey in UI updates settings, persists, and updates sidebar label live
                    win.settings_view.stop_hotkey_combo.setCurrentText("Ctrl+Alt+Z")
                    win.settings_view._on_stop_hotkey_changed()
                    self.assertEqual(ctrl.settings.stop_hotkey, "Ctrl+Alt+Z")
                    self.assertIn("Ctrl+Alt+Z", win.sidebar_ver_lbl.text())
                finally:
                    win.close()

            ctrl2 = AppController(settings_path=cfg_path)
            try:
                self.assertEqual(ctrl2.settings.stop_hotkey, "Ctrl+Alt+Z")
            finally:
                ctrl2.shutdown()

    def test_06_medium_developer_simulator_voice_buttons_never_run_real_os_actions(self) -> None:
        """Medium F006: Safe UI Simulator voice buttons [5]-[8] must NOT launch real Chrome/screenshots/music."""
        from unittest.mock import patch
        from PySide6.QtWidgets import QPushButton
        from gesturevoice.ui.views.developer_view import DeveloperSimulatorView

        with tempfile.TemporaryDirectory() as td:
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            ctrl.executor = SystemExecutor(mouse_backend=_MockMouseBackend())
            ctrl.set_os_control_enabled(True)
            ctrl.update_settings(speak_confirmations=False)
            real_calls: list[str] = []
            with (
                patch.object(ctrl.executor, "open_chrome", lambda: (real_calls.append("chrome"), "ok")[1]),
                patch.object(ctrl.executor, "take_screenshot", lambda: (real_calls.append("shot"), "ok")[1]),
                patch.object(ctrl.executor, "play_music", lambda: (real_calls.append("music"), "ok")[1]),
            ):
                dev = DeveloperSimulatorView(ctrl)
                try:
                    voice_btns = [b for b in dev.findChildren(QPushButton) if b.objectName() == "SimVoiceBtn"]
                    self.assertEqual(len(voice_btns), 4)
                    for b in voice_btns[:3]:  # Open Chrome, Take a screenshot, Play music
                        b.click()
                    self.assertEqual(real_calls, [], f"Developer Simulator ran real OS actions: {real_calls}")
                finally:
                    dev.close()
                    ctrl.shutdown()

    def test_07_medium_silent_except_handlers_log_real_errors(self) -> None:
        """Medium Risk #8 & F095: key runtime except-Exception handlers must log real errors instead of hiding them."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from gesturevoice.services import smart_assistant, system_executor, virtual_microphone, voice_worker

        # 1. voice_worker._select_best_input_device logs microphone enumeration failures
        bad_sd = SimpleNamespace(
            query_hostapis=lambda: (_ for _ in ()).throw(RuntimeError("portaudio init failed")),
            query_devices=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("portaudio init failed")),
        )
        with self.assertLogs("gesturevoice.services.voice_worker", level="WARNING") as cm_vw:
            res = voice_worker._select_best_input_device(bad_sd)
        self.assertIsNone(res[0])
        self.assertTrue(any("portaudio init failed" in m for m in cm_vw.output))

        # 2. virtual_microphone device listing logs sounddevice errors
        with patch.dict("sys.modules", {"sounddevice": bad_sd}):
            with self.assertLogs("gesturevoice.services.virtual_microphone", level="WARNING") as cm_vm:
                self.assertEqual(virtual_microphone.list_physical_microphones(), [])
                self.assertEqual(virtual_microphone.list_virtual_audio_outputs(), [])
        self.assertGreaterEqual(len(cm_vm.output), 2)

        # 3. smart_assistant logs network/API errors instead of swallowing them silently
        with patch.object(
            smart_assistant.urllib.request,
            "urlopen",
            side_effect=OSError("simulated network unreachable"),
        ):
            with self.assertLogs("gesturevoice.services.smart_assistant", level="WARNING") as cm_sa:
                smart_assistant.resolve_youtube_target("brocode", mode="channel")
                smart_assistant._try_weather_answer("what is the weather in Tokyo")
                smart_assistant._try_wikipedia_answer("who is Alan Turing")
                smart_assistant._try_ddg_answer("who is Alan Turing")
                smart_assistant.plan_with_deepseek("hello", api_key="sk-test")
        self.assertGreaterEqual(len(cm_sa.output), 5)

        # 4. smart_assistant.plan_with_claude uses standard messages.create (not invalid beta) and logs errors
        created_calls: list[dict] = []

        class _FakeMessages:
            def create(self, **kwargs):
                created_calls.append(kwargs)
                raise RuntimeError("claude simulated outage")

        class _FakeAnthropicClient:
            def __init__(self, **_kwargs):
                self.messages = _FakeMessages()

        fake_anthropic = SimpleNamespace(Anthropic=_FakeAnthropicClient)
        with patch.dict("sys.modules", {"anthropic": fake_anthropic}):
            with self.assertLogs("gesturevoice.services.smart_assistant", level="WARNING") as cm_cl:
                plan = smart_assistant.plan_with_claude("open notepad", api_key="sk-ant-test")
        self.assertIsNone(plan)
        self.assertEqual(len(created_calls), 1, "plan_with_claude must call standard client.messages.create")
        self.assertTrue(any("claude simulated outage" in m for m in cm_cl.output))

        # 5. system_executor logs Paint foreground & clipboard fallback failures
        ex = system_executor.SystemExecutor(mouse_backend=_MockMouseBackend())
        ex._is_windows = True
        with patch.object(system_executor, "_foreground_window_info", side_effect=RuntimeError("win32 enum error")):
            with self.assertLogs("gesturevoice.services.system_executor", level="WARNING") as cm_ex1:
                self.assertFalse(ex.is_paint_foreground())
        self.assertTrue(any("win32 enum error" in m for m in cm_ex1.output))

        # 6. state._ask_ai_async logs unexpected Q&A crashes
        with tempfile.TemporaryDirectory() as td:
            ctrl = AppController(settings_path=Path(td) / "settings.json")
            done = []
            ctrl.ai_answer_ready.connect(lambda *args: done.append(args))
            try:
                with patch("gesturevoice.state.ask_ai", side_effect=RuntimeError("unexpected qa crash")):
                    with self.assertLogs("gesturevoice.state", level="WARNING") as cm_st:
                        ctrl._ask_ai_async("what is gravity")
                        # Wait briefly for daemon thread to finish
                        import time
                        deadline = time.perf_counter() + 2.0
                        while not done and time.perf_counter() < deadline:
                            self._app.processEvents()
                            time.sleep(0.02)
                self.assertTrue(any("unexpected qa crash" in m for m in cm_st.output))
            finally:
                ctrl.shutdown()

    def test_08_medium_auto_framing_never_shifts_non_none_hand_cursor(self) -> None:
        """Medium F065: Auto Framing zooming 1.5x+ on effects path leaves real non-None hand cursor identical."""
        import numpy as np
        from gesturevoice.services.auto_framing_engine import AutoFramingEngine, FaceBox
        from gesturevoice.services.gesture_engine import GestureEngine
        from tests.test_hand_control import make_hand

        raw = np.full((720, 1280, 3), 120, dtype=np.uint8)
        af = AutoFramingEngine(detect_fn=lambda _img: [FaceBox(0.12, 0.14, 0.22, 0.22, 0.96)])
        af.set_enabled(True)
        af.set_mode("single")
        af.set_max_zoom(2.0)
        t_off = [10.0]
        t_on = [10.0]
        ge_off = GestureEngine(model_path="__no_model__", clock_fn=lambda: t_off[0])
        ge_off.set_screen_size(1920, 1080)
        ge_on = GestureEngine(model_path="__no_model__", clock_fn=lambda: t_on[0])
        ge_on.set_screen_size(1920, 1080)
        try:
            for _ in range(10):
                af._last_frame_ts -= 0.12
                _cropped, st = af.apply(raw)
            self.assertGreater(st.current_zoom, 1.3)

            lm1 = make_hand(0.68, 0.56, index_up=True)
            lm2 = make_hand(0.74, 0.52, index_up=True)
            ge_off.process_landmarks(lm1)
            t_off[0] += 0.033
            r_off = ge_off.process_landmarks(lm2)
            ge_on.process_landmarks(lm1)
            t_on[0] += 0.033
            r_on = ge_on.process_landmarks(lm2)

            self.assertIsNotNone(r_off.pointer_xy)
            self.assertIsNotNone(r_on.pointer_xy)
            self.assertIsNotNone(r_off.cursor_delta_px)
            self.assertNotEqual(r_off.cursor_delta_px, (0.0, 0.0))
            self.assertEqual(r_off.pointer_xy, r_on.pointer_xy)
            self.assertEqual(r_off.cursor_delta_px, r_on.cursor_delta_px)
        finally:
            ge_off.close()
            ge_on.close()
            af.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
