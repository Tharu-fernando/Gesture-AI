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


if __name__ == "__main__":
    unittest.main(verbosity=2)
