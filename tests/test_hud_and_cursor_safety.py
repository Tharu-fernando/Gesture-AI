"""Comprehensive mocked-mouse automated tests for Mini HUD safety, tray, cursor & UIPI detection."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QPushButton

from gesturevoice.services.gesture_engine import HandTrackingResult
from gesturevoice.services.ptt_hotkey import GlobalEmergencyStopHotkey
from gesturevoice.services.system_executor import SystemExecutor, UIPI_BLOCKED_MESSAGE
from gesturevoice.state import AppController
from gesturevoice.ui.floating_hud import clamp_point_to_visible_screens
from gesturevoice.ui.main_window import MainWindow

_APP = QApplication.instance() or QApplication([])


class _MockMouse:
    def __init__(self, vrect: tuple[int, int, int, int] = (0, 0, 1920, 1080)) -> None:
        self._vrect = vrect
        self.x = vrect[0] + vrect[2] // 2
        self.y = vrect[1] + vrect[3] // 2
        self.elevated = False
        self.events: list[tuple] = []

    def virtual_screen_rect(self) -> tuple[int, int, int, int]:
        return self._vrect

    def get_cursor_pos(self) -> tuple[int, int]:
        return (self.x, self.y)

    def set_cursor_pos(self, x: int, y: int, drag: bool = False) -> None:
        self.x, self.y = x, y
        self.events.append(("move", x, y, drag))

    def left_down(self) -> None:
        self.events.append(("left_down",))

    def left_up(self) -> None:
        self.events.append(("left_up",))

    def left_click(self) -> None:
        self.events.append(("left_click",))

    def double_click(self) -> None:
        self.events.append(("double_click",))

    def right_click(self) -> None:
        self.events.append(("right_click",))

    def scroll(self, units: int) -> None:
        self.events.append(("scroll", units))

    def hscroll(self, units: int) -> None:
        self.events.append(("hscroll", units))

    def is_foreground_elevated(self) -> bool:
        return self.elevated


class TestHUDAndCursorSafety(unittest.TestCase):
    """Covers all Mini HUD, emergency stop, tray, UIPI, multi-monitor, and DPI safety items."""

    def _make_app(self, mock: _MockMouse, td: str) -> tuple[AppController, MainWindow]:
        ctrl = AppController(settings_path=Path(td) / "settings.json")
        ctrl.executor = SystemExecutor(mouse_backend=mock)
        ctrl.set_camera_enabled(False)
        ctrl.set_voice_enabled(False)
        win = MainWindow(ctrl)
        win._stop_voice()
        return ctrl, win

    def test_01_demo_click_removed_and_no_hud_button_sends_real_mouse_click(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = _MockMouse()
            ctrl, win = self._make_app(mock, td)
            try:
                hud = win.floating_hud
                btn_texts = [b.text() for b in hud.findChildren(QPushButton)]
                self.assertFalse(any("demo" in t.lower() for t in btn_texts), f"Demo button still present: {btn_texts}")
                # Click every safe HUD button (Pause, Expand, Mute) -> ZERO mouse clicks
                hud.pause_btn.click()
                hud.expand_btn.click()
                hud.mic_btn.click()
                clicks = [e for e in mock.events if e[0] in ("left_click", "double_click", "right_click", "left_down")]
                self.assertEqual(clicks, [])
            finally:
                win.close()
                _APP.processEvents()

    def test_02_stop_releases_buttons_and_pauses_hand_control_until_resumed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = _MockMouse()
            ctrl, win = self._make_app(mock, td)
            try:
                # Start a drag so mouse button is held down
                ctrl.executor.mouse_down_left()
                self.assertTrue(ctrl.executor.dragging)

                # Hit Stop -> must release button AND pause gestures
                ctrl.stop_all_operations()
                self.assertFalse(ctrl.executor.dragging)
                self.assertTrue(ctrl.gesture_paused)
                self.assertIn(("left_up",), mock.events)

                # Subsequent hand move/click MUST NOT move or click the mouse!
                before_n = len(mock.events)
                res_move = HandTrackingResult(
                    hand_present=True, gesture_id="g_index_move", cursor_delta_px=(40.0, 20.0), confidence=0.95
                )
                res_click = HandTrackingResult(
                    hand_present=True, gesture_id="g_pinch_click", discrete_trigger=True, confidence=0.95
                )
                ctrl.execute_fast_hand_action(res_move)
                ctrl.execute_fast_hand_action(res_click)
                self.assertEqual(len(mock.events), before_n, "Hand still moved/clicked mouse after Stop!")

                # Explicitly resume -> hand moves mouse again
                ctrl.set_gesture_paused(False, source="Test")
                ctrl.execute_fast_hand_action(res_move)
                self.assertGreater(len(mock.events), before_n)
            finally:
                win.close()
                _APP.processEvents()

    def test_03_global_emergency_stop_hotkey_registers_and_unregisters_cleanly(self) -> None:
        hk = GlobalEmergencyStopHotkey()
        ok, msg = hk.register("Ctrl+Alt+X")
        try:
            self.assertTrue(ok, f"Expected Ctrl+Alt+X to register cleanly: {msg}")
            self.assertEqual(hk.active_hotkey, "Ctrl+Alt+X")
        finally:
            hk.unregister()
            self.assertFalse(hk.registered)

    def test_04_mouse_released_on_camera_loss_and_hand_loss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = _MockMouse()
            ctrl, win = self._make_app(mock, td)
            try:
                ctrl.executor.mouse_down_left()
                self.assertTrue(ctrl.executor.dragging)
                ctrl.update_camera_status("Camera #0 disconnected", False)
                self.assertFalse(ctrl.executor.dragging)
                self.assertEqual(ctrl.hud_state_label, "Camera lost")

                # Reconnect camera (simulated), start drag, then lose hand -> must release!
                ctrl._camera_enabled = True
                ctrl.update_camera_status("Camera #0 Live", True)
                ctrl.executor.mouse_down_left()
                ctrl.execute_fast_hand_action(HandTrackingResult(hand_present=False, tracking_lost_grace=False))
                self.assertFalse(ctrl.executor.dragging)
            finally:
                win.close()
                _APP.processEvents()

    def test_05_hud_focus_compact_expand_clamp_truthful_states_and_close_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock = _MockMouse()
            ctrl, win = self._make_app(mock, td)
            try:
                hud = win.floating_hud
                # Non-focus-stealing flags
                self.assertTrue(bool(hud.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus))
                self.assertTrue(hud.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating))
                # Compact by default with expand option
                self.assertLessEqual(hud.width(), 300)
                hud.expand_btn.click()
                self.assertGreater(hud.width(), 320)

                # Off-screen position clamped back onto visible monitor
                clamped = clamp_point_to_visible_screens(QPoint(99999, 99999), hud.width(), hud.height())
                self.assertLess(clamped.x(), 20000)
                self.assertLess(clamped.y(), 20000)

                # Truthful states: Camera lost -> No hand -> Moving -> Drag -> Preview -> Paused
                self.assertEqual(ctrl.hud_state_label, "Camera lost")
                ctrl._camera_enabled = True
                ctrl.update_camera_status("Live", True)
                self.assertEqual(ctrl.hud_state_label, "No hand")

                r_mv = HandTrackingResult(hand_present=True, gesture_id="g_index_move", cursor_delta_px=(5.0, 2.0))
                ctrl.handle_hand_tracking(r_mv)
                self.assertEqual(ctrl.hud_state_label, "Moving")

                ctrl.set_os_control_enabled(False)
                self.assertEqual(ctrl.hud_state_label, "Preview")
                ctrl.set_os_control_enabled(True)

                ctrl.set_gesture_paused(True, source="Test")
                self.assertEqual(ctrl.hud_state_label, "Paused")

                # Switch to HUD, then simulate Alt+F4 close on HUD -> MUST restore MainWindow (never headless!)
                win._switch_hud_mode(True)
                _APP.processEvents()
                self.assertTrue(hud.isVisible())
                self.assertFalse(win.isVisible())

                hud.close()
                _APP.processEvents()
                self.assertTrue(win.isVisible(), "Closing HUD left GestureVoice running with no visible window!")

                # Tray icon exists with all 4 required actions
                self.assertIsNotNone(win.tray_icon)
                assert win.tray_icon is not None
                menu_texts = [a.text() for a in win.tray_icon.contextMenu().actions() if a.text()]
                self.assertIn("Show Dashboard", menu_texts)
                self.assertIn("Show HUD", menu_texts)
                self.assertTrue(any("Pause" in t or "Resume" in t for t in menu_texts))
                self.assertIn("Exit", menu_texts)
            finally:
                win.close()
                _APP.processEvents()

    def test_06_multi_monitor_negative_coords_and_uipi_elevated_window_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Dual-monitor spanning negative X (-1920..+1919) and negative Y (-200..+1079)
            mock = _MockMouse(vrect=(-1920, -200, 3840, 1280))
            ctrl, win = self._make_app(mock, td)
            try:
                ctrl._camera_enabled = True
                ctrl.update_camera_status("Live", True)
                # Move far left onto negative secondary monitor & clamp at exact real edge (-1920, -200)
                x, y = ctrl.executor.move_cursor_by_delta(-3000.0, -2000.0)
                self.assertEqual((x, y), (-1920, -200))
                # Move to far right-bottom real edge (1919, 1079)
                x2, y2 = ctrl.executor.move_cursor_by_delta(5000.0, 2000.0)
                self.assertEqual((x2, y2), (1919, 1079))

                # Click, double-click, right-click, drag, scroll all work cleanly
                self.assertNotEqual(ctrl.executor.click_mouse(), UIPI_BLOCKED_MESSAGE)
                self.assertNotEqual(ctrl.executor.double_click_mouse(), UIPI_BLOCKED_MESSAGE)
                self.assertNotEqual(ctrl.executor.right_click_mouse(), UIPI_BLOCKED_MESSAGE)
                self.assertNotEqual(ctrl.executor.scroll_smooth(120), UIPI_BLOCKED_MESSAGE)

                # Elevated foreground app (e.g. Task Manager) -> MUST report UIPI blocked, NEVER false success!
                mock.elevated = True
                ev_before = len(mock.events)
                res_clk = HandTrackingResult(hand_present=True, gesture_id="g_pinch_click", discrete_trigger=True)
                ctrl.execute_fast_hand_action(res_clk)
                ctrl.handle_hand_tracking(res_clk)
                self.assertEqual(len(mock.events), ev_before, "Must not send/report success on elevated app")
                self.assertEqual(ctrl.hud_state_label, UIPI_BLOCKED_MESSAGE)
                self.assertEqual(ctrl.executor.click_mouse(), UIPI_BLOCKED_MESSAGE)
            finally:
                win.close()
                _APP.processEvents()

    def test_07_importing_state_does_not_force_legacy_dpi_before_qt(self) -> None:
        # Subprocess check: importing gesturevoice.state must NOT import pyautogui eagerly!
        code = (
            "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
            "import gesturevoice.state; "
            "print('PYAUTOGUI_IMPORTED=' + str('pyautogui' in sys.modules))"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        self.assertIn("PYAUTOGUI_IMPORTED=False", out, f"pyautogui imported eagerly before QApplication: {out}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
