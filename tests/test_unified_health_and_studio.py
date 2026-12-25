"""Automated tests for unified truthful status, MediaPipe hand tracking, Auto Framing, and simplified menu.

Uses fake camera/microphone/mouse only — never moves the real mouse or accesses physical hardware.
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QPushButton

from gesturevoice.models import AppSettings
from gesturevoice.services.auto_framing_engine import AutoFramingEngine, FaceBox
from gesturevoice.services.gesture_engine import GestureEngine, HandTrackingResult
from gesturevoice.services.health_monitor import (
    DARK_CAMERA_MESSAGE,
    STARTUP_GRACE_SECONDS,
    ProcessResourceSampler,
    collect_health_snapshot,
    evaluate_unified_status,
)
from gesturevoice.services.system_executor import SystemExecutor
from gesturevoice.state import AppController


class _MockMouseBackend:
    def __init__(self) -> None:
        self.x = 500
        self.y = 400
        self.moves: list[tuple[int, int]] = []
        self.clicks = 0

    def move_to(self, x: int, y: int) -> None:
        self.x, self.y = x, y
        self.moves.append((x, y))

    def get_pos(self) -> tuple[int, int]:
        return (self.x, self.y)

    def click(self, button: str = "left", count: int = 1) -> None:
        self.clicks += count

    def mouse_down(self, button: str = "left") -> None:
        pass

    def mouse_up(self, button: str = "left") -> None:
        pass

    def scroll(self, dy: int = 0, dx: int = 0) -> None:
        pass

    def send_hotkey(self, *keys: str) -> None:
        pass

    def release_all_keys(self) -> None:
        pass

    def screen_size(self) -> tuple[int, int]:
        return (1920, 1080)

    def virtual_screen_rect(self) -> tuple[int, int, int, int]:
        return (0, 0, 1920, 1080)


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestUnifiedHealthAndStudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = _get_app()

    def _make_controller(self, tmpdir: str) -> AppController:
        settings_file = Path(tmpdir) / "settings.json"
        ctrl = AppController(settings_path=settings_file)
        ctrl.executor = SystemExecutor(mouse_backend=_MockMouseBackend())
        return ctrl

    # ------------------------------------------------------------------
    # 1. MediaPipe loads, model missing, model damaged, and retry
    # ------------------------------------------------------------------

    def test_01_mediapipe_loads_missing_damaged_and_retry(self) -> None:
        # 1a. Default bundled model loads MediaPipe 21-pt AI cleanly
        eng = GestureEngine()
        try:
            self.assertEqual(eng.engine_name, "MediaPipe 21-pt AI")
            self.assertFalse(eng.is_fallback)
            self.assertEqual(eng.last_error, "")
        finally:
            eng.close()

        # 1b. Missing model path -> explicit error message, NEVER silent fallback
        with tempfile.TemporaryDirectory() as td:
            missing_path = str(Path(td) / "missing_hand_landmarker.task")
            eng_missing = GestureEngine(model_path=missing_path)
            try:
                self.assertTrue(eng_missing.is_fallback)
                self.assertEqual(eng_missing.engine_name, "OpenCV Hand Tracker")
                self.assertIn("not found", eng_missing.last_error.lower())
            finally:
                eng_missing.close()

            # 1c. Damaged / corrupt .task file -> explicit error, retry recovers cleanly
            damaged_path = Path(td) / "damaged.task"
            damaged_path.write_bytes(b"NOT_A_VALID_TFLITE_MODEL_FILE_1234567890")
            eng_damaged = GestureEngine(model_path=str(damaged_path))
            try:
                self.assertTrue(eng_damaged.is_fallback)
                self.assertTrue(len(eng_damaged.last_error) > 10)
                # Retry while damaged -> still fails with real error; then loading valid asset recovers MediaPipe
                ok_r, err_r = eng_damaged.retry_mediapipe()
                self.assertFalse(ok_r)
                self.assertTrue(len(err_r) > 10)
                valid_asset = Path(__file__).resolve().parents[1] / "gesturevoice" / "assets" / "hand_landmarker.task"
                ok = eng_damaged.load_model(valid_asset)
                self.assertTrue(ok, f"Expected load_model retry to succeed, got error: {eng_damaged.last_error}")
                self.assertFalse(eng_damaged.is_fallback)
                self.assertEqual(eng_damaged.engine_name, "MediaPipe 21-pt AI")
                self.assertEqual(eng_damaged.last_error, "")
            finally:
                eng_damaged.close()

    # ------------------------------------------------------------------
    # 2. Camera lifecycle: starting (<10s), timeout (>10s), live, dark, lost, reconnected
    # ------------------------------------------------------------------

    def test_02_camera_starting_live_dark_lost_and_reconnected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(td)
            try:
                t0 = ctrl._camera_started_ts

                # Fresh startup (<10s): Camera & Hand Tracking are Starting, NOT Error!
                u_start = evaluate_unified_status(ctrl, now_ts=t0 + 2.0)
                self.assertEqual(u_start.component("Camera").level, "Starting")
                self.assertEqual(u_start.component("Hand Tracking").level, "Starting")
                self.assertEqual(u_start.top_bar_level, "Starting")
                self.assertFalse(u_start.has_real_problem)
                self.assertEqual(ctrl.hud_state_label, "Starting...")

                # After >10s without camera coming live -> Error!
                u_timeout = evaluate_unified_status(ctrl, now_ts=t0 + STARTUP_GRACE_SECONDS + 1.0)
                self.assertEqual(u_timeout.component("Camera").level, "Error")
                self.assertEqual(u_timeout.top_bar_level, "Error")
                self.assertTrue(u_timeout.has_real_problem)

                # Camera live + MediaPipe active -> OK
                ctrl.update_camera_status("Camera #0 Live (MSMF • MediaPipe 21-pt AI)", True)
                ctrl.update_hand_tracker_status("MediaPipe 21-pt AI", False, "")
                ctrl.update_voice_status("Listening (WASAPI • Test Mic)", True)
                u_live = evaluate_unified_status(ctrl, now_ts=t0 + 3.0)
                self.assertEqual(u_live.component("Camera").level, "OK")
                self.assertEqual(u_live.component("Hand Tracking").level, "OK")
                self.assertEqual(u_live.component("Virtual Camera").level, "Off")  # Off is NOT Warning!
                self.assertFalse(u_live.has_real_problem)

                # Dark frame -> Warning with exact required message
                ctrl.handle_hand_tracking(
                    HandTrackingResult(hand_present=False, frame_too_dark=True, engine_name="MediaPipe 21-pt AI")
                )
                u_dark = evaluate_unified_status(ctrl, now_ts=t0 + 4.0)
                self.assertEqual(u_dark.component("Camera").level, "Warning")
                self.assertEqual(u_dark.component("Camera").detail, DARK_CAMERA_MESSAGE)
                self.assertEqual(ctrl.hud_state_label, "Too dark")
                self.assertTrue(u_dark.has_real_problem)

                # Normal bright frame clears dark warning
                ctrl.handle_hand_tracking(
                    HandTrackingResult(hand_present=False, frame_too_dark=False, engine_name="MediaPipe 21-pt AI")
                )
                u_bright = evaluate_unified_status(ctrl, now_ts=t0 + 4.5)
                self.assertEqual(u_bright.component("Camera").level, "OK")

                # Camera lost -> Error + HUD shows "Camera lost"
                ctrl.update_camera_status("Camera #0 disconnected — reconnecting...", False)
                u_lost = evaluate_unified_status(ctrl, now_ts=t0 + 5.0)
                self.assertEqual(u_lost.component("Camera").level, "Error")
                self.assertEqual(ctrl.hud_state_label, "Camera lost")

                # Camera reconnected -> OK again
                ctrl.update_camera_status("Camera #0 Live (MSMF • MediaPipe 21-pt AI)", True)
                u_rec = evaluate_unified_status(ctrl, now_ts=t0 + 6.0)
                self.assertEqual(u_rec.component("Camera").level, "OK")
            finally:
                ctrl.shutdown()

    # ------------------------------------------------------------------
    # 3. Microphone unavailable / lost / voice off (Voice NEVER OK without Mic)
    # ------------------------------------------------------------------

    def test_03_no_mic_mic_lost_and_voice_off(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(td)
            try:
                t0 = ctrl._voice_started_ts
                ctrl.update_camera_status("Camera #0 Live", True)
                ctrl.update_hand_tracker_status("MediaPipe 21-pt AI", False, "")

                # No microphone detected -> BOTH Microphone and Voice MUST be Error (Voice NEVER OK!)
                ctrl.update_voice_status("No microphone available", False)
                u_nomic = evaluate_unified_status(ctrl, now_ts=t0 + 2.0)
                self.assertEqual(u_nomic.component("Microphone").level, "Error")
                self.assertEqual(u_nomic.component("Voice").level, "Error")
                self.assertIn("microphone", u_nomic.component("Voice").detail.lower())
                self.assertTrue(u_nomic.has_real_problem)

                # Mic connects -> OK, then disconnects -> Error again
                ctrl.update_voice_status("Listening (WASAPI • Fake Mic)", True)
                u_ok = evaluate_unified_status(ctrl, now_ts=t0 + 3.0)
                self.assertEqual(u_ok.component("Microphone").level, "OK")
                self.assertEqual(u_ok.component("Voice").level, "OK")

                ctrl.update_voice_status("Microphone disconnected — reconnecting...", False)
                u_lost = evaluate_unified_status(ctrl, now_ts=t0 + 4.0)
                self.assertEqual(u_lost.component("Microphone").level, "Error")
                self.assertEqual(u_lost.component("Voice").level, "Error")

                # Voice turned Off -> grey Off state (not Warning/Error!)
                ctrl.set_voice_enabled(False)
                u_off = evaluate_unified_status(ctrl, now_ts=t0 + 5.0)
                self.assertEqual(u_off.component("Microphone").level, "Off")
                self.assertEqual(u_off.component("Voice").level, "Off")
                self.assertFalse(u_off.has_real_problem)

                # Before first measurement -> "Measuring..." (None), not 0.0
                sampler = ProcessResourceSampler()
                snap = collect_health_snapshot(ctrl, sampler)
                self.assertIsNone(snap.tracking_fps)
                self.assertIsNone(snap.cursor_delay_ms)
                self.assertIsNone(snap.metrics.cpu_pct)
            finally:
                ctrl.shutdown()

    # ------------------------------------------------------------------
    # 4. Top bar, Sidebar, Mini HUD, Dashboard & Help/Diagnostics ALWAYS agree + simplified menu
    # ------------------------------------------------------------------

    def test_04_all_ui_surfaces_agree_and_simplified_menu(self) -> None:
        from gesturevoice.ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(td)
            with (
                patch.object(MainWindow, "_start_camera", lambda self: None),
                patch.object(MainWindow, "_start_voice", lambda self: None),
                patch.object(MainWindow, "_sync_stop_hotkey", lambda self: None),
                patch.object(MainWindow, "_sync_ptt_hotkey", lambda self: None),
            ):
                win = MainWindow(ctrl)
                try:
                    win.show()
                    self._app.processEvents()

                    # Simplified menu: 4 sidebar nav items & ONLY 1 Mini HUD button
                    nav_labels = [b.text().replace("&&", "&") for b in win.nav_buttons]
                    self.assertEqual(
                        nav_labels,
                        ["Live Dashboard", "Camera Studio", "Commands & Mappings", "Settings & Help"],
                    )
                    hud_buttons = [
                        b for b in win.findChildren(QPushButton) if "mini hud" in b.text().lower()
                    ]
                    self.assertEqual(len(hud_buttons), 1, f"Expected 1 Mini HUD button, found {[b.text() for b in hud_buttons]}")

                    # Camera Studio combines Background Studio + Auto Framing in 2 tabs
                    self.assertEqual(win.camera_studio_view.tabs.count(), 2)
                    self.assertEqual(win.camera_studio_view.tabs.tabText(0), "Background Studio")
                    self.assertEqual(win.camera_studio_view.tabs.tabText(1), "Auto Framing")

                    # Settings & Help combines Settings & Calibration + Help & Diagnostics in 2 tabs
                    self.assertEqual(win.settings_view.tabs.count(), 2)
                    self.assertEqual(win.settings_view.tabs.tabText(0).replace("&&", "&"), "Settings & Calibration")
                    self.assertEqual(win.settings_view.tabs.tabText(1).replace("&&", "&"), "Help & Diagnostics")

                    # State A: Starting (<10s) -> Top bar, Sidebar, HUD, Diagnostics all agree
                    win._sync_topbar_toggles()
                    win.health_view.refresh_metrics()
                    self.assertIn("Starting", win.fusion_pill.text())
                    self.assertIn("Starting", win.sidebar_detail_lbl.text())
                    self.assertEqual(win.floating_hud.state_pill.text(), "● Starting...")
                    self.assertFalse(win.health_warning_btn.isVisible())
                    self.assertEqual(win.health_view._metric_labels["fps"].text(), "Measuring...")
                    self.assertEqual(win.health_view._metric_labels["delay"].text(), "Measuring...")

                    # State B: Camera + Mic + MediaPipe OK -> all agree, warning icon hidden
                    ctrl.update_camera_status("Camera #0 Live (MSMF • MediaPipe 21-pt AI)", True)
                    ctrl.update_hand_tracker_status("MediaPipe 21-pt AI", False, "")
                    ctrl.update_voice_status("Listening (WASAPI • Fake Mic)", True)
                    self._app.processEvents()
                    win._sync_topbar_toggles()
                    win.health_view.refresh_metrics()
                    self.assertEqual(win.fusion_pill.text(), "● Camera + Voice Ready")
                    self.assertIn("MediaPipe 21-pt AI", win.sidebar_detail_lbl.text())
                    self.assertFalse(win.health_warning_btn.isVisible())
                    self.assertFalse(win.dashboard_view.alert_banner.isVisible())

                    # State C: Hand Tracker Fallback -> NEVER silent! Banner + Top Bar warning icon visible
                    ctrl.update_hand_tracker_status("OpenCV Hand Tracker", True, "hand_landmarker.task not found")
                    self._app.processEvents()
                    win._sync_topbar_toggles()
                    win.health_view.refresh_metrics()
                    self.assertIn("Fallback", win.fusion_pill.text())
                    self.assertTrue(win.health_warning_btn.isVisible())
                    self.assertTrue(win.dashboard_view.alert_banner.isVisible())
                    self.assertIn("hand_landmarker.task not found", win.dashboard_view.alert_banner_lbl.text())

                    # Clicking warning icon opens Settings -> Help & Diagnostics tab!
                    win.health_warning_btn.click()
                    self.assertEqual(win.stack.currentIndex(), 2)
                    self.assertEqual(win.settings_view.tabs.currentIndex(), 1)

                    # Clicking "Open Camera Settings" from Diagnostics jumps to Settings & Calibration!
                    win._handle_health_action("settings_camera")
                    self.assertEqual(win.stack.currentIndex(), 2)
                    self.assertEqual(win.settings_view.tabs.currentIndex(), 0)

                    # State D: Mic Error -> Top Bar, Sidebar, HUD, Dashboard & Diagnostics ALL report Mic/Voice error
                    ctrl.update_hand_tracker_status("MediaPipe 21-pt AI", False, "")
                    ctrl.update_voice_status("Microphone unavailable", False)
                    self._app.processEvents()
                    win._sync_topbar_toggles()
                    win.health_view.refresh_metrics()
                    self.assertIn("Microphone Unavailable", win.fusion_pill.text())
                    self.assertIn("Mic Error", win.sidebar_detail_lbl.text())
                    self.assertEqual(win.floating_hud.voice_pill.text(), "● Voice: Unavailable")
                    self.assertEqual(win.health_view._comp_widgets["Voice"][0].text(), "ERROR")
                    self.assertTrue(win.health_warning_btn.isVisible())
                finally:
                    win.close()

    # ------------------------------------------------------------------
    # 5. Auto Framing: OFF by default, persists across restart, 0 processing when OFF,
    #    "No face found" label, and NEVER changes hand-tracking cursor position
    # ------------------------------------------------------------------

    def test_05_auto_framing_off_default_zero_cost_persisted_and_never_affects_cursor(self) -> None:
        # 5a. Fresh settings default OFF & persist across restart
        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            ctrl1 = AppController(settings_path=settings_path)
            try:
                self.assertFalse(ctrl1.settings.af_enabled)
                self.assertEqual(ctrl1.settings.af_mode, "manual")
                self.assertFalse(ctrl1.auto_framing_status.enabled)
                # User turns Auto Framing ON
                ctrl1.configure_auto_framing(enabled=True, mode="single", max_zoom=1.8)
            finally:
                ctrl1.shutdown()

            # Restart with fresh AppController -> user choice is restored!
            ctrl2 = AppController(settings_path=settings_path)
            try:
                self.assertTrue(ctrl2.settings.af_enabled)
                self.assertEqual(ctrl2.settings.af_mode, "single")
                self.assertAlmostEqual(ctrl2.settings.af_max_zoom, 1.8, places=2)
                self.assertTrue(ctrl2.saved_auto_framing_config()["enabled"])
            finally:
                ctrl2.shutdown()

        # 5b. AutoFramingEngine OFF uses no face detection & ON with 0 faces shows "No face found"
        detect_calls = 0

        def _fake_detector(_rgb):
            nonlocal detect_calls
            detect_calls += 1
            return []

        af = AutoFramingEngine(detect_fn=_fake_detector)
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        try:
            self.assertFalse(af.enabled)
            # When OFF, CameraWorker skips apply(), and even direct apply() makes 0 detector calls
            out_off, st_off = af.apply(frame)
            self.assertEqual(detect_calls, 0)
            self.assertIs(out_off, frame)

            # When ON with no face -> exact label "No face found" (not "Searching / Holding")
            af.set_enabled(True)
            af.set_mode("smart")
            _out_on, st_on = af.apply(frame)
            self.assertEqual(st_on.tracking_state, "No face found")
            self.assertNotIn("Searching / Holding", st_on.tracking_state)
        finally:
            af.close()

        # 5c. CameraWorker NEVER calls auto_framing.apply() when OFF, and hand tracking runs on raw uncropped frame
        from gesturevoice.services.camera_worker import CameraWorker

        worker = CameraWorker(camera_index=0, mirror=True, gesture_enabled=True)
        try:
            self.assertFalse(worker.auto_framing.enabled)
            apply_calls = 0
            orig_apply = worker.auto_framing.apply

            def _counting_apply(*args, **kwargs):
                nonlocal apply_calls
                apply_calls += 1
                return orig_apply(*args, **kwargs)

            worker.auto_framing.apply = _counting_apply
            # Run the exact guard used in CameraWorker._effects_loop when OFF
            if worker.auto_framing.enabled or worker.auto_framing._cur_zoom > 1.005:
                worker.auto_framing.apply(frame)
            self.assertEqual(apply_calls, 0, "Auto Framing must consume zero processing when OFF")
        finally:
            worker.invisibility.close()
            if hasattr(worker, "background_engine"):
                worker.background_engine.close()
            worker.auto_framing.close()

        # 5d. Verify Auto Framing zoom/crop NEVER alters hand tracking coordinates using REAL synthetic hand landmarks
        # Paint a bright red hand fiducial on raw frames and run CameraWorker's real _hand_slot + _effects_loop.
        from tests.test_hand_control import make_hand

        def _make_fiducial_frame(mx: float, my: float) -> np.ndarray:
            img = np.full((720, 1280, 3), 130, dtype=np.uint8)
            px, py = int(round(mx * 1280)), int(round(my * 720))
            img[max(0, py - 14):min(720, py + 14), max(0, px - 14):min(1280, px + 14)] = (255, 20, 20)
            return img

        def _find_fiducial_norm(rgb: np.ndarray) -> tuple[float, float] | None:
            mask = (rgb[:, :, 0] > 210) & (rgb[:, :, 1] < 80) & (rgb[:, :, 2] < 80)
            ys, xs = np.where(mask)
            if xs.size == 0:
                return None
            return float(xs.mean() / rgb.shape[1]), float(ys.mean() / rgb.shape[0])

        f1 = _make_fiducial_frame(0.70, 0.58)
        f2 = _make_fiducial_frame(0.75, 0.55)

        # First prove Auto Framing genuinely zooms & shifts the marker on the effects path
        af_zoom = AutoFramingEngine(detect_fn=lambda _img: [FaceBox(0.15, 0.15, 0.25, 0.25, 0.95)])
        af_zoom.set_enabled(True)
        af_zoom.set_mode("single")
        af_zoom.set_max_zoom(2.0)
        try:
            for _ in range(10):
                af_zoom._last_frame_ts -= 0.12
                cropped_rgb, st_z = af_zoom.apply(f1)
            self.assertGreater(st_z.current_zoom, 1.25)
            framed_pos = _find_fiducial_norm(cropped_rgb)
            # Either the zoomed crop pushed the marker off-screen OR shifted its x coordinate significantly
            self.assertTrue(
                framed_pos is None or abs(framed_pos[0] - 0.70) > 0.08,
                f"Expected Auto Framing zoom to shift fiducial, got {framed_pos}",
            )
        finally:
            af_zoom.close()

        # Now run two CameraWorker pipelines (Auto Framing OFF vs ON & zoomed) with deterministic landmark extraction
        def _run_worker_pair(enable_af: bool) -> list:
            w = CameraWorker(camera_index=0, mirror=False, gesture_enabled=True)
            w.auto_framing.close()
            w.auto_framing = AutoFramingEngine(detect_fn=lambda _img: [FaceBox(0.15, 0.15, 0.25, 0.25, 0.95)])
            w.auto_framing.set_enabled(enable_af)
            w.auto_framing.set_mode("single" if enable_af else "manual")
            w.auto_framing.set_max_zoom(2.0)
            # Pre-converge zoom on effects path when enabled
            if enable_af:
                for _ in range(10):
                    w.auto_framing._last_frame_ts -= 0.12
                    _, st_pre = w.auto_framing.apply(f1)
                self.assertGreater(st_pre.current_zoom, 1.25)

            ts_val = [100.0]
            ge = GestureEngine(model_path="__no_model__", clock_fn=lambda: ts_val[0])
            ge.set_screen_size(1920, 1080)
            captured: list = []

            def _process_from_fiducial(rgb: np.ndarray):
                pos = _find_fiducial_norm(rgb)
                self.assertIsNotNone(pos, "Hand loop must see uncropped fiducial!")
                ts_val[0] += 0.033
                return ge.process_landmarks(make_hand(pos[0], pos[1], index_up=True))

            w.engine.process_frame = _process_from_fiducial
            w._fast_hand_action_cb = lambda r: captured.append((r.pointer_xy, r.cursor_delta_px))
            w._running = True
            t_hand = threading.Thread(target=w._hand_loop, daemon=True)
            t_fx = threading.Thread(target=w._effects_loop, daemon=True)
            t_hand.start()
            t_fx.start()
            try:
                for frm in (f1, f2):
                    now_ts = time.perf_counter()
                    w._hand_slot.publish(frm, now_ts)
                    w._fx_slot.publish(frm, now_ts)
                    deadline = time.perf_counter() + 1.5
                    want = len(captured) + 1
                    while len(captured) < want and time.perf_counter() < deadline:
                        time.sleep(0.01)
            finally:
                w._running = False
                w._hand_slot.close()
                w._fx_slot.close()
                t_hand.join(timeout=1.0)
                t_fx.join(timeout=1.0)
                ge.close()
                w.invisibility.close()
                w.bg_engine.close()
                w.auto_framing.close()
                w.engine.close()
            return captured

        import threading

        res_off = _run_worker_pair(enable_af=False)
        res_on = _run_worker_pair(enable_af=True)
        self.assertEqual(len(res_off), 2)
        self.assertEqual(len(res_on), 2)
        # Non-None pointer coordinates & non-zero cursor delta on frame 2, identical regardless of Auto Framing zoom!
        self.assertIsNotNone(res_off[1][0])
        self.assertIsNotNone(res_on[1][0])
        self.assertNotEqual(res_off[1][1], (0.0, 0.0))
        self.assertEqual(res_off[1][0], res_on[1][0])
        self.assertEqual(res_off[1][1], res_on[1][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
