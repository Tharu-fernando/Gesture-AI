"""Automated QA test suite for Empty Background Capture and Invisibility Cloak (12 scenarios)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from gesturevoice.services.gesture_engine import GestureEngine, HandTrackingResult
from gesturevoice.services.invisibility_engine import InvisibilityEngine, InvisibilityStatus
from gesturevoice.services.voice_intents import grammar_phrases, parse_voice_intent
from gesturevoice.state import AppController
from gesturevoice.ui.main_window import MainWindow

_APP = QApplication.instance() or QApplication([])


def _make_room_frame(color: tuple[int, int, int] = (140, 150, 160), shape: tuple[int, int] = (360, 640)) -> np.ndarray:
    h, w = shape
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = color
    # Subtle room wall gradient + shelf rectangle so Laplacian/variance is realistic
    cv2.rectangle(frame, (40, 40), (w - 40, h - 40), (color[0] + 15, color[1] + 10, color[2] + 5), 2)
    return frame


class TestEmptyBgAndInvisibilityCloak(unittest.TestCase):
    """Covers all 12 audit scenarios for Empty Background Capture and Invisibility Cloak."""

    # --- Voice command recognition (online + offline SAPI grammar) ---

    def test_00_voice_commands_and_sapi_grammar(self) -> None:
        expected = {
            "Capture background": ("system", "capture_bg"),
            "Capture empty background": ("system", "capture_bg"),
            "Invisible mode": ("system", "toggle_invisible"),
            "Make me invisible": ("system", "invisible_on"),
            "Disappear": ("system", "invisible_on"),
            "Become visible": ("system", "invisible_off"),
            "Reappear": ("system", "invisible_off"),
        }
        for phrase, (kind, action) in expected.items():
            intent = parse_voice_intent(phrase)
            self.assertIsNotNone(intent, f"Failed to parse: {phrase}")
            assert intent is not None
            self.assertEqual((intent.kind, intent.action), (kind, action), f"Wrong intent for: {phrase}")

        sapi_grammar = {p.lower() for p in grammar_phrases()}
        for required in ("capture background", "capture empty background", "invisible mode", "make me invisible", "become visible"):
            self.assertIn(required, sapi_grammar)

    # --- Scenario 1: Capture background with a valid camera (countdown -> 8 valid frames -> BG Ready) ---

    def test_01_capture_background_valid_frames_and_invalid_rejection(self) -> None:
        inv = InvisibilityEngine()
        try:
            self.assertTrue(inv.segmenter_ready, "MediaPipe Selfie Segmenter should load from assets/selfie_segmenter.tflite")
            room = _make_room_frame((130, 145, 160))

            inv.start_background_capture(countdown_s=0.12)
            # During countdown: countdown_remaining > 0 and 0 samples captured
            out, st = inv.apply(room)
            self.assertTrue(st.capturing_bg)
            self.assertGreater(st.countdown_remaining, 0.0)
            self.assertEqual(st.valid_samples_captured, 0)
            self.assertTrue(np.array_equal(out, room))

            time.sleep(0.15)
            # Feed an invalid all-black frame -> must be rejected without crashing or counting
            black = np.zeros_like(room)
            _, st_bad = inv.apply(black)
            self.assertTrue(st_bad.capturing_bg)
            self.assertEqual(st_bad.valid_samples_captured, 0)

            # Now feed exactly 8 clean frames -> progress increments 1/8 .. 8/8 and completes on frame 8
            completed = False
            for idx in range(1, 9):
                _, st = inv.apply(room)
                if idx < 8:
                    self.assertTrue(st.capturing_bg)
                    self.assertEqual(st.valid_samples_captured, idx)
                    self.assertAlmostEqual(st.bg_capture_progress, idx / 8.0, places=3)
                else:
                    completed = st.just_captured
                    self.assertFalse(st.capturing_bg)
                    self.assertTrue(st.has_background)
            self.assertTrue(completed)
            self.assertTrue(inv.has_background)
        finally:
            inv.close()

    # --- Scenario 2: Capture background when the camera is disabled (auto-starts camera) ---

    def test_02_capture_background_when_camera_disabled(self) -> None:
        ctrl = AppController()
        ctrl.set_os_control_enabled(False)  # Also verifies PREVIEW mode does NOT block camera voice commands
        ctrl.set_camera_enabled(False)
        win = MainWindow(ctrl)
        try:
            self.assertFalse(ctrl.camera_enabled)
            self.assertIsNone(win.camera_worker)

            # Trigger via voice command "Capture background" while camera is OFF
            ctrl.trigger_voice_command("Capture background", confidence=0.96)
            self.assertTrue(ctrl.camera_enabled, "Camera should auto-start when Capture background is requested")
            self.assertIsNotNone(win.camera_worker, "CameraWorker should be created and started")
            self.assertIsNotNone(win.camera_worker._pending_bg_capture)
        finally:
            win.close()

    # --- Scenario 3: Capture background when the camera disconnects ---

    def test_03_capture_background_camera_disconnect(self) -> None:
        inv = InvisibilityEngine()
        try:
            old_bg = _make_room_frame((90, 100, 110))
            inv.set_background(old_bg)
            inv.start_background_capture(countdown_s=0.05)
            time.sleep(0.08)
            inv.apply(_make_room_frame((120, 130, 140)))  # 1 sample in progress

            # Simulate camera disconnect mid-capture
            st = inv.cancel_background_capture("Camera #0 disconnected during background capture.")
            self.assertFalse(st.capturing_bg)
            self.assertIn("disconnected", st.capture_error.lower())
            self.assertTrue(st.has_background, "Previous valid background must remain intact on abort")
            self.assertTrue(np.array_equal(inv.get_background(), old_bg))
        finally:
            inv.close()

    # --- Scenario 4: Capture background when the user remains in the camera view ---

    def test_04_capture_background_person_remains_in_view(self) -> None:
        inv = InvisibilityEngine()
        try:
            inv._capture_timeout_s = 0.20  # short timeout for fast deterministic test
            room = _make_room_frame((130, 140, 150))
            inv.start_background_capture(countdown_s=0.02)
            time.sleep(0.04)

            # Simulate MediaPipe detecting a person covering 40% of the frame continuously
            person_mask = np.zeros((180, 320), dtype=np.float32)
            person_mask[20:160, 80:240] = 0.95
            with patch.object(inv, "_segment_person_mask_small", return_value=person_mask):
                _, st1 = inv.apply(room)
                self.assertTrue(st1.capturing_bg)
                self.assertTrue(st1.person_in_view)
                self.assertEqual(st1.valid_samples_captured, 0)

                time.sleep(0.22)
                _, st_abort = inv.apply(room)
                self.assertFalse(st_abort.capturing_bg)
                self.assertIn("person", st_abort.capture_error.lower())
                self.assertFalse(inv.has_background, "Must not save a background containing the user")
        finally:
            inv.close()

    # --- Scenario 5: Activate Invisible Mode after capturing a background ---

    def test_05_activate_invisible_mode_with_background(self) -> None:
        inv = InvisibilityEngine()
        try:
            bg = _make_room_frame((60, 180, 90))   # distinct green-tinted room
            live = _make_room_frame((60, 180, 90))
            # Draw a bright magenta "person" in the center of live frame
            cv2.rectangle(live, (220, 60), (420, 320), (230, 40, 220), -1)
            live_copy = live.copy()

            inv.set_background(bg)
            inv.set_enabled(True)
            person_mask = np.zeros((180, 320), dtype=np.float32)
            person_mask[30:160, 110:210] = 0.98

            with patch.object(inv, "_segment_person_mask_small", return_value=person_mask):
                # Advance through the ~0.6s transition
                out = live
                for _ in range(15):
                    inv._last_frame_ts = time.perf_counter() - 0.06
                    out, st = inv.apply(live)

            self.assertAlmostEqual(st.alpha, 1.0, places=2)
            # Original input frame must not be mutated in place
            self.assertTrue(np.array_equal(live, live_copy))
            # Center (where magenta person stood) should now match the green room background, not magenta!
            center_rgb = out[180, 320]
            self.assertGreater(int(center_rgb[1]), int(center_rgb[0]) + 40, f"Person not replaced cleanly: {center_rgb}")
        finally:
            inv.close()

    # --- Scenario 6: Activate Invisible Mode without capturing a background (blur fallback) ---

    def test_06_invisible_mode_without_background_blur_fallback(self) -> None:
        inv = InvisibilityEngine()
        try:
            self.assertFalse(inv.has_background)
            live = _make_room_frame((120, 130, 140))
            cv2.rectangle(live, (200, 80), (440, 300), (220, 90, 70), -1)
            inv.set_enabled(True)

            out = live
            st = InvisibilityStatus()
            for _ in range(12):
                inv._last_frame_ts = time.perf_counter() - 0.06
                out, st = inv.apply(live)

            self.assertTrue(st.enabled)
            self.assertFalse(st.has_background)
            self.assertEqual(out.shape, live.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertGreater(float(out.mean()), 40.0, "Fallback output must not be black/broken")
        finally:
            inv.close()

    # --- Scenario 7: Reappear using a voice command ---

    def test_07_reappear_via_voice_command(self) -> None:
        ctrl = AppController()
        ctrl.set_os_control_enabled(False)  # verify works in PREVIEW mode too
        ctrl.trigger_voice_command("Make me invisible", confidence=0.95)
        self.assertTrue(ctrl.invisible)
        ctrl.trigger_voice_command("Reappear", confidence=0.95)
        self.assertFalse(ctrl.invisible)
        ctrl.trigger_voice_command("Disappear", confidence=0.95)
        self.assertTrue(ctrl.invisible)
        ctrl.trigger_voice_command("Become visible", confidence=0.95)
        self.assertFalse(ctrl.invisible)
        ctrl.shutdown()

    # --- Scenario 8: Reappear using both hands raised (even while gestures paused) ---

    def test_08_reappear_via_both_hands_gesture(self) -> None:
        ctrl = AppController()
        ctrl.set_invisible(True, source="Voice Command")
        ctrl.set_gesture_paused(True, source="UI")  # must STILL work while gestures paused!
        self.assertTrue(ctrl.invisible)

        res = HandTrackingResult(
            engine_name="MediaPipe 21-pt AI",
            hand_present=True,
            hand_count=2,
            gesture_id="g_both_hands_vanish",
            gesture_label="Both Hands • Vanish",
            confidence=0.96,
            discrete_trigger=True,
        )
        ctrl.handle_hand_tracking(res)
        self.assertFalse(ctrl.invisible, "Raising both hands must restore visibility even while paused")
        ctrl.shutdown()

    # --- Scenario 9: Change/re-capture background and activate Invisible Mode again ---

    def test_09_recapture_background_and_mirror_alignment(self) -> None:
        inv = InvisibilityEngine()
        try:
            bg1 = _make_room_frame((80, 90, 200))  # blue room
            bg2 = _make_room_frame((200, 160, 70))  # warm room
            cv2.rectangle(bg2, (20, 20), (140, 140), (250, 250, 250), -1)  # asymmetric marker on left

            inv.set_background(bg1)
            self.assertAlmostEqual(float(inv.get_background()[180, 320, 2]), 200.0, delta=2.0)

            # Re-capture with bg2
            inv.start_background_capture(countdown_s=0.0)
            for _ in range(8):
                inv.apply(bg2)
            self.assertTrue(inv.has_background)
            self.assertAlmostEqual(float(inv.get_background()[180, 320, 0]), 200.0, delta=3.0)

            # Flip horizontally (Mirror toggle) -> marker on left moves to right!
            inv.flip_background_horizontal()
            flipped = inv.get_background()
            self.assertGreater(float(flipped[80, 640 - 80].mean()), 220.0)
        finally:
            inv.close()

    # --- Scenario 10: Transitions (~0.6s) and repeated activation/deactivation ---

    def test_10_smooth_transition_and_repeated_toggles(self) -> None:
        inv = InvisibilityEngine()
        try:
            room = _make_room_frame((130, 140, 150))
            inv.set_background(room)
            for cycle in range(3):
                inv.set_enabled(True)
                alphas_in = []
                for _ in range(12):  # 12 * 0.05s = 0.60s
                    inv._last_frame_ts = time.perf_counter() - 0.05
                    _, st = inv.apply(room)
                    alphas_in.append(st.alpha)
                self.assertEqual(alphas_in, sorted(alphas_in), f"Fade-in must be monotonic (cycle {cycle})")
                self.assertAlmostEqual(alphas_in[-1], 1.0, places=2)

                inv.set_enabled(False)
                alphas_out = []
                for _ in range(12):  # 12 * 0.05s = 0.60s
                    inv._last_frame_ts = time.perf_counter() - 0.05
                    _, st = inv.apply(room)
                    alphas_out.append(st.alpha)
                self.assertEqual(alphas_out, sorted(alphas_out, reverse=True), f"Fade-out must be monotonic (cycle {cycle})")
                self.assertAlmostEqual(alphas_out[-1], 0.0, places=2)
        finally:
            inv.close()

    # --- Scenario 11: AI model initialization failure AND runtime inference failure ---

    def test_11_ai_model_init_and_runtime_failure_recovery(self) -> None:
        # 11a: Missing/invalid model path -> initializes cleanly with segmenter_ready=False
        inv_missing = InvisibilityEngine(model_path=Path("nonexistent_model_file.tflite"))
        try:
            self.assertFalse(inv_missing.segmenter_ready)
            room = _make_room_frame((120, 120, 120))
            inv_missing.set_background(room)
            inv_missing.set_enabled(True)
            inv_missing._last_frame_ts = time.perf_counter() - 0.08
            out, st = inv_missing.apply(room)
            self.assertEqual(out.shape, room.shape)
            self.assertFalse(st.segmenter_ready)
        finally:
            inv_missing.close()

        # 11b: Runtime error inside segment_for_video -> caught safely, falls back without crashing
        inv = InvisibilityEngine()
        try:
            room = _make_room_frame((125, 135, 145))
            inv.set_background(room)
            inv.set_enabled(True)
            with patch.object(inv._segmenter, "segment_for_video", side_effect=RuntimeError("Simulated TFLite error")):
                inv._last_frame_ts = time.perf_counter() - 0.08
                out, st = inv.apply(room)
            self.assertEqual(out.shape, room.shape)
            self.assertTrue(st.has_background)
            self.assertTrue(st.enabled)
        finally:
            inv.close()

    # --- Scenario 12: Long-running camera processing stability (120 frames, both engines) ---

    def test_12_long_running_processing_stability(self) -> None:
        ge = GestureEngine()
        inv = InvisibilityEngine()
        try:
            room = _make_room_frame((140, 145, 150), shape=(720, 1280))
            inv.set_background(room)
            inv.set_enabled(True)
            # Warmup
            ge.process_frame(room)
            inv.apply(room)

            t0 = time.perf_counter()
            for i in range(60):
                # Hand tracking always runs on RAW frame even while invisible
                hand_res = ge.process_frame(room)
                out, st = inv.apply(room)
                self.assertEqual(out.shape, room.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertIsNotNone(hand_res)
            elapsed = time.perf_counter() - t0
            avg_ms = (elapsed / 60.0) * 1000.0
            print(f"[Scenario 12] 60 frames (720p GestureEngine + InvisibilityEngine): avg={avg_ms:.1f}ms/frame")
            self.assertTrue(st.has_background)
            self.assertAlmostEqual(st.alpha, 1.0, places=2)
        finally:
            ge.close()
            inv.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
