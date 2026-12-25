"""Comprehensive automated tests & 720p benchmark for GestureVoice AI Auto Framing.

Covers all 15 required test scenarios, voice commands, AI model fallback, and
real MediaPipe BlazeFace 720p FPS + memory stability measurements.
"""

from __future__ import annotations

import os
import sys
import tempfile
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

from gesturevoice.services.auto_framing_engine import (
    DEFAULT_FACE_MODEL_PATH,
    AutoFramingEngine,
    AutoFramingStatus,
    FaceBox,
)
from gesturevoice.services.background_engine import BackgroundReplacementEngine
from gesturevoice.services.invisibility_engine import InvisibilityEngine
from gesturevoice.services.virtual_camera import OBSVirtualCamOutput
from gesturevoice.services.voice_intents import grammar_phrases, parse_voice_intent


def _make_720p_frame(seed: int = 42) -> np.ndarray:
    """Create a synthetic 1280x720 RGB frame with textured background & visual landmarks."""
    rng = np.random.default_rng(seed)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Gradient background so cropping produces visibly distinct regions
    x_grad = np.linspace(20, 220, 1280, dtype=np.uint8)[None, :]
    y_grad = np.linspace(30, 180, 720, dtype=np.uint8)[:, None]
    frame[:, :, 0] = x_grad
    frame[:, :, 1] = y_grad
    frame[:, :, 2] = 90
    # Draw distinct grid markers
    for gx in range(160, 1280, 160):
        cv2.line(frame, (gx, 0), (gx, 720), (45, 55, 75), 1)
    for gy in range(120, 720, 120):
        cv2.line(frame, (0, gy), (1280, gy), (45, 55, 75), 1)
    # Slight noise
    noise = rng.integers(0, 6, size=(720, 1280, 3), dtype=np.uint8)
    return cv2.add(frame, noise)


class _FakeClock:
    """Deterministic monotonic clock for smooth pan/zoom & hold-timeout tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _step_engine(
    eng: AutoFramingEngine,
    frame: np.ndarray,
    clock: _FakeClock,
    steps: int = 45,
    dt: float = 0.033,
) -> tuple[np.ndarray, AutoFramingStatus]:
    out = frame
    st = eng.status()
    for _ in range(steps):
        clock.advance(dt)
        out, st = eng.apply(frame)
    return out, st


class TestAutoFramingScenarios(unittest.TestCase):
    """Scenarios 1-10: Core AI Auto Framing tracking, modes, smoothing, and recovery."""

    def test_01_single_person_center(self) -> None:
        """Scenario 1: Single person sitting in the center with natural headroom."""
        clock = _FakeClock()
        face = [FaceBox(x=0.43, y=0.30, w=0.14, h=0.15)]  # cx=0.50, cy=0.375
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: face)
            eng.set_mode("single")
            frame = _make_720p_frame()
            out, st = _step_engine(eng, frame, clock, steps=60)

        self.assertEqual(out.shape, (720, 1280, 3))
        self.assertTrue(st.enabled)
        self.assertEqual(st.effective_mode, "single")
        self.assertEqual(st.face_count, 1)
        self.assertGreater(st.current_zoom, 1.35)
        self.assertLessEqual(st.current_zoom, eng.max_zoom + 0.01)
        x0, y0, cw, ch = st.crop_rect
        crop_cx = x0 + cw * 0.5
        # Face horizontally centered near 0.50
        self.assertAlmostEqual(crop_cx, 0.50, delta=0.03)
        # Natural headroom: face cy (0.375) lies slightly above vertical center of crop
        face_rel_y = (face[0].cy - y0) / ch
        self.assertGreater(face_rel_y, 0.30)
        self.assertLess(face_rel_y, 0.48)
        eng.close()

    def test_02_person_moving_left_and_right(self) -> None:
        """Scenario 2: Person moving left and right -> crop pans smoothly to follow."""
        clock = _FakeClock()
        current_faces = [FaceBox(x=0.14, y=0.32, w=0.13, h=0.15)]  # Left side (cx=0.205)
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: current_faces)
            eng.set_mode("single")
            frame = _make_720p_frame()

            # Track left
            _, st_left = _step_engine(eng, frame, clock, steps=60)
            left_x0, _, left_cw, _ = st_left.crop_rect
            left_cx = left_x0 + left_cw * 0.5

            # Move to right side (cx=0.805) and verify first step is smooth (no sudden jump)
            current_faces[:] = [FaceBox(x=0.74, y=0.32, w=0.13, h=0.15)]
            clock.advance(0.033)
            _, st_first_step = eng.apply(frame)
            first_cx = st_first_step.crop_rect[0] + st_first_step.crop_rect[2] * 0.5
            self.assertLess(abs(first_cx - left_cx), 0.12, "Pan jumped too abruptly on first frame")

            # Settle on right
            _, st_right = _step_engine(eng, frame, clock, steps=70)
            right_x0, _, right_cw, _ = st_right.crop_rect
            right_cx = right_x0 + right_cw * 0.5

        self.assertLess(left_cx, 0.40)
        self.assertGreater(right_cx, 0.60)
        self.assertGreater(right_x0, left_x0 + 0.20)
        eng.close()

    def test_03_person_moving_up_and_down(self) -> None:
        """Scenario 3: Person moving up and down -> crop adjusts vertically."""
        clock = _FakeClock()
        current_faces = [FaceBox(x=0.43, y=0.10, w=0.14, h=0.14)]  # High
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: current_faces)
            eng.set_mode("single")
            frame = _make_720p_frame()

            _, st_up = _step_engine(eng, frame, clock, steps=60)
            current_faces[:] = [FaceBox(x=0.43, y=0.62, w=0.14, h=0.14)]  # Low
            _, st_down = _step_engine(eng, frame, clock, steps=70)

        self.assertLess(st_up.crop_rect[1], st_down.crop_rect[1] - 0.15)
        eng.close()

    def test_04_person_moving_closer_and_farther(self) -> None:
        """Scenario 4: Person moving closer (zoom out) and farther (zoom in within max_zoom)."""
        clock = _FakeClock()
        current_faces = [FaceBox(x=0.35, y=0.25, w=0.26, h=0.28)]  # Very close
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: current_faces)
            eng.set_mode("single")
            eng.set_max_zoom(1.8)
            frame = _make_720p_frame()

            _, st_close = _step_engine(eng, frame, clock, steps=60)
            current_faces[:] = [FaceBox(x=0.44, y=0.34, w=0.10, h=0.12)]  # Farther away
            _, st_far = _step_engine(eng, frame, clock, steps=70)

        self.assertLess(st_close.current_zoom, 1.10)
        self.assertGreater(st_far.current_zoom, 1.55)
        self.assertLessEqual(st_far.current_zoom, 1.81)
        eng.close()

    def test_04b_off_center_normal_desk_distance_pans_and_centers_face(self) -> None:
        """Off-center speaker at normal laptop distance (h=0.27) zooms gently to pan and center instead of stalling at 1.00x."""
        clock = _FakeClock()
        # Matches real laptop webcam framing where speaker sits off to the right and low
        face = [FaceBox(x=0.56, y=0.50, w=0.20, h=0.27)]  # cx=0.66, cy=0.635
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: face)
            eng.set_mode("single")
            eng.set_max_zoom(1.6)
            frame = _make_720p_frame()
            _, st = _step_engine(eng, frame, clock, steps=65)

        self.assertGreater(st.current_zoom, 1.25, f"Stalled at 1.00x instead of centering off-center face: {st.current_zoom}")
        self.assertLessEqual(st.current_zoom, 1.61)
        x0, y0, cw, ch = st.crop_rect
        crop_cx = x0 + cw * 0.5
        self.assertGreater(crop_cx, 0.58, f"Crop failed to pan right toward off-center speaker: crop_cx={crop_cx}")
        self.assertGreater(y0, 0.10, f"Crop failed to pan down toward lower speaker: y0={y0}")
        eng.close()

    def test_05_multiple_people_entering_frame(self) -> None:
        """Scenario 5: Multiple people entering -> Smart Auto switches to Group & keeps all visible."""
        clock = _FakeClock()
        current_faces = [FaceBox(x=0.43, y=0.32, w=0.12, h=0.14)]
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: current_faces)
            eng.set_mode("smart")
            frame = _make_720p_frame()

            _, st_one = _step_engine(eng, frame, clock, steps=50)
            self.assertEqual(st_one.effective_mode, "single")

            # Two people separated horizontally enter the frame
            p1 = FaceBox(x=0.18, y=0.32, w=0.12, h=0.15)
            p2 = FaceBox(x=0.70, y=0.34, w=0.12, h=0.15)
            current_faces[:] = [p1, p2]
            _, st_group = _step_engine(eng, frame, clock, steps=70)

        self.assertEqual(st_group.effective_mode, "group")
        self.assertEqual(st_group.face_count, 2)
        self.assertLess(st_group.current_zoom, st_one.current_zoom)
        # Verify BOTH faces are fully inside the resulting crop rect
        x0, y0, cw, ch = st_group.crop_rect
        for p in (p1, p2):
            self.assertGreaterEqual(p.x, x0 - 0.01)
            self.assertLessEqual(p.x + p.w, x0 + cw + 0.01)
            self.assertGreaterEqual(p.y, y0 - 0.01)
            self.assertLessEqual(p.y + p.h, y0 + ch + 0.01)
        eng.close()

    def test_06_multiple_people_leaving_frame(self) -> None:
        """Scenario 6: Second person leaves -> Smart Auto smoothly returns to Single Person framing."""
        clock = _FakeClock()
        current_faces = [
            FaceBox(x=0.18, y=0.32, w=0.12, h=0.15),
            FaceBox(x=0.70, y=0.34, w=0.12, h=0.15),
        ]
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: current_faces)
            eng.set_mode("smart")
            frame = _make_720p_frame()

            _, st_group = _step_engine(eng, frame, clock, steps=50)
            self.assertEqual(st_group.effective_mode, "group")

            # Second person leaves; first person remains on left
            current_faces[:] = [FaceBox(x=0.22, y=0.32, w=0.12, h=0.15)]
            _, st_single = _step_engine(eng, frame, clock, steps=70)

        self.assertEqual(st_single.effective_mode, "single")
        self.assertEqual(st_single.face_count, 1)
        self.assertGreater(st_single.current_zoom, st_group.current_zoom + 0.15)
        eng.close()

    def test_07_and_08_face_disappearance_and_recovery(self) -> None:
        """Scenarios 7 & 8: Face disappears (1.5s hold, then ease to 1.0x) and recovers automatically."""
        clock = _FakeClock()
        current_faces = [FaceBox(x=0.20, y=0.30, w=0.13, h=0.14)]
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: current_faces)
            eng.set_mode("single")
            frame = _make_720p_frame()

            _, st_locked = _step_engine(eng, frame, clock, steps=60)
            locked_zoom = st_locked.current_zoom
            self.assertGreater(locked_zoom, 1.40)

            # Face disappears: for 0.8s (< 1.5s hold) framing stays steady
            current_faces[:] = []
            _, st_hold = _step_engine(eng, frame, clock, steps=24, dt=0.033)  # ~0.8s
            self.assertEqual(st_hold.face_count, 0)
            self.assertAlmostEqual(st_hold.current_zoom, locked_zoom, delta=0.05)

            # After > 1.5s hold + settling, zoom eases smoothly back to 1.0x
            _, st_reset = _step_engine(eng, frame, clock, steps=90, dt=0.033)  # +3.0s
            self.assertAlmostEqual(st_reset.current_zoom, 1.0, delta=0.03)

            # Scenario 8: Face returns on the right -> recovers tracking automatically
            current_faces[:] = [FaceBox(x=0.68, y=0.32, w=0.13, h=0.14)]
            _, st_recovered = _step_engine(eng, frame, clock, steps=70, dt=0.033)
            self.assertEqual(st_recovered.face_count, 1)
            self.assertGreater(st_recovered.current_zoom, 1.40)
            rec_cx = st_recovered.crop_rect[0] + st_recovered.crop_rect[2] * 0.5
            self.assertGreater(rec_cx, 0.58)
        eng.close()

    def test_09_switch_single_and_group_and_face_centering_toggle(self) -> None:
        """Scenario 9: Switch between Single Person & Group Mode, and toggle Face Centering."""
        clock = _FakeClock()
        faces = [
            FaceBox(x=0.18, y=0.30, w=0.14, h=0.15),
            FaceBox(x=0.68, y=0.30, w=0.11, h=0.13),
        ]
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: faces)
            frame = _make_720p_frame()

            eng.set_mode("single")
            _, st_single = _step_engine(eng, frame, clock, steps=60)
            self.assertEqual(st_single.effective_mode, "single")

            eng.set_mode("group")
            _, st_group = _step_engine(eng, frame, clock, steps=60)
            self.assertEqual(st_group.effective_mode, "group")
            self.assertLess(st_group.current_zoom, st_single.current_zoom)

            # Disable Face Centering -> crop center returns to 0.50 even with off-center face
            faces[:] = [FaceBox(x=0.15, y=0.30, w=0.12, h=0.14)]
            eng.set_mode("single")
            eng.set_face_centering(False)
            _, st_no_center = _step_engine(eng, frame, clock, steps=70)
            nc_cx = st_no_center.crop_rect[0] + st_no_center.crop_rect[2] * 0.5
            self.assertAlmostEqual(nc_cx, 0.50, delta=0.03)
        eng.close()

    def test_10_switch_auto_and_manual_mode(self) -> None:
        """Scenario 10: Switch between Auto and Manual Mode -> returns original full frame."""
        clock = _FakeClock()
        faces = [FaceBox(x=0.22, y=0.30, w=0.12, h=0.14)]
        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            eng = AutoFramingEngine(detect_fn=lambda _: faces)
            frame = _make_720p_frame()

            eng.set_mode("smart")
            _, st_auto = _step_engine(eng, frame, clock, steps=60)
            self.assertGreater(st_auto.current_zoom, 1.40)

            eng.set_mode("manual")
            out_manual, st_manual = _step_engine(eng, frame, clock, steps=70)
            self.assertEqual(st_manual.effective_mode, "manual")
            self.assertAlmostEqual(st_manual.current_zoom, 1.0, delta=0.01)
            self.assertEqual(st_manual.crop_rect, (0.0, 0.0, 1.0, 1.0))
            np.testing.assert_array_equal(out_manual, frame)
        eng.close()

    def test_model_init_failure_graceful_fallback(self) -> None:
        """Missing/invalid MediaPipe model falls back cleanly to OpenCV Haar or safe passthrough."""
        eng = AutoFramingEngine(model_path=Path("nonexistent_blazeface_model.tflite"))
        frame = _make_720p_frame()
        eng.set_mode("smart")
        out, st = eng.apply(frame)
        self.assertEqual(out.shape, (720, 1280, 3))
        self.assertIn(st.detector_name, ("OpenCV Haar Fallback", "Unavailable"))
        # Simulate complete detector unavailability -> passthrough without crash
        eng._mp_detector = None
        eng._haar_cascade = None
        out2, st2 = eng.apply(frame)
        self.assertEqual(out2.shape, (720, 1280, 3))
        self.assertTrue(bool(st2.error))
        eng.close()

    def test_voice_commands_and_sapi_grammar(self) -> None:
        """All 6 required AI Auto Framing voice commands parse cleanly & exist in SAPI grammar."""
        expected = {
            "enable auto framing": "af_enable",
            "disable auto framing": "af_disable",
            "enable face centering": "af_center_on",
            "enable group mode": "af_mode_group",
            "enable single person mode": "af_mode_single",
            "enable smart auto mode": "af_mode_smart",
        }
        grammar = {p.lower() for p in grammar_phrases()}
        for phrase, expected_action in expected.items():
            intent = parse_voice_intent(phrase)
            self.assertIsNotNone(intent, f"Failed to parse voice command: {phrase!r}")
            self.assertEqual(intent.action, expected_action)
            self.assertIn(phrase, grammar, f"Missing from SAPI grammar: {phrase!r}")

        # Verify no conflict with existing background / invisibility voice commands
        self.assertEqual(parse_voice_intent("capture background").action, "capture_bg")
        self.assertEqual(parse_voice_intent("invisible mode").action, "toggle_invisible")
        self.assertEqual(parse_voice_intent("make me invisible").action, "invisible_on")
        self.assertEqual(parse_voice_intent("reappear").action, "invisible_off")


class TestAutoFramingIntegrations(unittest.TestCase):
    """Scenarios 11-14: Integration with AI Background Replacement, Invisibility, Virtual Cam, Pop-Out."""

    def test_11_integration_with_ai_background_replacement(self) -> None:
        """Scenario 11: Auto Framing feeds cleanly into AI Background Replacement (Blur, Image, Remove)."""
        clock = _FakeClock()
        faces = [FaceBox(x=0.25, y=0.30, w=0.13, h=0.14)]
        frame = _make_720p_frame()
        bg_eng = BackgroundReplacementEngine()
        try:
            with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
                af = AutoFramingEngine(detect_fn=lambda _: faces)
                af.set_mode("single")
                framed, st = _step_engine(af, frame, clock, steps=50)
                self.assertGreater(st.current_zoom, 1.35)
                self.assertEqual(framed.shape, (720, 1280, 3))

                # Blur on framed output
                bg_eng.set_blur("medium")
                out_blur, bg_st = bg_eng.apply(framed)
                self.assertEqual(out_blur.shape, (720, 1280, 3))
                self.assertEqual(bg_st.mode, "blur")

                # Custom image on framed output
                with tempfile.TemporaryDirectory() as tmp:
                    img_path = Path(tmp) / "office.png"
                    cv2.imwrite(str(img_path), np.full((600, 800, 3), (40, 120, 200), dtype=np.uint8))
                    bg_eng.set_image_background(str(img_path))
                    out_img, bg_st2 = bg_eng.apply(framed)
                    self.assertEqual(out_img.shape, (720, 1280, 3))
                    self.assertEqual(bg_st2.mode, "image")

                # Background removal on framed output
                bg_eng.set_remove_background((0, 255, 0))
                out_rem, bg_st3 = bg_eng.apply(framed)
                self.assertEqual(out_rem.shape, (720, 1280, 3))
                self.assertEqual(bg_st3.mode, "remove")
                af.close()
        finally:
            bg_eng.close()

    def test_12_integration_with_invisibility_cloak(self) -> None:
        """Scenario 12: Invisibility Cloak (on raw frame) + Auto Framing (on cloaked output) stay aligned."""
        clock = _FakeClock()
        faces = [FaceBox(x=0.35, y=0.30, w=0.13, h=0.14)]
        raw = _make_720p_frame(seed=7)
        inv = InvisibilityEngine()
        try:
            # Capture empty background on raw uncropped frames
            inv.start_background_capture(countdown_s=0.0)
            for _ in range(10):
                inv.apply(raw)
            self.assertTrue(inv.has_background)
            inv.set_enabled(True)
            cloaked, inv_st = inv.apply(raw)
            self.assertTrue(inv_st.enabled)
            self.assertEqual(cloaked.shape, (720, 1280, 3))

            with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
                af = AutoFramingEngine(detect_fn=lambda _: faces)
                af.set_mode("single")
                out, af_st = _step_engine(af, cloaked, clock, steps=40)
                self.assertEqual(out.shape, (720, 1280, 3))
                self.assertGreater(af_st.current_zoom, 1.30)
                af.close()
        finally:
            inv.close()

    def test_13_integration_with_virtual_camera(self) -> None:
        """Scenario 13: OBS Virtual Camera receives clean 720p auto-framed RGB frames."""
        clock = _FakeClock()
        faces = [FaceBox(x=0.30, y=0.30, w=0.13, h=0.14)]
        frame = _make_720p_frame()

        with mock.patch("gesturevoice.services.auto_framing_engine.time.perf_counter", clock):
            af = AutoFramingEngine(detect_fn=lambda _: faces)
            af.set_mode("single")
            framed, _ = _step_engine(af, frame, clock, steps=40)
            af.close()

        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", "OBSVirtualCamVideo_AutoFramingTest"):
            vcam = OBSVirtualCamOutput()
            ok, msg = vcam.start(1280, 720, 30)
            try:
                self.assertTrue(ok, f"Virtual camera failed to start: {msg}")
                self.assertTrue(vcam.send_rgb(framed))
                self.assertEqual(vcam._width, 1280)
                self.assertEqual(vcam._height, 720)
            finally:
                vcam.stop()

    def test_14_integration_with_clean_stream_popout_and_ui(self) -> None:
        """Scenario 14: AutoFramingView & StreamPopoutWindow instantiate & receive clean frames."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication

        from gesturevoice.state import AppController
        from gesturevoice.ui.stream_window import StreamPopoutWindow
        from gesturevoice.ui.views.auto_framing_view import AutoFramingView

        app = QApplication.instance() or QApplication([])
        ctrl = AppController()
        view = AutoFramingView(ctrl)
        popout = StreamPopoutWindow(ctrl)

        # Verify voice dispatch through AppController updates Auto Framing config
        received_cfgs: list[dict] = []
        ctrl.auto_framing_config_requested.connect(received_cfgs.append)
        ctrl.trigger_voice_command("Enable Group Mode", 0.95)
        self.assertTrue(any(c.get("mode") == "group" and c.get("enabled") is True for c in received_cfgs))

        # Feed a clean 720p QImage to both AutoFramingView and Clean Stream Pop-Out
        frame = _make_720p_frame()
        qimg = QImage(frame.data, 1280, 720, 1280 * 3, QImage.Format.Format_RGB888).copy()
        view.on_live_frame(qimg, 30.0, "1280×720")
        popout.set_frame(qimg)
        self.assertIsNotNone(popout._frame)
        self.assertEqual(popout._frame.width(), 1280)
        self.assertEqual(popout._frame.height(), 720)

        popout.close()
        view.close()
        app.processEvents()


class TestAutoFramingPerformance(unittest.TestCase):
    """Scenario 15: Real MediaPipe BlazeFace 720p FPS & long-running memory stability."""

    def test_15_real_mediapipe_720p_fps_and_memory(self) -> None:
        """Scenario 15: Measure actual 720p FPS & tracemalloc memory delta on real BlazeFace."""
        self.assertTrue(
            DEFAULT_FACE_MODEL_PATH.is_file(),
            f"Missing BlazeFace model at {DEFAULT_FACE_MODEL_PATH}",
        )
        af = AutoFramingEngine()
        bg = BackgroundReplacementEngine()
        try:
            self.assertEqual(af.status().detector_name, "MediaPipe BlazeFace")
            af.set_mode("smart")
            frame = _make_720p_frame()

            # Warmup
            for _ in range(5):
                af.apply(frame)

            # 1) Standalone AI Auto Framing 720p benchmark (100 frames)
            tracemalloc.start()
            snap_start = tracemalloc.take_snapshot()
            t0 = time.perf_counter()
            n_frames = 100
            for _ in range(n_frames):
                out, _ = af.apply(frame)
            elapsed_af = time.perf_counter() - t0
            snap_end = tracemalloc.take_snapshot()
            tracemalloc.stop()

            af_ms = (elapsed_af / n_frames) * 1000.0
            af_fps = n_frames / max(1e-6, elapsed_af)
            diff_bytes = sum(stat.size_diff for stat in snap_end.compare_to(snap_start, "lineno"))
            diff_mb = diff_bytes / (1024.0 * 1024.0)

            # 2) Combined Pipeline: AI Auto Framing + AI Background Blur (60 frames @ 720p)
            bg.set_blur("medium")
            for _ in range(3):
                f_out, _ = af.apply(frame)
                bg.apply(f_out)

            t1 = time.perf_counter()
            n_combo = 60
            for _ in range(n_combo):
                f_out, _ = af.apply(frame)
                c_out, _ = bg.apply(f_out)
            elapsed_combo = time.perf_counter() - t1
            combo_ms = (elapsed_combo / n_combo) * 1000.0
            combo_fps = n_combo / max(1e-6, elapsed_combo)

            print(
                f"\n[720p BENCHMARK] AutoFraming (MediaPipe BlazeFace): "
                f"{af_ms:.2f} ms/frame ({af_fps:.1f} FPS) | tracemalloc delta: {diff_mb:+.3f} MB"
            )
            print(
                f"[720p BENCHMARK] Combined (AutoFraming + AI Blur):   "
                f"{combo_ms:.2f} ms/frame ({combo_fps:.1f} FPS)"
            )

            self.assertEqual(out.shape, (720, 1280, 3))
            self.assertEqual(c_out.shape, (720, 1280, 3))
            self.assertGreater(af_fps, 30.0, f"AutoFraming FPS too low: {af_fps:.1f}")
            self.assertLess(abs(diff_mb), 5.0, f"Memory leak detected: {diff_mb:+.3f} MB")
        finally:
            af.close()
            bg.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
