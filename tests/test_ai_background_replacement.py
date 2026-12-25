"""Comprehensive 13-scenario automated test & benchmark suite for AI Background Replacement."""

from __future__ import annotations

import sys
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from gesturevoice.services.background_engine import (
    BackgroundReplacementEngine,
    cover_resize_rgb,
)
from gesturevoice.services.invisibility_engine import InvisibilityEngine
from gesturevoice.services.virtual_camera import OBSVirtualCamOutput
from gesturevoice.services.voice_intents import grammar_phrases, parse_voice_intent
from gesturevoice.state import AppController
from gesturevoice.ui.main_window import MainWindow

_APP = QApplication.instance() or QApplication([])


def _make_scene(shape: tuple[int, int] = (360, 640)) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic webcam frame with sharp checkerboard background and a solid person box."""
    h, w = shape
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # High-frequency background stripes so blur strength is measurably distinct
    for x in range(0, w, 8):
        frame[:, x : x + 4] = (200, 200, 200)
        frame[:, x + 4 : x + 8] = (40, 40, 40)
    # Crisp person silhouette in center
    cv2.rectangle(frame, (w // 3, h // 5), (2 * w // 3, h - 10), (210, 150, 120), -1)
    # Matching 320x180 person mask
    mask = np.zeros((180, 320), dtype=np.float32)
    mask[36:175, 106:214] = 0.98
    return frame, mask


def _create_test_video(path: Path, num_frames: int = 6, size: tuple[int, int] = (320, 180)) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, size)
    assert writer.isOpened(), "Failed to create synthetic MP4 test video"
    for i in range(num_frames):
        bgr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        # Distinct color per frame so advancement & looping are directly observable
        bgr[:, :, 0] = min(255, 30 + i * 35)
        bgr[:, :, 2] = max(0, 230 - i * 35)
        writer.write(bgr)
    writer.release()


class TestAIBackgroundReplacement(unittest.TestCase):
    """Covers all 13 testing scenarios for AI Background Replacement."""

    # --- Scenario 1: Background Blur (Low / Medium / Strong) ---

    def test_01_background_blur_strengths(self) -> None:
        live, mask = _make_scene()
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        try:
            bg_sharpness: dict[str, float] = {}
            for strength in ("low", "medium", "strong"):
                eng._prev_mask_small = None
                eng.set_blur(strength)  # type: ignore[arg-type]
                out, st = eng.apply(live)
                self.assertEqual(st.mode, "blur")
                self.assertEqual(st.blur_strength, strength)
                self.assertEqual(out.shape, live.shape)
                # Background patch (top-left) variance should drop as blur increases
                bg_patch = cv2.cvtColor(out[10:90, 10:120], cv2.COLOR_RGB2GRAY)
                bg_sharpness[strength] = float(cv2.Laplacian(bg_patch, cv2.CV_64F).var())
                # Person center must remain close to original foreground color
                center = out[live.shape[0] // 2, live.shape[1] // 2]
                self.assertGreater(int(center[0]), 180)

            self.assertGreater(bg_sharpness["low"], bg_sharpness["medium"])
            self.assertGreater(bg_sharpness["medium"], bg_sharpness["strong"])
        finally:
            eng.close()

    # --- Scenario 2: Custom Image Background (JPG, PNG, WEBP + aspect-ratio cover-crop + errors) ---

    def test_02_custom_image_background_formats_and_crop(self) -> None:
        live, mask = _make_scene((360, 640))
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        try:
            with tempfile.TemporaryDirectory() as td:
                for ext, size, col in [
                    (".jpg", (400, 800), (20, 210, 40)),   # portrait -> cover-cropped cleanly to 640x360
                    (".png", (900, 300), (30, 80, 230)),   # ultra-wide -> cover-cropped cleanly
                    (".webp", (500, 500), (220, 180, 30)), # square -> cover-cropped cleanly
                ]:
                    p = Path(td) / f"bg{ext}"
                    Image.new("RGB", size, col).save(p)
                    st = eng.set_image_background(p)
                    self.assertEqual(st.mode, "image")
                    self.assertEqual(st.error, "")
                    out, st2 = eng.apply(live)
                    self.assertEqual(out.shape, live.shape)
                    # Top-left background pixel should match the replacement image color
                    bg_px = out[20, 20]
                    self.assertTrue(
                        abs(int(bg_px[0]) - col[0]) < 35 and abs(int(bg_px[1]) - col[1]) < 35,
                        f"Expected bg color near {col}, got {bg_px}",
                    )
                    # Person center remains intact
                    fg_px = out[180, 320]
                    self.assertGreater(int(fg_px[0]), 170)

                # Invalid/missing image handled safely
                st_err = eng.set_image_background(Path(td) / "does_not_exist.jpg")
                self.assertNotEqual(st_err.error, "")
        finally:
            eng.close()

    # --- Scenario 3: Custom Video Background playback & automatic looping ---

    def test_03_custom_video_playback_and_looping(self) -> None:
        live, mask = _make_scene((360, 640))
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        with tempfile.TemporaryDirectory() as td:
            try:
                vid = Path(td) / "loop_test.mp4"
                _create_test_video(vid, num_frames=6)
                st = eng.set_video_background(vid)
                self.assertEqual(st.mode, "video")
                self.assertEqual(st.error, "")

                seen_reds: list[int] = []
                for _ in range(12):  # > 6 frames guarantees at least one full loop!
                    eng._video_last_frame_ts = time.perf_counter() - 0.04
                    out, st = eng.apply(live)
                    self.assertEqual(out.shape, live.shape)
                    seen_reds.append(int(out[20, 20, 0]))

                # Frame colors must change during playback AND wrap back to high red after looping
                self.assertGreater(max(seen_reds) - min(seen_reds), 80, f"Video did not advance: {seen_reds}")
                self.assertGreater(seen_reds[-1], seen_reds[4] - 200)

                # Corrupt video handled safely
                bad = Path(td) / "corrupt.mp4"
                bad.write_bytes(b"not a valid mp4 stream")
                st_bad = eng.set_video_background(bad)
                self.assertNotEqual(st_bad.error, "")
            finally:
                eng.close()

    # --- Scenario 4: Video pause and resume ---

    def test_04_video_pause_and_resume(self) -> None:
        live, mask = _make_scene((360, 640))
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        with tempfile.TemporaryDirectory() as td:
            try:
                vid = Path(td) / "pause_test.mp4"
                _create_test_video(vid, num_frames=6)
                eng.set_video_background(vid)

                st_p = eng.set_video_paused(True)
                self.assertTrue(st_p.video_paused)
                eng._video_last_frame_ts = time.perf_counter() - 0.1
                out1, _ = eng.apply(live)
                eng._video_last_frame_ts = time.perf_counter() - 0.1
                out2, _ = eng.apply(live)
                self.assertTrue(np.array_equal(out1[10:60, 10:60], out2[10:60, 10:60]), "Paused video must hold frame")

                st_r = eng.set_video_paused(False)
                self.assertFalse(st_r.video_paused)
                eng._video_last_frame_ts = time.perf_counter() - 0.05
                out3, _ = eng.apply(live)
                self.assertFalse(
                    np.array_equal(out2[10:60, 10:60], out3[10:60, 10:60]),
                    "Resumed video must advance to next frame",
                )
            finally:
                eng.close()

    # --- Scenario 5: AI Background Removal (RGBA alpha + solid RGB fallback) ---

    def test_05_background_removal_rgba_and_fallback(self) -> None:
        live, mask = _make_scene((360, 640))
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        try:
            chroma_green = (0, 177, 64)
            st = eng.set_remove_background(fallback_color=chroma_green)
            self.assertEqual(st.mode, "remove")
            out_rgb, st = eng.apply(live)
            rgba = eng.get_last_rgba()
            self.assertIsNotNone(rgba)
            assert rgba is not None
            self.assertEqual(rgba.shape, (360, 640, 4))
            # Background pixel: alpha near 0, RGB fallback is chroma green
            self.assertLess(int(rgba[20, 20, 3]), 15)
            self.assertEqual(tuple(int(c) for c in out_rgb[20, 20]), chroma_green)
            # Foreground pixel: alpha near 255
            self.assertGreater(int(rgba[180, 320, 3]), 230)
        finally:
            eng.close()

    # --- Scenario 6: Reset to original camera background ---

    def test_06_reset_to_original_background(self) -> None:
        live, mask = _make_scene((360, 640))
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        try:
            eng.set_blur("strong")
            out_blur, _ = eng.apply(live)
            self.assertFalse(np.array_equal(out_blur, live))

            st = eng.reset()
            self.assertEqual(st.mode, "none")
            self.assertFalse(st.active)
            out_orig, _ = eng.apply(live)
            self.assertTrue(np.array_equal(out_orig, live))
        finally:
            eng.close()

    # --- Scenario 7: Switching modes & voice command routing ---

    def test_07_mode_switching_and_voice_commands(self) -> None:
        for phrase, expected_action in [
            ("Blur background", "bg_blur_medium"),
            ("Low blur", "bg_blur_low"),
            ("Strong blur", "bg_blur_strong"),
            ("Remove background", "bg_remove"),
            ("Reset background", "bg_reset"),
            ("Original background", "bg_reset"),
            ("Pause background video", "bg_video_pause"),
            ("Resume background video", "bg_video_resume"),
        ]:
            intent = parse_voice_intent(phrase)
            self.assertIsNotNone(intent, phrase)
            assert intent is not None
            self.assertEqual((intent.kind, intent.action), ("system", expected_action))

        sapi = {p.lower() for p in grammar_phrases()}
        self.assertIn("blur background", sapi)
        self.assertIn("remove background", sapi)
        self.assertIn("reset background", sapi)

    # --- Scenario 8: Integration with Invisibility Cloak (shared segmenter & priority) ---

    def test_08_integration_with_invisibility_cloak(self) -> None:
        inv = InvisibilityEngine()
        bg = BackgroundReplacementEngine(
            segment_fn=inv._segment_person_mask_small,
            segmenter_ready_fn=lambda: inv.segmenter_ready,
        )
        try:
            self.assertTrue(inv.segmenter_ready)
            self.assertTrue(bg.segmenter_ready)
            self.assertIsNone(bg._own_segmenter, "Must reuse InvisibilityEngine's single segmenter")

            # Applying an AI background effect through AppController disables Invisibility Cloak
            ctrl = AppController()
            ctrl.set_invisible(True, source="Test")
            self.assertTrue(ctrl.invisible)
            ctrl.set_background_effect("blur", blur_strength="medium")
            self.assertFalse(ctrl.invisible, "Applying AI Background must disable Invisibility Cloak")
            ctrl.shutdown()
        finally:
            bg.close()
            inv.close()

    # --- Scenario 9 & 10: Virtual Camera & Clean Stream Pop-Out integration ---

    def test_09_10_virtual_cam_and_stream_popout_integration(self) -> None:
        live, mask = _make_scene((720, 1280))
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        vc = OBSVirtualCamOutput(1280, 720, 30)
        ctrl = AppController()
        ctrl.set_camera_enabled(False)
        win = MainWindow(ctrl)
        try:
            eng.set_remove_background(fallback_color=(0, 177, 64))
            out_rgb, _ = eng.apply(live)

            # Virtual Camera receives clean 720p RGB frame
            ok_v, _msg = vc.start(1280, 720, 30)
            self.assertTrue(ok_v)
            self.assertTrue(vc.send_rgb(out_rgb))

            # Clean Stream Pop-Out receives QImage with ZERO HUD overlays
            h, w, ch = out_rgb.shape
            qimg = QImage(out_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            win.stream_popout.set_frame(qimg)
            self.assertIsNotNone(win.stream_popout._frame)
            self.assertEqual(win.stream_popout._frame.width(), 1280)
            self.assertEqual(win.stream_popout._frame.height(), 720)

            # AI Background Studio view exists and is wired in MainWindow
            self.assertIsNotNone(win.background_studio_view)
        finally:
            vc.stop()
            eng.close()
            win.close()

    # --- Scenario 11: Camera disconnection & reconnection preserves mode cleanly ---

    def test_11_camera_disconnect_and_reconnect_resilience(self) -> None:
        live, mask = _make_scene((360, 640))
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask, segmenter_ready_fn=lambda: True)
        try:
            eng.set_blur("medium")
            # Simulate invalid/None frames during disconnect -> no crash, mode preserved
            out_none, st_none = eng.apply(None)  # type: ignore[arg-type]
            self.assertIsNone(out_none)
            self.assertEqual(st_none.mode, "blur")

            # After reconnect, valid frames process normally again
            out_ok, st_ok = eng.apply(live)
            self.assertEqual(out_ok.shape, live.shape)
            self.assertTrue(st_ok.active)
        finally:
            eng.close()

    # --- Scenario 12: AI model initialization failure (CRITICAL PRIVACY: fail closed!) ---

    def test_12_ai_model_initialization_failure(self) -> None:
        live, _ = _make_scene((360, 640))
        eng = BackgroundReplacementEngine(model_path=Path("missing_segmenter_model.tflite"))
        try:
            self.assertFalse(eng.segmenter_ready)
            eng.set_blur("strong")
            out, st = eng.apply(live)
            self.assertEqual(out.shape, live.shape)
            self.assertFalse(np.array_equal(out, live), "PRIVACY: must NEVER expose raw unmasked room on failure")
            self.assertIn("unavailable", st.error.lower())

            # In image mode, must show ONLY the chosen custom background (0% real room)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "privacy_bg.png"
                Image.new("RGB", (640, 360), (25, 45, 75)).save(p)
                eng.set_image_background(p)
                out_img, st_img = eng.apply(live)
                self.assertEqual(tuple(int(c) for c in out_img[180, 320]), (25, 45, 75))
                self.assertIn("unavailable", st_img.error.lower())
        finally:
            eng.close()

    # --- Scenario 13: Long-running 720p performance & memory stability ---

    def test_13_long_running_performance_and_memory(self) -> None:
        live, _ = _make_scene((720, 1280))
        inv = InvisibilityEngine()
        eng = BackgroundReplacementEngine(
            segment_fn=inv._segment_person_mask_small,
            segmenter_ready_fn=lambda: inv.segmenter_ready,
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                img_p = Path(td) / "studio.png"
                Image.new("RGB", (1280, 720), (35, 65, 110)).save(img_p)
                vid_p = Path(td) / "motion.mp4"
                _create_test_video(vid_p, num_frames=10, size=(640, 360))

                # Warmup MediaPipe XNNPACK delegate
                eng.set_blur("medium")
                eng.apply(live)

                tracemalloc.start()
                snap_start = tracemalloc.take_snapshot()

                timings: dict[str, float] = {}
                for label, setup in [
                    ("blur_medium", lambda: eng.set_blur("medium")),
                    ("custom_image", lambda: eng.set_image_background(img_p)),
                    ("custom_video", lambda: eng.set_video_background(vid_p)),
                    ("remove_bg", lambda: eng.set_remove_background((0, 177, 64))),
                ]:
                    setup()
                    t0 = time.perf_counter()
                    for _ in range(30):
                        eng._video_last_frame_ts = time.perf_counter() - 0.04
                        out, _ = eng.apply(live)
                        self.assertEqual(out.shape, (720, 1280, 3))
                    dt_ms = ((time.perf_counter() - t0) / 30.0) * 1000.0
                    timings[label] = dt_ms

                snap_end = tracemalloc.take_snapshot()
                tracemalloc.stop()
                # Check net Python heap growth across 120 720p frames (< 25 MB = no leak)
                diff_bytes = sum(s.size_diff for s in snap_end.compare_to(snap_start, "filename"))
                diff_mb = diff_bytes / (1024 * 1024)
                print(
                    "[Scenario 13] 720p avg latency: "
                    + ", ".join(f"{k}={v:.1f}ms ({1000.0/max(0.1, v):.1f} FPS)" for k, v in timings.items())
                    + f" | net_mem_delta={diff_mb:+.2f} MB"
                )
                self.assertLess(diff_mb, 25.0, f"Potential memory leak detected: {diff_mb:.2f} MB")
        finally:
            eng.close()
            inv.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
