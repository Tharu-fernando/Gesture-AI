"""Comprehensive automated verification tests for Stages 1-5 AI Background Upgrade.

Covers:
- Background pixel-for-pixel stillness while person moves (Natural Match ON)
- Auto Framing ON/OFF with Image BG (stationary BG) and Blur (moves together)
- Switching backgrounds clears old lighting state immediately
- Critical Privacy: fail-closed on missing model, runtime segmenter crash, strict wrapper
- Zero fast-movement ghost trail & zero real-room leak
- Lost person (user leaves frame) & two people in frame
- Skin colour protection across Light, Medium, and Dark skin tones
- Light-direction mismatch tips & poor image quality warnings
- Persisted settings restored across app and camera restarts
- Automatic slow-PC quality stepping & Stage 5 Easy Controls UI
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication

from gesturevoice.models import AppSettings
from gesturevoice.services.auto_framing_engine import AutoFramingEngine
from gesturevoice.services.background_engine import (
    BackgroundReplacementEngine,
    inspect_image_quality,
)
from gesturevoice.services.invisibility_engine import InvisibilityEngine
from gesturevoice.services.settings_store import load_settings, save_settings
from gesturevoice.state import AppController
from gesturevoice.ui.views.background_studio_view import BackgroundStudioView

_APP = QApplication.instance() or QApplication([])


def _make_person_frame(
    shape: tuple[int, int] = (360, 640),
    cx_frac: float = 0.5,
    skin_rgb: tuple[int, int, int] = (185, 135, 102),
    room_rgb: tuple[int, int, int] = (45, 175, 195),
    light_side: str = "neutral",
) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    frame = np.full((h, w, 3), room_rgb, dtype=np.uint8)
    cx = int(w * cx_frac)
    cv2.ellipse(frame, (cx, int(h * 0.78)), (int(w * 0.18), int(h * 0.28)), 0, 0, 360, (58, 68, 90), -1)
    if light_side == "left":
        cv2.ellipse(frame, (cx - int(w * 0.07), int(h * 0.78)), (int(w * 0.08), int(h * 0.22)), 0, 0, 360, (145, 155, 170), -1)
    elif light_side == "right":
        cv2.ellipse(frame, (cx + int(w * 0.07), int(h * 0.78)), (int(w * 0.08), int(h * 0.22)), 0, 0, 360, (145, 155, 170), -1)
    cv2.ellipse(frame, (cx, int(h * 0.40)), (int(w * 0.08), int(h * 0.18)), 0, 0, 360, skin_rgb, -1)
    cv2.ellipse(frame, (cx, int(h * 0.27)), (int(w * 0.085), int(h * 0.09)), 0, 180, 360, (36, 28, 22), -1)

    mh, mw = 180, 320
    mcx = int(mw * cx_frac)
    mask = np.zeros((mh, mw), dtype=np.float32)
    cv2.ellipse(mask, (mcx, int(mh * 0.78)), (int(mw * 0.18), int(mh * 0.28)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(mask, (mcx, int(mh * 0.40)), (int(mw * 0.08), int(mh * 0.18)), 0, 0, 360, 1.0, -1)
    return frame, mask


class TestBackgroundQualityUpgrade(unittest.TestCase):
    """Verifies Stages 1-5 quality, privacy, stability, colour/light, speed, and persistence."""

    def test_01_fail_closed_privacy_on_model_and_runtime_failure(self) -> None:
        live, _ = _make_person_frame(room_rgb=(20, 220, 240))
        with tempfile.TemporaryDirectory() as td:
            bg_p = Path(td) / "office.png"
            Image.new("RGB", (640, 360), (42, 54, 78)).save(bg_p)

            # A. Runtime exception in segment_fn -> MUST show ONLY chosen image BG (0% real room)
            def crashing_seg(_s):
                raise RuntimeError("Simulated TFLite crash")

            eng = BackgroundReplacementEngine(segment_fn=crashing_seg, segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                out, st = eng.apply(live)
                self.assertEqual(tuple(int(c) for c in out[180, 320]), (42, 54, 78))
                self.assertEqual(tuple(int(c) for c in out[20, 20]), (42, 54, 78))
                self.assertIn("unavailable", st.error.lower())
            finally:
                eng.close()

            # B. InvisibilityEngine strict wrapper returns None on failure (never np.ones!)
            inv = InvisibilityEngine(model_path=Path("nonexistent_seg.tflite"))
            try:
                self.assertIsNone(inv.segment_person_mask_strict(live[:180, :320]))
            finally:
                inv.close()

    def test_02_zero_ghost_trail_and_zero_real_room_leak_on_fast_motion(self) -> None:
        f_left, m_left = _make_person_frame(cx_frac=0.38, room_rgb=(15, 220, 230))
        f_right, m_right = _make_person_frame(cx_frac=0.65, room_rgb=(15, 220, 230))
        cur_m = [m_left]

        with tempfile.TemporaryDirectory() as td:
            bg_p = Path(td) / "dark_bg.png"
            Image.new("RGB", (640, 360), (40, 35, 30)).save(bg_p)

            eng = BackgroundReplacementEngine(segment_fn=lambda _s: cur_m[0].copy(), segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                eng.set_relight(enabled=False)
                for _ in range(5):
                    eng.apply(f_left)

                # Instant fast move to the right
                cur_m[0] = m_right
                out_moved, _ = eng.apply(f_right)

                # Vacated region on the left must be 100% background, 0% cyan real room!
                vacated = tuple(int(c) for c in out_moved[144, int(640 * 0.38)])
                self.assertEqual(vacated, (40, 35, 30), f"Real-room ghost leaked on fast move: {vacated}")
            finally:
                eng.close()

    def test_03_background_pixel_stillness_with_natural_match_on(self) -> None:
        f_left, m_left = _make_person_frame(cx_frac=0.38)
        f_right, m_right = _make_person_frame(cx_frac=0.62)
        cur_m = [m_left]

        with tempfile.TemporaryDirectory() as td:
            bg_arr = np.zeros((360, 640, 3), dtype=np.uint8)
            for x in range(640):
                bg_arr[:, x] = (50 + x // 8, 60 + x // 10, 80 + x // 12)
            bg_p = Path(td) / "grad.png"
            Image.fromarray(bg_arr).save(bg_p)

            eng = BackgroundReplacementEngine(segment_fn=lambda _s: cur_m[0].copy(), segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                eng.set_relight(enabled=True, strength=0.65)
                out0, _ = eng.apply(f_left)

                # Move person back and forth across 25 frames (crossing calibration intervals)
                for i in range(25):
                    if i % 2 == 0:
                        cur_m[0] = m_right
                        out_i, _ = eng.apply(f_right)
                    else:
                        cur_m[0] = m_left
                        out_i, _ = eng.apply(f_left)
                    diff = int(np.max(np.abs(out0[10:90, 500:630].astype(np.int16) - out_i[10:90, 500:630].astype(np.int16))))
                    self.assertEqual(diff, 0, f"Background pixel shifted by {diff} on frame {i} while only person moved")
            finally:
                eng.close()

    def test_04_auto_framing_before_custom_bg_and_together_in_blur(self) -> None:
        f1, m1 = _make_person_frame(cx_frac=0.45)
        f2, m2 = _make_person_frame(cx_frac=0.58)
        cur_m = [m1]

        with tempfile.TemporaryDirectory() as td:
            bg_arr = np.zeros((360, 640, 3), dtype=np.uint8)
            bg_arr[:, :] = (40, 55, 75)
            cv2.rectangle(bg_arr, (20, 20), (140, 90), (210, 170, 90), -1)
            bg_p = Path(td) / "stationary.png"
            Image.fromarray(bg_arr).save(bg_p)

            af = AutoFramingEngine()
            af.set_enabled(True)
            bg = BackgroundReplacementEngine(segment_fn=lambda _s: cur_m[0].copy(), segmenter_ready_fn=lambda: True)
            try:
                bg.set_image_background(bg_p)
                bg.set_relight(enabled=False)

                framed1, _ = af.apply(f1, detect_rgb=f1)
                out1, _ = bg.apply(framed1)
                cur_m[0] = m2
                framed2, _ = af.apply(f2, detect_rgb=f2)
                out2, _ = bg.apply(framed2)
                # Custom image logo box at top-left stays pixel-identical
                self.assertTrue(np.array_equal(out1[20:90, 20:140], out2[20:90, 20:140]))

                # Blur mode runs on already-framed image (moves person + room together)
                bg.set_blur("medium")
                out_blur, st_blur = bg.apply(framed2)
                self.assertEqual(st_blur.mode, "blur")
                self.assertEqual(out_blur.shape, f2.shape)
            finally:
                bg.close()
                af.close()

    def test_05_skin_protection_across_light_medium_and_dark_skin_and_direction_tip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Warm right-lit background
            bg_arr = np.zeros((360, 640, 3), dtype=np.uint8)
            for x in range(640):
                t = x / 640.0
                bg_arr[:, x] = (int(90 + 150 * t), int(70 + 110 * t), int(40 + 55 * t))
            bg_p = Path(td) / "warm_right.png"
            Image.fromarray(bg_arr).save(bg_p)

            bg2_p = Path(td) / "cool.png"
            Image.new("RGB", (640, 360), (45, 75, 130)).save(bg2_p)

            for skin_name, skin_rgb in [
                ("light", (235, 198, 175)),
                ("medium", (185, 135, 102)),
                ("dark", (92, 58, 42)),
            ]:
                f, m = _make_person_frame(skin_rgb=skin_rgb, light_side="left")
                eng = BackgroundReplacementEngine(segment_fn=lambda _s, mm=m: mm.copy(), segmenter_ready_fn=lambda: True)
                try:
                    eng.set_image_background(bg_p)
                    eng.set_relight(enabled=True, strength=0.80)
                    out, st = eng.apply(f)
                    face_after = tuple(int(c) for c in out[int(360 * 0.40), 320])
                    delta = max(abs(skin_rgb[i] - face_after[i]) for i in range(3))
                    self.assertEqual(delta, 0, f"{skin_name} skin shifted from {skin_rgb} to {face_after}")
                    self.assertIn("right", st.lighting_tip.lower())

                    # Switching background clears lighting state immediately
                    self.assertIsNotNone(eng._relight_ema)
                    eng.set_image_background(bg2_p)
                    self.assertIsNone(eng._relight_ema)
                    self.assertEqual(eng._lighting_tip, "")
                finally:
                    eng.close()

    def test_06_lost_person_and_two_people_in_frame(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bg_p = Path(td) / "room.png"
            Image.new("RGB", (640, 360), (50, 62, 82)).save(bg_p)

            # Lost person (empty mask -> 100% custom background, 0% real room)
            live, _ = _make_person_frame(room_rgb=(20, 210, 220))
            empty_mask = np.zeros((180, 320), dtype=np.float32)
            eng = BackgroundReplacementEngine(segment_fn=lambda _s: empty_mask, segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                eng.set_relight(enabled=False)
                out_empty, _ = eng.apply(live)
                self.assertEqual(tuple(int(c) for c in out_empty[180, 320]), (50, 62, 82))
            finally:
                eng.close()

            # Two people in frame -> both faces visible, background between them untouched
            f_two = np.full((360, 640, 3), (20, 210, 220), dtype=np.uint8)
            cv2.ellipse(f_two, (180, 150), (45, 60), 0, 0, 360, (220, 175, 145), -1)
            cv2.ellipse(f_two, (460, 150), (45, 60), 0, 0, 360, (115, 76, 56), -1)
            m_two = np.zeros((180, 320), dtype=np.float32)
            cv2.ellipse(m_two, (90, 75), (22, 30), 0, 0, 360, 1.0, -1)
            cv2.ellipse(m_two, (230, 75), (22, 30), 0, 0, 360, 1.0, -1)

            eng2 = BackgroundReplacementEngine(segment_fn=lambda _s: m_two, segmenter_ready_fn=lambda: True)
            try:
                eng2.set_image_background(bg_p)
                eng2.set_relight(enabled=True, strength=0.65)
                out_two, _ = eng2.apply(f_two)
                # Both persons keep exact skin tones
                self.assertEqual(tuple(int(c) for c in out_two[150, 180]), (220, 175, 145))
                self.assertEqual(tuple(int(c) for c in out_two[150, 460]), (115, 76, 56))
                # Gap between them is background, not cyan real room
                gap = out_two[150, 320]
                self.assertLess(int(gap[2]), 140)
            finally:
                eng2.close()

    def test_07_poor_image_warnings_and_auto_slow_pc_scaling(self) -> None:
        # Too small
        small = np.full((240, 320, 3), 120, dtype=np.uint8)
        self.assertIn("low resolution", inspect_image_quality(small).lower())

        # Wrong shape (portrait)
        tall = np.full((1400, 600, 3), 120, dtype=np.uint8)
        self.assertIn("portrait", inspect_image_quality(tall).lower())

        # Blurry photo (smooth blurred edges)
        blurry = np.zeros((720, 1280, 3), dtype=np.uint8)
        blurry[:, :640] = 60
        blurry[:, 640:] = 200
        blurry = cv2.GaussianBlur(blurry, (51, 51), 18)
        self.assertIn("blurry", inspect_image_quality(blurry).lower())

        # Good sharp 720p landscape image -> no warning
        sharp = np.zeros((720, 1280, 3), dtype=np.uint8)
        for x in range(0, 1280, 16):
            sharp[:, x : x + 8] = 180
            sharp[:, x + 8 : x + 16] = 60
        self.assertEqual(inspect_image_quality(sharp), "")

        # Auto quality scaling steps down gracefully on sustained slow frames
        eng = BackgroundReplacementEngine(segment_fn=lambda _s: np.zeros((180, 320), np.float32), segmenter_ready_fn=lambda: True)
        try:
            self.assertEqual(eng.status().quality_tier, "high")
            for _ in range(30):
                eng._update_auto_quality(48.0)
            self.assertEqual(eng.status().quality_tier, "balanced")
            self.assertNotEqual(eng.status().performance_notice, "")
            for _ in range(30):
                eng._update_auto_quality(48.0)
            self.assertEqual(eng.status().quality_tier, "fast")
        finally:
            eng.close()

    def test_08_settings_persistence_and_stage5_easy_controls_ui(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "settings.json"
            s = AppSettings(
                bg_mode="blur",
                bg_blur_strength="strong",
                bg_natural_match=True,
                bg_natural_match_strength=78,
                bg_match_soften=False,
                bg_match_noise=False,
                bg_edge_refine=True,
                bg_decontaminate=True,
                bg_auto_quality=True,
            )
            self.assertTrue(save_settings(s, cfg_path))
            reloaded = load_settings(cfg_path)
            self.assertEqual(reloaded.bg_mode, "blur")
            self.assertEqual(reloaded.bg_blur_strength, "strong")
            self.assertTrue(reloaded.bg_natural_match)
            self.assertEqual(reloaded.bg_natural_match_strength, 78)
            self.assertFalse(reloaded.bg_match_soften)
            self.assertFalse(reloaded.bg_match_noise)

        # Verify Stage 5 Easy Controls UI defaults & Before/After non-destructive toggle
        ctrl = AppController()
        try:
            ctrl.settings.bg_natural_match = True
            ctrl.settings.bg_natural_match_strength = 65
            view = BackgroundStudioView(ctrl)
            view.resize(1120, 680)
            view.show()
            _APP.processEvents()
            self.assertEqual(view.relight_chk.text(), "Natural Match")
            self.assertTrue(view.relight_chk.isChecked())
            self.assertEqual(view.relight_slider.value(), 65)
            self.assertFalse(view.advanced_box.isVisible())

            # Toggle Before/After -> must NOT overwrite persisted bg_natural_match!
            view.before_after_btn.setChecked(True)
            self.assertTrue(ctrl.settings.bg_natural_match)
            view.before_after_btn.setChecked(False)
            self.assertTrue(ctrl.settings.bg_natural_match)

            # Expand Advanced drawer
            view.advanced_toggle_btn.setChecked(True)
            _APP.processEvents()
            self.assertTrue(view.advanced_box.isVisible())

            # Save a clean screenshot of the Stage 5 Easy Controls UI for user inspection
            ui_out = ROOT / "docs" / "background_stages" / "stage5_controls_ui.png"
            ui_out.parent.mkdir(parents=True, exist_ok=True)
            view.grab().save(str(ui_out))
            view.close()
        finally:
            ctrl.shutdown()

    def test_09_zero_bg_shift_under_ae_awb_drift_and_quality_tier_change(self) -> None:
        """Background pixels stay 100% static even under webcam AE/AWB swings, movement & quality-tier shifts."""
        with tempfile.TemporaryDirectory() as td:
            bg_arr = np.zeros((360, 640, 3), dtype=np.uint8)
            for x in range(640):
                bg_arr[:, x] = (55 + x // 7, 70 + x // 9, 95 + x // 10)
            bg_p = Path(td) / "sunset.png"
            Image.fromarray(bg_arr).save(bg_p)

            f0, m0 = _make_person_frame(cx_frac=0.50, room_rgb=(120, 122, 128))
            cur_m = [m0]
            eng = BackgroundReplacementEngine(segment_fn=lambda _s: cur_m[0].copy(), segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                eng.set_relight(enabled=True, strength=0.75)
                out0, _ = eng.apply(f0)

                # Simulate aggressive webcam Auto-Exposure / Auto-White-Balance swings, movement,
                # AND quality_tier transitions (high -> balanced -> fast) across 35 frames
                swings = [
                    (48, 52, 65),
                    (225, 195, 160),
                    (170, 210, 235),
                    (70, 65, 60),
                    (240, 235, 225),
                ]
                for i in range(35):
                    if i == 10:
                        eng._quality_tier = "balanced"
                    elif i == 20:
                        eng._quality_tier = "fast"
                    cx = 0.36 if (i % 2 == 0) else 0.64
                    fi, mi = _make_person_frame(cx_frac=cx, room_rgb=swings[i % len(swings)])
                    cur_m[0] = mi
                    outi, _ = eng.apply(fi)
                    diff = int(np.max(np.abs(out0[10:90, 10:140].astype(np.int16) - outi[10:90, 10:140].astype(np.int16))))
                    self.assertEqual(diff, 0, f"Image BG shifted by {diff} on frame {i} under AE/AWB drift & tier change")
            finally:
                eng.close()

            # Custom Video (paused frame) must ALSO stay pixel-identical under webcam AE/AWB swings!
            vid_p = Path(td) / "loop.avi"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (640, 360))
            for _ in range(8):
                vw.write(cv2.cvtColor(bg_arr, cv2.COLOR_RGB2BGR))
            vw.release()

            eng_v = BackgroundReplacementEngine(segment_fn=lambda _s: cur_m[0].copy(), segmenter_ready_fn=lambda: True)
            try:
                eng_v.set_video_background(vid_p)
                eng_v.set_video_paused(True)
                eng_v.set_relight(enabled=True, strength=0.75)
                cur_m[0] = m0
                vout0, _ = eng_v.apply(f0)
                for i in range(25):
                    fi, mi = _make_person_frame(cx_frac=0.38 if i % 2 else 0.62, room_rgb=(235, 185, 140) if i % 2 else (45, 60, 85))
                    cur_m[0] = mi
                    vouti, _ = eng_v.apply(fi)
                    diff_v = int(np.max(np.abs(vout0[10:90, 10:140].astype(np.int16) - vouti[10:90, 10:140].astype(np.int16))))
                    self.assertEqual(diff_v, 0, f"Video BG shifted by {diff_v} on frame {i} under webcam AE/AWB swing")
            finally:
                eng_v.close()

    def test_10_raised_arms_and_chair_noise_never_reveal_real_room(self) -> None:
        """Low-confidence armpit/chair patches (0.15-0.28) behind raised arms reveal 0% real room."""
        live, base_mask = _make_person_frame(cx_frac=0.50, room_rgb=(245, 245, 245))
        # Simulate MediaPipe assigning 0.18-0.27 confidence to bright white wall under raised arms & chair back
        noisy_mask = base_mask.copy()
        noisy_mask[60:115, 70:115] = 0.24   # armpit/chair leak region on left
        noisy_mask[60:115, 205:250] = 0.26  # armpit leak region on right

        with tempfile.TemporaryDirectory() as td:
            bg_p = Path(td) / "dark_studio.png"
            Image.new("RGB", (640, 360), (28, 36, 54)).save(bg_p)

            eng = BackgroundReplacementEngine(segment_fn=lambda _s: noisy_mask.copy(), segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                eng.set_relight(enabled=False)
                out, _ = eng.apply(live)
                # Both armpit/chair leak regions must be 100% dark studio BG, 0% bright white wall!
                left_patch = out[140:210, 155:215]
                right_patch = out[140:210, 425:485]
                self.assertEqual(int(np.max(np.abs(left_patch.astype(np.int16) - np.array([28, 36, 54])))), 0)
                self.assertEqual(int(np.max(np.abs(right_patch.astype(np.int16) - np.array([28, 36, 54])))), 0)
            finally:
                eng.close()

    def test_11_invisible_mode_preserves_active_background_consistently(self) -> None:
        """Enabling Invisible Mode smoothly fades person into the EXACT SAME active background (never revealing real room)."""
        live, mask = _make_person_frame(cx_frac=0.50, room_rgb=(240, 30, 30))
        with tempfile.TemporaryDirectory() as td:
            bg_arr = np.zeros((360, 640, 3), dtype=np.uint8)
            for x in range(640):
                bg_arr[:, x] = (35 + x // 10, 60 + x // 12, 110 + x // 14)
            bg_p = Path(td) / "consistent.png"
            Image.fromarray(bg_arr).save(bg_p)

            # A. Custom Image with Natural Match ON: visible -> 50% fade -> 100% invisible -> visible
            eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask.copy(), segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                eng.set_relight(enabled=True, strength=0.70)
                out_vis, _ = eng.apply(live, invisible_alpha=0.0)
                out_mid, _ = eng.apply(live, invisible_alpha=0.5)
                out_inv, _ = eng.apply(live, invisible_alpha=1.0)
                out_back, _ = eng.apply(live, invisible_alpha=0.0)

                # Background corner stays pixel-for-pixel identical across ALL invisibility states!
                for label, frm in [("mid", out_mid), ("inv", out_inv), ("back", out_back)]:
                    bg_diff = int(np.max(np.abs(out_vis[10:90, 10:140].astype(np.int16) - frm[10:90, 10:140].astype(np.int16))))
                    self.assertEqual(bg_diff, 0, f"Background shifted by {bg_diff} during Invisible Mode ({label})")

                # At alpha=1.0, even where the person's face was (center), it equals the prepared background (0% real room!)
                assert eng._image_prepared_rgb is not None
                self.assertTrue(np.array_equal(out_inv, eng._image_prepared_rgb))
                # At alpha=0.0 again, person face is visible again
                self.assertFalse(np.array_equal(out_back, eng._image_prepared_rgb))
            finally:
                eng.close()

            # B. Remove BG mode: stays exact solid colour & alpha=0 when invisible
            eng_r = BackgroundReplacementEngine(segment_fn=lambda _s: mask.copy(), segmenter_ready_fn=lambda: True)
            try:
                eng_r.set_remove_background(fallback_color=(210, 30, 210))
                out_r_inv, _ = eng_r.apply(live, invisible_alpha=1.0)
                self.assertEqual(tuple(int(c) for c in out_r_inv[144, 320]), (210, 30, 210))
                assert eng_r._last_rgba is not None
                self.assertEqual(int(eng_r._last_rgba[:, :, 3].max()), 0)
            finally:
                eng_r.close()

            # C. InvisibilityEngine.step_alpha_only() smoothly animates 0 -> 1 -> 0
            inv = InvisibilityEngine(model_path=Path("nonexistent_seg.tflite"))
            try:
                inv.set_enabled(True)
                for _ in range(15):
                    inv._last_frame_ts -= 0.08
                    st = inv.step_alpha_only()
                self.assertGreaterEqual(st.alpha, 0.99)
                inv.set_enabled(False)
                for _ in range(15):
                    inv._last_frame_ts -= 0.08
                    st = inv.step_alpha_only()
                self.assertLessEqual(st.alpha, 0.01)
            finally:
                inv.close()

    def test_12_silhouette_edge_anti_tremble_under_noisy_mask_and_sensor_grain(self) -> None:
        """Background immediately around the body stays steady despite MediaPipe edge jitter & webcam grain."""
        base_frame, base_mask = _make_person_frame(cx_frac=0.50, room_rgb=(215, 215, 220))
        # Build a 4px boundary ring around the person silhouette where MediaPipe typically jitters
        dil = cv2.dilate(base_mask, np.ones((7, 7), np.float32), iterations=1)
        ero = cv2.erode(base_mask, np.ones((5, 5), np.float32), iterations=1)
        edge_ring = (dil - ero) > 0.5

        rng = np.random.default_rng(42)
        cur_m = [base_mask.copy()]
        with tempfile.TemporaryDirectory() as td:
            bg_p = Path(td) / "office.png"
            Image.new("RGB", (640, 360), (45, 70, 120)).save(bg_p)

            eng = BackgroundReplacementEngine(segment_fn=lambda _s: cur_m[0].copy(), segmenter_ready_fn=lambda: True)
            try:
                eng.set_image_background(bg_p)
                eng.set_relight(enabled=False)

                outs: list[np.ndarray] = []
                for i in range(12):
                    # Realistic webcam sensor grain (±4 RGB) on a still user
                    grain = rng.integers(-4, 5, size=base_frame.shape, dtype=np.int16)
                    noisy_frame = np.clip(base_frame.astype(np.int16) + grain, 0, 255).astype(np.uint8)
                    # Strong alternating MediaPipe mask jitter (±0.35) along the silhouette boundary
                    m = base_mask.copy()
                    m[edge_ring] = np.clip(m[edge_ring] + (0.35 if (i % 2 == 0) else -0.35), 0.0, 1.0)
                    cur_m[0] = m
                    out, _ = eng.apply(noisy_frame)
                    outs.append(out)

                # Measure frame-to-frame trembling specifically inside the boundary ring around the body
                ring_full = cv2.resize(edge_ring.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
                frame_deltas = [
                    float(np.mean(np.abs(outs[k][ring_full].astype(np.float32) - outs[k - 1][ring_full].astype(np.float32))))
                    for k in range(2, len(outs))
                ]
                self.assertLess(max(frame_deltas), 4.0, f"Silhouette edge trembled too much: {frame_deltas}")

                # Confirm fast real movement STILL clears immediately with ZERO ghost trail!
                f_moved, m_moved = _make_person_frame(cx_frac=0.72, room_rgb=(215, 215, 220))
                cur_m[0] = m_moved
                out_moved, _ = eng.apply(f_moved)
                vacated_px = tuple(int(c) for c in out_moved[144, 320])
                self.assertEqual(vacated_px, (45, 70, 120), f"Ghost remained after fast move: {vacated_px}")
            finally:
                eng.close()

    def test_13_blur_mode_excludes_body_from_background_halo(self) -> None:
        """Background Blur excludes the person's body so dark hair/clothes never bleed a trembling halo."""
        h, w = 360, 640
        live = np.full((h, w, 3), (225, 225, 225), dtype=np.uint8)
        cv2.rectangle(live, (240, 90), (400, 350), (15, 15, 15), -1)  # very dark body
        mask = np.zeros((180, 320), dtype=np.float32)
        cv2.rectangle(mask, (120, 45), (200, 175), 1.0, -1)

        eng = BackgroundReplacementEngine(segment_fn=lambda _s: mask.copy(), segmenter_ready_fn=lambda: True)
        try:
            eng.set_blur("strong")
            out, _ = eng.apply(live)
            # 10px outside the dark body edge: without foreground-excluded blur, dark body bleeds heavily (<165).
            # With normalized blur, the background stays clean & bright (>= 205)!
            near_edge_bg = float(np.mean(out[120:300, 218:232]))
            self.assertGreaterEqual(near_edge_bg, 205.0, f"Dark body bled halo into blurred background: {near_edge_bg:.1f}")
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
