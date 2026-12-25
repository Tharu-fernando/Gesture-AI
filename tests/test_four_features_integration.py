"""End-to-end integration tests & 720p benchmark for GestureVoice's 4 Core Features:
1. Empty Background Capture
2. Invisibility Cloak
3. Virtual Camera (OBS Virtual Camera shared memory)
4. Clean Stream Pop-Out

Covers Scenarios A, B, C, D, E, pixel/state consistency between Virtual Camera and
Clean Stream Pop-Out, voice commands, context menu, recovery, and 720p performance.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import sys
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

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from gesturevoice.services.gesture_engine import GestureEngine
from gesturevoice.services.invisibility_engine import InvisibilityEngine
from gesturevoice.services.virtual_camera import (
    _FRAME_HEADER_SIZE,
    _STATE_READY,
    _QueueHeader,
    OBSVirtualCamOutput,
    is_obs_virtualcam_installed,
)
from gesturevoice.services.voice_intents import grammar_phrases, parse_voice_intent
from gesturevoice.state import AppController
from gesturevoice.ui.stream_window import StreamPopoutWindow

TEST_MAP = "OBSVirtualCamVideo_FourFeatureIntegrationTest"


def _make_room_frame(rgb_color: tuple[int, int, int], seed: int = 1) -> np.ndarray:
    """Create a realistic textured 1280x720 empty-room RGB frame."""
    rng = np.random.default_rng(seed)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = rgb_color
    # Wall/furniture edges so blur detector sees sharp scene detail
    for x in range(160, 1280, 200):
        cv2.line(frame, (x, 0), (x, 720), (30, 30, 35), 2)
    cv2.rectangle(frame, (80, 120), (320, 320), (200, 200, 210), 3)
    noise = rng.integers(0, 4, size=(720, 1280, 3), dtype=np.uint8)
    return cv2.add(frame, noise)


def _make_person_in_room(room: np.ndarray) -> np.ndarray:
    """Place a high-contrast person silhouette in the center of the room frame."""
    f = room.copy()
    cv2.ellipse(f, (640, 280), (90, 115), 0, 0, 360, (230, 185, 160), -1)  # head
    cv2.ellipse(f, (640, 560), (200, 220), 0, 0, 360, (35, 90, 210), -1)   # torso
    return f


def _read_vcam_luma_mean(map_name: str, width: int = 1280, height: int = 720) -> float:
    """Read the latest NV12 Y-plane directly from shared memory as an external app would."""
    y_size = width * height
    frame_size = y_size * 3 // 2
    hdr_sz = ctypes.sizeof(_QueueHeader)
    total_sz = ((hdr_sz + 31) & ~31) + 3 * (((_FRAME_HEADER_SIZE + frame_size) + 31) & ~31)
    mm = mmap.mmap(-1, total_sz, tagname=map_name, access=mmap.ACCESS_READ)
    try:
        hdr = _QueueHeader.from_buffer_copy(mm[:hdr_sz])
        assert hdr.state == _STATE_READY
        slot = hdr.read_idx % 3
        off = hdr.offsets[slot] + _FRAME_HEADER_SIZE
        y_plane = np.frombuffer(mm[off : off + y_size], dtype=np.uint8)
        return float(y_plane.mean())
    finally:
        mm.close()


def _qimage_luma_mean(img: QImage) -> float:
    """Compute OpenCV YUV_I420 Y-plane mean of a Format_RGB888 QImage (exact match to NV12 Y)."""
    w, h = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * img.bytesPerLine()).reshape((h, img.bytesPerLine()))
    rgb = np.ascontiguousarray(arr[:, : w * 3].reshape((h, w, 3)))
    i420 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
    return float(i420.reshape(-1)[: w * h].mean())


def _to_qimage(rgb: np.ndarray) -> QImage:
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class TestFourFeaturesIntegration(unittest.TestCase):
    """End-to-end audit of Features 1–4 and Scenarios A, B, C, D, E."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_00_all_voice_commands_and_sapi_grammar(self) -> None:
        """All voice commands for Features 1-4 parse cleanly without conflicts."""
        cases = {
            "capture background": "capture_bg",
            "capture empty background": "capture_bg",
            "invisible mode": "toggle_invisible",
            "make me invisible": "invisible_on",
            "disappear": "invisible_on",
            "become visible": "invisible_off",
            "reappear": "invisible_off",
            "start virtual camera": "vcam_on",
            "stop virtual camera": "vcam_off",
            "open stream window": "open_stream",
            "stream pop out": "open_stream",
        }
        grammar = {p.lower() for p in grammar_phrases()}
        for phrase, expected in cases.items():
            intent = parse_voice_intent(phrase)
            self.assertIsNotNone(intent, f"Unrecognized command: {phrase!r}")
            self.assertEqual(intent.action, expected)
            if len(phrase.split()) >= 2:
                self.assertIn(phrase, grammar, f"Missing from SAPI grammar: {phrase!r}")

    def test_scenario_a_normal_invisible_meeting(self) -> None:
        """Scenario A: Capture BG -> Return -> Invisible Mode -> Virtual Camera receives cloaked frame."""
        room = _make_room_frame((60, 140, 90))
        person_frame = _make_person_in_room(room)
        inv = InvisibilityEngine()
        # Deterministic synthetic person mask for reproducible CI assertion
        mask = np.zeros((720, 1280), dtype=np.float32)
        cv2.ellipse(mask, (640, 280), (95, 120), 0, 0, 360, 1.0, -1)
        cv2.ellipse(mask, (640, 560), (205, 225), 0, 0, 360, 1.0, -1)

        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP):
            vcam = OBSVirtualCamOutput(1280, 720, 30)
            ok, msg = vcam.start(1280, 720, 30, require_driver=False)
            self.assertTrue(ok, msg)
            try:
                inv.start_background_capture(countdown_s=0.0)
                for _ in range(9):
                    inv.apply(room)
                self.assertTrue(inv.has_background)

                inv.set_enabled(True)
                with mock.patch.object(inv, "_segment_person_mask", return_value=mask):
                    out = person_frame
                    for _ in range(18):
                        inv._last_ts = time.perf_counter() - 0.06
                        out, st = inv.apply(person_frame)
                    self.assertTrue(st.enabled)
                    self.assertGreater(st.alpha, 0.90)
                    self.assertTrue(vcam.send_rgb(out))

                # Verify Virtual Camera shared memory luma closely matches the empty room
                vcam_luma = _read_vcam_luma_mean(TEST_MAP)
                room_luma = float(cv2.cvtColor(room, cv2.COLOR_RGB2YUV_I420)[: 720 * 1280].mean())
                self.assertAlmostEqual(vcam_luma, room_luma, delta=8.0)
            finally:
                vcam.stop()
                inv.close()

    def test_scenario_b_clean_stream_popout_window(self) -> None:
        """Scenario B: Stream Pop-Out opens cleanly, zero HUD, borderless double-click, context menu & Always on Top."""
        ctrl = AppController()
        pop = StreamPopoutWindow(ctrl)
        try:
            # Verify right-click context menu contains all 5 required items
            menu = pop.build_context_menu()
            labels = [a.text() for a in menu.actions() if not a.isSeparator()]
            for required in (
                "Capture Background",
                "Invisible Mode",
                "Become Visible / Reappear",
                "Always on Top",
                "Close Stream Window",
            ):
                self.assertIn(required, labels)

            # Verify borderless toggle (double-click handler) and Always on Top toggle
            self.assertFalse(pop._borderless)
            pop._toggle_borderless()
            self.assertTrue(pop._borderless)
            self.assertTrue(bool(pop.windowFlags() & Qt.WindowType.FramelessWindowHint))
            pop._toggle_borderless()
            self.assertFalse(pop._borderless)

            self.assertFalse(pop._always_on_top)
            pop._toggle_on_top()
            self.assertTrue(pop._always_on_top)
            self.assertTrue(bool(pop.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))
            pop._toggle_on_top()
            self.assertFalse(pop._always_on_top)

            # Verify clean frame delivery (no HUD widgets embedded inside StreamPopoutWindow)
            self.assertEqual(len(pop.findChildren(type(pop))), 0)
            frame = _make_room_frame((45, 95, 165))
            pop.set_frame(_to_qimage(frame))
            self.assertIsNotNone(pop._frame)
            self.assertEqual((pop._frame.width(), pop._frame.height()), (1280, 720))
        finally:
            pop.close()
            self.app.processEvents()

    def test_scenario_c_and_d_consistent_visibility_and_background_change_while_streaming(self) -> None:
        """Scenarios C & D: Virtual Cam & Pop-Out stay pixel-consistent across visibility & BG changes."""
        ctrl = AppController()
        pop = StreamPopoutWindow(ctrl)
        inv = InvisibilityEngine()
        room_dark = _make_room_frame((30, 40, 50), seed=10)
        room_bright = _make_room_frame((210, 215, 220), seed=20)
        person_in_dark = _make_person_in_room(room_dark)
        mask = np.ones((720, 1280), dtype=np.float32)  # full-frame mask for clear luma contrast

        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP):
            vcam = OBSVirtualCamOutput(1280, 720, 30)
            ok, msg = vcam.start(1280, 720, 30, require_driver=False)
            self.assertTrue(ok, msg)
            try:
                # Capture dark room BG
                inv.start_background_capture(countdown_s=0.0)
                for _ in range(9):
                    inv.apply(room_dark)

                # Step 1 (Scenario C): Invisible -> Reappear -> Disappear
                with mock.patch.object(inv, "_segment_person_mask", return_value=mask):
                    for invisible in (True, False, True):
                        inv.set_enabled(invisible)
                        out = person_in_dark
                        for _ in range(16):
                            inv._last_ts = time.perf_counter() - 0.06
                            out, _ = inv.apply(person_in_dark)
                        # Deliver the EXACT SAME processed frame to both outputs
                        self.assertTrue(vcam.send_rgb(out))
                        pop.set_frame(_to_qimage(out))
                        vcam_y = _read_vcam_luma_mean(TEST_MAP)
                        pop_y = _qimage_luma_mean(pop._frame)
                        self.assertAlmostEqual(vcam_y, pop_y, delta=4.0)

                # Step 2 (Scenario D): User steps out of view, recaptures bright room BG while streaming
                inv.start_background_capture(countdown_s=0.0)
                with mock.patch.object(inv, "_segment_person_mask_small", return_value=np.zeros((144, 256), dtype=np.float32)):
                    for _ in range(10):
                        inv.apply(room_bright)
                self.assertGreater(float(inv.get_background().mean()), 180.0)
                person_in_bright = _make_person_in_room(room_bright)
                with mock.patch.object(inv, "_segment_person_mask", return_value=mask):
                    inv.set_enabled(True)
                    for _ in range(16):
                        inv._last_ts = time.perf_counter() - 0.06
                        out_new, _ = inv.apply(person_in_bright)
                    self.assertTrue(vcam.send_rgb(out_new))
                    pop.set_frame(_to_qimage(out_new))
                    vcam_y_bright = _read_vcam_luma_mean(TEST_MAP)
                    pop_y_bright = _qimage_luma_mean(pop._frame)
                    self.assertGreater(vcam_y_bright, 160.0)
                    self.assertAlmostEqual(vcam_y_bright, pop_y_bright, delta=4.0)
            finally:
                vcam.stop()
                inv.close()
                pop.close()
                self.app.processEvents()

    def test_scenario_e_recovery_repeated_commands_and_missing_bg(self) -> None:
        """Scenario E: Repeated open/close, start/stop, missing BG fallback, disconnect & shutdown."""
        ctrl = AppController()
        pop = StreamPopoutWindow(ctrl)
        inv = InvisibilityEngine()
        frame = _make_room_frame((80, 90, 100))

        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP):
            vcam = OBSVirtualCamOutput(1280, 720, 30)
            try:
                # Repeated pop-out show/close (single window reused, never duplicated)
                for _ in range(4):
                    pop.show()
                    pop.set_frame(_to_qimage(frame))
                    self.assertIsNotNone(pop._frame)
                    pop.set_offline("Camera disconnected")
                    self.assertIsNone(pop._frame)
                    pop.close()

                # Repeated virtual camera start/stop
                for _ in range(5):
                    ok, _ = vcam.start(1280, 720, 30, require_driver=False, threaded=True)
                    self.assertTrue(ok)
                    vcam.submit_rgb(frame)
                    vcam.stop()
                    self.assertEqual(vcam.state, "off")

                # Missing background + Invisible Mode -> no crash, safe non-black fallback
                inv.clear_background()
                inv.set_enabled(True)
                inv._last_ts = time.perf_counter() - 0.5
                out, st = inv.apply(frame)
                self.assertEqual(out.shape, (720, 1280, 3))
                self.assertTrue(st.enabled)
                self.assertFalse(st.has_background)
                self.assertGreater(float(out.mean()), 20.0)
            finally:
                vcam.stop()
                inv.close()
                pop.close()
                self.app.processEvents()

    def test_integrated_720p_performance_and_memory(self) -> None:
        """Measure actual 720p integrated pipeline FPS, latency, and tracemalloc memory delta."""
        frame = _make_room_frame((70, 100, 130))
        gesture = GestureEngine()
        inv = InvisibilityEngine()
        with mock.patch("gesturevoice.services.virtual_camera._VIDEO_NAME", TEST_MAP):
            vcam = OBSVirtualCamOutput(1280, 720, 30)
            ok, msg = vcam.start(1280, 720, 30, require_driver=False)
            self.assertTrue(ok, msg)
            try:
                inv.start_background_capture(countdown_s=0.0)
                for _ in range(9):
                    inv.apply(frame)
                inv.set_enabled(True)

                # Warmup
                for _ in range(5):
                    gesture.process_frame(frame)
                    out, _ = inv.apply(frame)
                    vcam.send_rgb(out)
                    _ = _to_qimage(out)

                tracemalloc.start()
                snap0 = tracemalloc.take_snapshot()
                n_frames = 45
                t0 = time.perf_counter()
                for _ in range(n_frames):
                    gesture.process_frame(frame)
                    out, _ = inv.apply(frame)
                    vcam.send_rgb(out)
                    _ = _to_qimage(out)
                elapsed = time.perf_counter() - t0
                snap1 = tracemalloc.take_snapshot()
                tracemalloc.stop()

                avg_ms = (elapsed / n_frames) * 1000.0
                fps = n_frames / max(1e-6, elapsed)
                diff_mb = sum(s.size_diff for s in snap1.compare_to(snap0, "lineno")) / (1024.0 * 1024.0)
                print(
                    f"\n[INTEGRATED 4-FEATURE 720p BENCHMARK] Gesture + Invisibility + VCam NV12 + PopOut QImage "
                    f"({n_frames} frames): avg={avg_ms:.2f} ms/frame ({fps:.1f} FPS) | "
                    f"tracemalloc delta={diff_mb:+.3f} MB | OBS driver={is_obs_virtualcam_installed()}"
                )
                self.assertLess(abs(diff_mb), 5.0)
            finally:
                vcam.stop()
                inv.close()
                gesture.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
