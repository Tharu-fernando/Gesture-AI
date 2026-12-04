"""Real-time Hand Gesture Recognition Engine.

Supports two backends seamlessly:
1. Primary: MediaPipe Tasks HandLandmarker (21-point neural hand tracking) when
   `gesturevoice/assets/hand_landmarker.task` is present (or loaded via Settings).
2. Built-in Zero-Download Fallback: OpenCV Skin-Contour + Convexity-Defect Hand
   Tracker so live webcam gesture control works immediately even offline.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

# Standard 21-point MediaPipe hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & Palm
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "assets" / "hand_landmarker.task"


@dataclass
class HandTrackingResult:
    """Per-frame output from GestureEngine for both OS execution and HUD rendering."""

    engine_name: str = "OpenCV Local Tracker"
    hand_present: bool = False
    # Normalized (0..1) 21-point landmarks (MediaPipe) or key points (OpenCV fallback)
    landmarks: list[tuple[float, float]] = field(default_factory=list)
    # Normalized contour polygon (used by OpenCV fallback overlay)
    contour_points: list[tuple[float, float]] = field(default_factory=list)
    # Normalized fingertip coordinates (used by OpenCV fallback overlay)
    fingertips: list[tuple[float, float]] = field(default_factory=list)

    # Recognized gesture state
    gesture_id: str = ""            # g_index_move | g_pinch_click | g_two_fingers_up | g_open_palm | ""
    gesture_label: str = ""
    confidence: float = 0.0
    discrete_trigger: bool = False  # True on debounced rising-edge events (click, pause toggle)

    # Continuous control payloads
    pointer_xy: tuple[float, float] | None = None  # Normalized (0..1, 0..1) target screen coords
    scroll_delta: int = 0                          # Positive = scroll up, Negative = scroll down
    palm_hold_progress: float = 0.0                # 0..1 visual hold ring while showing Open Palm


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _map_active_zone(nx: float, ny: float, margin: float = 0.14) -> tuple[float, float]:
    """Map an inner camera box [margin..1-margin] onto full screen [0..1]."""
    span = max(0.1, 1.0 - 2.0 * margin)
    sx = min(1.0, max(0.0, (nx - margin) / span))
    sy = min(1.0, max(0.0, (ny - margin) / span))
    return sx, sy


class _GestureStateMachine:
    """Shared smoothing, hysteresis, hold-time, and cooldown filter for gesture signals."""

    def __init__(self) -> None:
        self._smooth_x: float | None = None
        self._smooth_y: float | None = None

        self._pinch_active: bool = False
        self._last_click_ts: float = 0.0
        self._cursor_lock_until: float = 0.0

        self._mid_pinch_active: bool = False
        self._last_dbl_click_ts: float = 0.0

        self._palm_hold_start: float | None = None
        self._last_palm_toggle_ts: float = 0.0

        self._last_two_finger_y: float | None = None
        self._last_scroll_ts: float = 0.0

    def reset(self) -> None:
        self._smooth_x = None
        self._smooth_y = None
        self._pinch_active = False
        self._mid_pinch_active = False
        self._palm_hold_start = None
        self._last_two_finger_y = None

    def smooth_pointer(self, nx: float, ny: float, smoothing_pct: int) -> tuple[float, float]:
        # Hold cursor steady briefly after a click so finger release doesn't drag icons or miss double-click
        if time.perf_counter() < self._cursor_lock_until and self._smooth_x is not None and self._smooth_y is not None:
            return self._smooth_x, self._smooth_y

        sx, sy = _map_active_zone(nx, ny)
        # smoothing_pct: 10 (fast) -> alpha=0.65, 100 (very smooth) -> alpha=0.14
        alpha = max(0.12, min(0.75, 0.72 - (smoothing_pct / 100.0) * 0.56))
        if self._smooth_x is None or self._smooth_y is None:
            self._smooth_x, self._smooth_y = sx, sy
        else:
            # Tiny dead-zone to eliminate stationary tremor
            if math.hypot(sx - self._smooth_x, sy - self._smooth_y) > 0.004:
                self._smooth_x += (sx - self._smooth_x) * alpha
                self._smooth_y += (sy - self._smooth_y) * alpha
        return self._smooth_x, self._smooth_y

    def check_pinch(self, is_pinched: bool, is_released: bool) -> str:
        """Return '', 'click', or 'double_click' (when pinched twice within 0.85s)."""
        now = time.perf_counter()
        if is_pinched and not self._pinch_active and (now - self._last_click_ts) > 0.18:
            self._pinch_active = True
            self._cursor_lock_until = now + 0.32
            if (now - self._last_click_ts) <= 0.85:
                self._last_click_ts = 0.0  # reset so 3rd pinch starts a fresh cycle
                return "double_click"
            self._last_click_ts = now
            return "click"
        if is_released:
            self._pinch_active = False
        return ""

    def check_middle_pinch(self, is_pinched: bool, is_released: bool) -> bool:
        """Dedicated single-motion Thumb + Middle pinch -> instant Double-Click."""
        now = time.perf_counter()
        if is_pinched and not self._mid_pinch_active and (now - self._last_dbl_click_ts) > 0.55:
            self._mid_pinch_active = True
            self._last_dbl_click_ts = now
            self._cursor_lock_until = now + 0.35
            return True
        if is_released:
            self._mid_pinch_active = False
        return False

    def check_open_palm_toggle(self, is_open_palm: bool) -> tuple[bool, float]:
        now = time.perf_counter()
        if not is_open_palm:
            self._palm_hold_start = None
            return False, 0.0
        if (now - self._last_palm_toggle_ts) < 1.6:
            return False, 0.0
        if self._palm_hold_start is None:
            self._palm_hold_start = now
            return False, 0.05
        held = now - self._palm_hold_start
        progress = min(1.0, held / 0.45)
        if held >= 0.45:
            self._last_palm_toggle_ts = now
            self._palm_hold_start = None
            return True, 1.0
        return False, progress

    def compute_two_finger_scroll(self, mid_y: float) -> int:
        now = time.perf_counter()
        if self._last_two_finger_y is None:
            self._last_two_finger_y = mid_y
            return 0
        dy = self._last_two_finger_y - mid_y  # positive when moving upward
        self._last_two_finger_y = mid_y
        if abs(dy) < 0.007 or (now - self._last_scroll_ts) < 0.06:
            return 0
        self._last_scroll_ts = now
        ticks = int(max(-10, min(10, round(dy * 145))))
        return ticks


class GestureEngine:
    """Real-time hand tracker that uses MediaPipe HandLandmarker when available, else OpenCV."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self._model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._detector = None
        self._mode: Literal["mediapipe", "opencv"] = "opencv"
        self._state = _GestureStateMachine()
        self._sensitivity: int = 75
        self._smoothing: int = 60
        self._last_ts_ms: int = 0

        self._init_backend()

    @property
    def engine_name(self) -> str:
        return "MediaPipe 21-pt AI" if self._mode == "mediapipe" else "OpenCV Hand Tracker"

    @property
    def is_mediapipe_active(self) -> bool:
        return self._mode == "mediapipe"

    @property
    def model_path(self) -> Path:
        return self._model_path

    def update_tuning(self, sensitivity: int, smoothing: int) -> None:
        self._sensitivity = max(10, min(100, int(sensitivity)))
        self._smoothing = max(10, min(100, int(smoothing)))

    def load_model(self, model_path: Path | str) -> bool:
        self.close()
        self._model_path = Path(model_path)
        self._init_backend()
        return self._mode == "mediapipe"

    def _init_backend(self) -> None:
        if not self._model_path.exists():
            self._mode = "opencv"
            self._detector = None
            return
        try:
            from mediapipe.tasks.python import BaseOptions, vision

            min_conf = max(0.35, min(0.85, 0.95 - (self._sensitivity / 100.0) * 0.45))
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self._model_path)),
                num_hands=1,
                min_hand_detection_confidence=min_conf,
                min_hand_presence_confidence=min_conf,
                min_tracking_confidence=0.45,
                running_mode=vision.RunningMode.VIDEO,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
            self._mode = "mediapipe"
        except Exception:
            self._detector = None
            self._mode = "opencv"

    def close(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None

    def process_frame(self, rgb_frame: np.ndarray) -> HandTrackingResult:
        """Analyze an RGB video frame and return landmarks + recognized gesture."""
        if self._mode == "mediapipe" and self._detector is not None:
            return self._process_mediapipe(rgb_frame)
        return self._process_opencv(rgb_frame)

    # ------------------------------------------------------------------
    # Engine 1: MediaPipe Tasks HandLandmarker (21-point neural model)
    # ------------------------------------------------------------------

    def _process_mediapipe(self, rgb_frame: np.ndarray) -> HandTrackingResult:
        import mediapipe as mp

        res = HandTrackingResult(engine_name=self.engine_name)
        ts_ms = int(time.perf_counter() * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection = self._detector.detect_for_video(mp_image, ts_ms)
        if not detection.hand_landmarks:
            self._state.reset()
            return res

        pts = [(float(lm.x), float(lm.y)) for lm in detection.hand_landmarks[0]]
        res.hand_present = True
        res.landmarks = pts

        conf = 0.95
        if detection.handedness and detection.handedness[0]:
            conf = float(detection.handedness[0][0].score)

        wrist = pts[0]
        middle_mcp = pts[9]
        hand_scale = max(0.05, _dist(wrist, middle_mcp))

        # Check which fingers are extended (distance-from-wrist geometry works at any hand tilt)
        index_up = _dist(pts[8], wrist) > _dist(pts[6], wrist) * 1.12
        middle_up = _dist(pts[12], wrist) > _dist(pts[10], wrist) * 1.12
        ring_up = _dist(pts[16], wrist) > _dist(pts[14], wrist) * 1.10
        pinky_up = _dist(pts[20], wrist) > _dist(pts[18], wrist) * 1.10
        thumb_open = _dist(pts[4], pts[5]) > hand_scale * 0.42

        pinch_ratio = _dist(pts[4], pts[8]) / hand_scale
        mid_pinch_ratio = _dist(pts[4], pts[12]) / hand_scale
        pinch_thresh = 0.28 + (self._sensitivity / 100.0) * 0.18  # 0.30..0.46 (default ~0.415)

        is_pinched = pinch_ratio < pinch_thresh
        is_released = pinch_ratio > pinch_thresh * 1.38
        is_mid_pinched = (not is_pinched) and mid_pinch_ratio < (pinch_thresh * 0.92) and index_up
        is_mid_released = mid_pinch_ratio > pinch_thresh * 1.35

        is_open_palm = (not is_pinched) and (not is_mid_pinched) and index_up and middle_up and ring_up and pinky_up and thumb_open
        is_two_fingers = (not is_pinched) and (not is_mid_pinched) and index_up and middle_up and not ring_up and not pinky_up
        is_index_only = (not is_pinched) and (not is_mid_pinched) and index_up and not middle_up and not ring_up and not pinky_up

        # Priority 1: Thumb + Index Pinch (single click, or quick double-pinch -> double-click to open folders!)
        pinch_evt = self._state.check_pinch(is_pinched, is_released)
        if pinch_evt or is_pinched:
            if pinch_evt == "double_click":
                res.gesture_id = "g_double_click"
                res.gesture_label = "Double-Click (Open)"
                res.discrete_trigger = True
            else:
                res.gesture_id = "g_pinch_click"
                res.gesture_label = "Thumb + Index Pinch"
                res.discrete_trigger = pinch_evt == "click"
            res.confidence = conf
            self._state._last_two_finger_y = None
            self._state.check_open_palm_toggle(False)
            return res

        # Priority 1b: Thumb + Middle Finger Pinch -> instant 1-motion Double-Click for desktop folders
        mid_dbl = self._state.check_middle_pinch(is_mid_pinched, is_mid_released)
        if mid_dbl or is_mid_pinched:
            res.gesture_id = "g_double_click"
            res.gesture_label = "Thumb + Middle Double-Click"
            res.confidence = conf
            res.discrete_trigger = mid_dbl
            self._state._last_two_finger_y = None
            self._state.check_open_palm_toggle(False)
            return res

        # Priority 2: Open Palm (Hold ~0.45s to Pause / Resume safely)
        if is_open_palm:
            toggled, hold_prog = self._state.check_open_palm_toggle(True)
            res.gesture_id = "g_open_palm"
            res.gesture_label = "Open Palm"
            res.confidence = conf
            res.discrete_trigger = toggled
            res.palm_hold_progress = hold_prog
            self._state._last_two_finger_y = None
            return res
        self._state.check_open_palm_toggle(False)

        # Priority 3: Two Fingers Upward / Downward (Scroll)
        if is_two_fingers:
            mid_y = (pts[8][1] + pts[12][1]) * 0.5
            delta = self._state.compute_two_finger_scroll(mid_y)
            res.gesture_id = "g_two_fingers_up"
            res.gesture_label = "Two Fingers Scroll"
            res.confidence = conf
            res.scroll_delta = delta
            res.discrete_trigger = delta != 0
            return res
        self._state._last_two_finger_y = None

        # Priority 4: Index Finger (Move Mouse Cursor)
        if is_index_only:
            # Softly freeze pointer right before pinch contact so clicks land accurately
            if pinch_ratio > pinch_thresh * 1.25:
                sx, sy = self._state.smooth_pointer(pts[8][0], pts[8][1], self._smoothing)
                res.pointer_xy = (sx, sy)
            res.gesture_id = "g_index_move"
            res.gesture_label = "Index Finger"
            res.confidence = conf
            return res

        return res

    # ------------------------------------------------------------------
    # Engine 2: Built-In OpenCV Local Hand Contour & Fingertip Tracker
    # ------------------------------------------------------------------

    def _process_opencv(self, rgb_frame: np.ndarray) -> HandTrackingResult:
        res = HandTrackingResult(engine_name=self.engine_name)
        h, w = rgb_frame.shape[:2]
        if h < 40 or w < 40:
            return res

        # Downscale for fast real-time contour analysis (~30fps CPU-light)
        proc_w = 320
        proc_h = max(180, int(h * (proc_w / w)))
        small = cv2.resize(rgb_frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (7, 7), 0)

        # Dual YCrCb + HSV skin segmentation (handles varied indoor lighting well)
        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_RGB2YCrCb)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)

        mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8))
        mask_hsv = cv2.inRange(hsv, np.array([0, 28, 55], dtype=np.uint8), np.array([25, 210, 255], dtype=np.uint8))
        mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._state.reset()
            return res

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        min_area = (proc_w * proc_h) * max(0.015, 0.045 - (self._sensitivity / 100.0) * 0.025)
        if area < min_area:
            self._state.reset()
            return res

        # Simplify contour for clean UI rendering
        eps = 0.01 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, eps, True)
        res.hand_present = True
        res.contour_points = [(float(pt[0][0]) / proc_w, float(pt[0][1]) / proc_h) for pt in approx]

        x, y, bw, bh = cv2.boundingRect(largest)
        if bw < 20 or bh < 20:
            return res

        # Center of mass
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return res
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        # Convexity defects -> count open finger valleys (guard against self-intersecting hulls)
        fingertip_pts: list[tuple[float, float]] = []
        defect_count = 0

        try:
            hull_idx = cv2.convexHull(largest, returnPoints=False)
            if hull_idx is not None and len(hull_idx) > 3:
                # Ensure hull indices are strictly monotonic before convexityDefects
                hull_idx = np.sort(hull_idx, axis=0)
                defects = cv2.convexityDefects(largest, hull_idx)
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start = tuple(largest[s][0])
                        end = tuple(largest[e][0])
                        far = tuple(largest[f][0])

                        a = math.hypot(end[0] - start[0], end[1] - start[1])
                        b = math.hypot(far[0] - start[0], far[1] - start[1])
                        c = math.hypot(end[0] - far[0], end[1] - far[1])
                        if b * c == 0:
                            continue
                        cos_val = max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))
                        angle = math.degrees(math.acos(cos_val))
                        depth = d / 256.0

                        # Genuine valley between extended fingers
                        if angle < 86.0 and depth > bh * 0.16 and far[1] < cy + bh * 0.25:
                            defect_count += 1
                            fingertip_pts.append((start[0] / proc_w, start[1] / proc_h))
                            fingertip_pts.append((end[0] / proc_w, end[1] / proc_h))
        except cv2.error:
            pass

        # Deduplicate nearby fingertips
        merged_tips: list[tuple[float, float]] = []
        for tip in fingertip_pts:
            if all(_dist(tip, existing) > 0.055 for existing in merged_tips):
                merged_tips.append(tip)

        # Highest contour point (primary index fingertip)
        top_pt = tuple(largest[largest[:, :, 1].argmin()][0])
        top_norm = (top_pt[0] / proc_w, top_pt[1] / proc_h)
        if not merged_tips:
            merged_tips = [top_norm]
        res.fingertips = merged_tips

        hull_pts = cv2.convexHull(largest)
        hull_area = max(1.0, cv2.contourArea(hull_pts))
        solidity = area / hull_area
        finger_count = defect_count + 1 if defect_count > 0 else (1 if bh / max(1, bw) > 1.18 else 0)

        # Priority 1: Open Palm (4-5 extended fingers)
        is_open_palm = finger_count >= 4
        if is_open_palm:
            toggled, hold_prog = self._state.check_open_palm_toggle(True)
            res.gesture_id = "g_open_palm"
            res.gesture_label = "Open Palm"
            res.confidence = 0.88
            res.discrete_trigger = toggled
            res.palm_hold_progress = hold_prog
            self._state._last_two_finger_y = None
            return res
        self._state.check_open_palm_toggle(False)

        # Priority 2: Compact Pinch (closed/pinched hand with high solidity & compact ratio)
        is_pinched = finger_count == 0 and solidity > 0.86 and (0.72 < (bh / max(1, bw)) < 1.25)
        is_released = finger_count >= 1 or solidity < 0.78
        pinch_evt = self._state.check_pinch(is_pinched, is_released)
        if pinch_evt or is_pinched:
            res.gesture_id = "g_double_click" if pinch_evt == "double_click" else "g_pinch_click"
            res.gesture_label = "Double-Click (Open)" if pinch_evt == "double_click" else "Thumb + Index Pinch"
            res.confidence = 0.84
            res.discrete_trigger = bool(pinch_evt)
            self._state._last_two_finger_y = None
            return res

        # Priority 3: Two Fingers Upward (Scroll)
        if finger_count == 2:
            mid_y = sum(p[1] for p in merged_tips[:2]) / max(1, len(merged_tips[:2]))
            delta = self._state.compute_two_finger_scroll(mid_y)
            res.gesture_id = "g_two_fingers_up"
            res.gesture_label = "Two Fingers Scroll"
            res.confidence = 0.86
            res.scroll_delta = delta
            res.discrete_trigger = delta != 0
            return res
        self._state._last_two_finger_y = None

        # Priority 4: Index Finger (Move Mouse Cursor)
        if finger_count == 1:
            sx, sy = self._state.smooth_pointer(top_norm[0], top_norm[1], self._smoothing)
            res.gesture_id = "g_index_move"
            res.gesture_label = "Index Finger"
            res.confidence = 0.87
            res.pointer_xy = (sx, sy)
            return res

        return res
