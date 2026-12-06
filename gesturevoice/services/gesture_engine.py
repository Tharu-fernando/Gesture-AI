"""Real-time Hand Gesture Recognition Engine.

Supports two backends seamlessly:
1. Primary: MediaPipe Tasks HandLandmarker (21-point neural hand tracking) when
   `gesturevoice/assets/hand_landmarker.task` is present (or loaded via Settings).
2. Built-in Zero-Download Fallback: OpenCV Skin-Contour + Convexity-Defect Hand
   Tracker so live webcam gesture control works immediately even offline.

Small-Hand Boost: MediaPipe's palm detector sees a downscaled copy of the whole frame,
so small or far-away hands can fall below its size limit. When the normal full-frame
pass finds nothing, the engine re-runs detection on a zoomed crop (around the last
known hand, or alternating left/right halves while searching) and maps the landmarks
back to full-frame coordinates.

Draw Mode (MS Paint): pinch-and-hold presses the pen, the pointer follows the index
knuckle (stable while pinching), and a three-finger hold sends Undo.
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

# Typical wrist -> middle-knuckle distance (normalized) for a hand at comfortable range
_REFERENCE_HAND_SCALE = 0.16


@dataclass
class HandTrackingResult:
    """Per-frame output from GestureEngine for both OS execution and HUD rendering."""

    engine_name: str = "OpenCV Local Tracker"
    hand_present: bool = False
    hand_count: int = 0
    # Normalized (0..1) 21-point landmarks (MediaPipe) or key points (OpenCV fallback)
    landmarks: list[tuple[float, float]] = field(default_factory=list)
    # Second hand 21-point landmarks when both hands are visible
    secondary_landmarks: list[tuple[float, float]] = field(default_factory=list)
    # Normalized contour polygon (used by OpenCV fallback overlay)
    contour_points: list[tuple[float, float]] = field(default_factory=list)
    # Normalized fingertip coordinates (used by OpenCV fallback overlay)
    fingertips: list[tuple[float, float]] = field(default_factory=list)

    # Recognized gesture state
    # g_index_move | g_pinch_click | g_double_click | g_two_fingers_up | g_two_fingers_side |
    # g_open_palm | g_both_hands_vanish | g_draw_hover | g_draw_pen | g_draw_undo | ""
    gesture_id: str = ""
    gesture_label: str = ""
    confidence: float = 0.0
    discrete_trigger: bool = False  # True on debounced rising-edge events (click, pause toggle, undo, vanish)

    # Continuous control payloads
    pointer_xy: tuple[float, float] | None = None  # Normalized (0..1, 0..1) target screen coords
    scroll_delta: int = 0                          # Positive = scroll up, Negative = scroll down
    hscroll_delta: int = 0                         # Positive = hand moved right, Negative = left
    palm_hold_progress: float = 0.0                # 0..1 visual hold ring while showing Open Palm
    both_hands_hold_progress: float = 0.0          # 0..1 visual hold ring while showing Both Hands
    hold_progress: float = 0.0                     # 0..1 hold ring for Draw Mode undo
    draw_mode: bool = False
    zoom_assisted: bool = False                    # True when found via Small-Hand Boost crop


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _map_active_zone(nx: float, ny: float, margin: float = 0.14) -> tuple[float, float]:
    """Map an inner camera box [margin..1-margin] onto full screen [0..1]."""
    span = max(0.1, 1.0 - 2.0 * margin)
    sx = min(1.0, max(0.0, (nx - margin) / span))
    sy = min(1.0, max(0.0, (ny - margin) / span))
    return sx, sy


class _OneEuroFilter:
    """One Euro filter (Casiez et al.): heavy smoothing when the hand is still (no jitter),
    light smoothing when it moves fast (no lag). Far smoother than a fixed exponential + dead-zone."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 12.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: float | None = None
        self._dx: float = 0.0
        self._t: float | None = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0
        self._t = None

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t = x, t
            return x
        dt = max(1e-3, min(0.2, t - self._t))
        self._t = t
        dx = (x - self._x) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(dt, cutoff)
        self._x = a * x + (1.0 - a) * self._x
        return self._x


class _GestureStateMachine:
    """Shared smoothing, hysteresis, hold-time, and cooldown filter for gesture signals."""

    def __init__(self) -> None:
        self._smooth_x: float | None = None
        self._smooth_y: float | None = None
        self._filter_x = _OneEuroFilter()
        self._filter_y = _OneEuroFilter()

        # Pose debounce: a continuous pose (index / two fingers / none) must be seen on 2 consecutive
        # frames before it takes over, so one flickery frame doesn't stop the cursor or start a scroll.
        self._stable_pose: str = "none"
        self._pose_candidate: str = "none"
        self._pose_count: int = 0

        self._pinch_active: bool = False
        self._last_click_ts: float = 0.0
        self._cursor_lock_until: float = 0.0

        self._mid_pinch_active: bool = False
        self._last_dbl_click_ts: float = 0.0

        self._palm_hold_start: float | None = None
        self._last_palm_toggle_ts: float = 0.0

        # Two-finger scroll (axis-locked per stroke, like a laptop trackpad)
        self._last_two_finger_xy: tuple[float, float] | None = None
        self._last_scroll_ts: float = 0.0
        self._scroll_axis: Literal["v", "h"] | None = None
        self._axis_accum: list[float] = [0.0, 0.0]
        self._last_scroll_motion_ts: float = 0.0

        # Draw Mode
        self._pen_down: bool = False
        self._pen_candidate_ts: float | None = None
        self._hold_start: dict[str, float] = {}
        self._hold_last_fire: dict[str, float] = {}

    @property
    def scroll_axis(self) -> Literal["v", "h"] | None:
        return self._scroll_axis

    def reset(self) -> None:
        self._smooth_x = None
        self._smooth_y = None
        self._filter_x.reset()
        self._filter_y.reset()
        self._stable_pose = "none"
        self._pose_candidate = "none"
        self._pose_count = 0
        self._pinch_active = False
        self._mid_pinch_active = False
        self._palm_hold_start = None
        self.reset_scroll()
        self._pen_down = False
        self._pen_candidate_ts = None
        self._hold_start.clear()

    def reset_scroll(self) -> None:
        self._last_two_finger_xy = None
        self._scroll_axis = None
        self._axis_accum = [0.0, 0.0]

    def stable_pose(self, candidate: str, frames: int = 2) -> str:
        if candidate == self._stable_pose:
            self._pose_count = 0
            return self._stable_pose
        if candidate == self._pose_candidate:
            self._pose_count += 1
        else:
            self._pose_candidate = candidate
            self._pose_count = 1
        if self._pose_count >= frames:
            self._stable_pose = candidate
            self._pose_count = 0
        return self._stable_pose

    def smooth_pointer(self, nx: float, ny: float, smoothing_pct: int) -> tuple[float, float]:
        now = time.perf_counter()
        # Hold cursor steady briefly after a click so finger release doesn't drag icons or miss double-click
        if now < self._cursor_lock_until and self._smooth_x is not None and self._smooth_y is not None:
            return self._smooth_x, self._smooth_y

        sx, sy = _map_active_zone(nx, ny)
        # smoothing_pct 10 -> 2.4 Hz (snappy) ... 100 -> 0.4 Hz (very steady) resting cutoff
        min_cutoff = max(0.35, 2.6 - (smoothing_pct / 100.0) * 2.2)
        for f in (self._filter_x, self._filter_y):
            f.min_cutoff = min_cutoff
            f.beta = 14.0
        self._smooth_x = min(1.0, max(0.0, self._filter_x(sx, now)))
        self._smooth_y = min(1.0, max(0.0, self._filter_y(sy, now)))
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

    def check_hold(self, key: str, active: bool, hold_s: float = 0.4, cooldown_s: float = 1.0) -> tuple[bool, float]:
        """Generic hold-to-trigger with cooldown. Returns (fired, progress 0..1)."""
        now = time.perf_counter()
        if not active:
            self._hold_start.pop(key, None)
            return False, 0.0
        if now - self._hold_last_fire.get(key, 0.0) < cooldown_s:
            return False, 0.0
        start = self._hold_start.setdefault(key, now)
        held = now - start
        if held >= hold_s:
            self._hold_last_fire[key] = now
            self._hold_start.pop(key, None)
            return True, 1.0
        return False, max(0.05, held / hold_s)

    def update_pen(self, is_pinched: bool, is_released: bool) -> bool:
        """Pen-down hysteresis for Draw Mode: down after ~60ms of pinch, up once clearly released."""
        now = time.perf_counter()
        if self._pen_down:
            if is_released:
                self._pen_down = False
                self._pen_candidate_ts = None
        elif is_pinched:
            if self._pen_candidate_ts is None:
                self._pen_candidate_ts = now
            elif now - self._pen_candidate_ts >= 0.06:
                self._pen_down = True
        else:
            self._pen_candidate_ts = None
        return self._pen_down

    def release_pen(self) -> None:
        self._pen_down = False
        self._pen_candidate_ts = None

    def compute_two_finger_scroll(self, mid_x: float, mid_y: float, hand_scale: float) -> tuple[int, int]:
        """Return (vertical_ticks, horizontal_ticks).

        The first ~2% of movement decides the axis (up/down vs left/right) and that axis stays
        locked until the fingers rest for 0.5s, so vertical scrolling never drifts sideways.
        Motion is boosted for small / far-away hands which move fewer pixels.
        """
        now = time.perf_counter()
        if self._last_two_finger_xy is None:
            self._last_two_finger_xy = (mid_x, mid_y)
            self._scroll_axis = None
            self._axis_accum = [0.0, 0.0]
            self._last_scroll_motion_ts = now
            return 0, 0

        if (now - self._last_scroll_ts) < 0.06:
            return 0, 0  # keep the old anchor so motion accumulates across throttled frames

        lx, ly = self._last_two_finger_xy
        boost = max(1.0, min(2.5, _REFERENCE_HAND_SCALE / max(0.02, hand_scale)))
        dx = (mid_x - lx) * boost
        dy = (ly - mid_y) * boost  # positive when moving upward
        self._last_two_finger_xy = (mid_x, mid_y)

        if abs(dx) < 0.004 and abs(dy) < 0.004:
            if self._scroll_axis is not None and now - self._last_scroll_motion_ts > 0.5:
                self._scroll_axis = None
                self._axis_accum = [0.0, 0.0]
            return 0, 0
        self._last_scroll_motion_ts = now

        if self._scroll_axis is None:
            self._axis_accum[0] += abs(dx)
            self._axis_accum[1] += abs(dy)
            ax, ay = self._axis_accum
            if max(ax, ay) < 0.02:
                return 0, 0
            self._scroll_axis = "h" if ax > ay * 1.25 else "v"

        d = dy if self._scroll_axis == "v" else dx
        if abs(d) < 0.007:
            return 0, 0
        self._last_scroll_ts = now
        ticks = int(max(-10, min(10, round(d * 145))))
        return (ticks, 0) if self._scroll_axis == "v" else (0, ticks)


class GestureEngine:
    """Real-time hand tracker that uses MediaPipe HandLandmarker when available, else OpenCV."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self._model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._detector = None
        self._image_detector = None  # IMAGE-mode detector for zoomed small-hand crops
        self._mode: Literal["mediapipe", "opencv"] = "opencv"
        self._state = _GestureStateMachine()
        self._sensitivity: int = 75
        self._smoothing: int = 60
        self._last_ts_ms: int = 0

        self._small_hand_boost: bool = True
        self._draw_mode: bool = False
        self._needs_reinit: bool = False
        self._built_sensitivity: int = -1

        # Last known hand location for zoomed re-detection: (cx, cy normalized, extent px)
        self._last_hand_box: tuple[float, float, float] | None = None
        self._last_hand_ts: float = 0.0
        self._search_flip: int = 0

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

    @property
    def draw_mode(self) -> bool:
        return self._draw_mode

    def update_tuning(self, sensitivity: int, smoothing: int) -> None:
        self._sensitivity = max(10, min(100, int(sensitivity)))
        self._smoothing = max(10, min(100, int(smoothing)))
        if self._mode == "mediapipe" and abs(self._sensitivity - self._built_sensitivity) >= 5:
            self._needs_reinit = True  # rebuilt on the camera thread before the next frame

    def set_small_hand_boost(self, enabled: bool) -> None:
        if enabled != self._small_hand_boost:
            self._small_hand_boost = enabled
            if self._mode == "mediapipe":
                self._needs_reinit = True

    def set_draw_mode(self, enabled: bool) -> None:
        if enabled != self._draw_mode:
            self._draw_mode = enabled
            self._state.release_pen()

    def load_model(self, model_path: Path | str) -> bool:
        self.close()
        self._model_path = Path(model_path)
        self._init_backend()
        return self._mode == "mediapipe"

    def _detection_confidence(self) -> float:
        # Lower thresholds let the palm detector accept small / distant hands.
        base = 0.85 - (self._sensitivity / 100.0) * 0.5  # sensitivity 75 -> 0.475
        if self._small_hand_boost:
            base -= 0.07
        return max(0.25, min(0.8, base))

    def _init_backend(self) -> None:
        self._needs_reinit = False
        if not self._model_path.exists():
            self._mode = "opencv"
            self._detector = None
            return
        try:
            from mediapipe.tasks.python import BaseOptions, vision

            min_conf = self._detection_confidence()

            def _make(mode, hands: int = 2):
                return vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(self._model_path)),
                        num_hands=hands,
                        min_hand_detection_confidence=min_conf,
                        min_hand_presence_confidence=min_conf,
                        min_tracking_confidence=0.4 if self._small_hand_boost else 0.45,
                        running_mode=mode,
                    )
                )

            self._detector = _make(vision.RunningMode.VIDEO, hands=2)
            self._image_detector = _make(vision.RunningMode.IMAGE, hands=1) if self._small_hand_boost else None
            self._built_sensitivity = self._sensitivity
            self._mode = "mediapipe"
        except Exception:
            self.close()
            self._mode = "opencv"

    def close(self) -> None:
        for attr in ("_detector", "_image_detector"):
            det = getattr(self, attr)
            if det is not None:
                try:
                    det.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def process_frame(self, rgb_frame: np.ndarray) -> HandTrackingResult:
        """Analyze an RGB video frame and return landmarks + recognized gesture."""
        if self._needs_reinit:
            self.close()
            self._init_backend()
        if self._mode == "mediapipe" and self._detector is not None:
            return self._process_mediapipe(rgb_frame)
        return self._process_opencv(rgb_frame)

    # ------------------------------------------------------------------
    # Engine 1: MediaPipe Tasks HandLandmarker (21-point neural model)
    # ------------------------------------------------------------------

    def _detect_zoomed(self, rgb_frame: np.ndarray):
        """Re-run detection on a zoomed crop so small / far hands become big enough to detect."""
        import mediapipe as mp

        if self._image_detector is None:
            return None, None
        h, w = rgb_frame.shape[:2]
        short = min(h, w)
        now = time.perf_counter()

        if self._last_hand_box is not None and now - self._last_hand_ts < 1.2:
            # Track: square crop ~3x the hand size around where it was last seen
            cx, cy, ext = self._last_hand_box
            side = int(max(short * 0.32, min(short, ext * 3.2)))
            x0 = int(min(max(0, cx * w - side / 2), w - side))
            y0 = int(min(max(0, cy * h - side / 2), h - side))
            crop = (x0, y0, side, side)
        else:
            # Search: alternate overlapping left / right 60% strips (~1.7x zoom on 16:9 webcams)
            self._search_flip ^= 1
            cw = int(w * 0.6)
            crop = (0 if self._search_flip else w - cw, 0, cw, h)

        x0, y0, cw, ch = crop
        sub = np.ascontiguousarray(rgb_frame[y0:y0 + ch, x0:x0 + cw])
        det = self._image_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub))
        if not det.hand_landmarks:
            return None, None
        pts = [((x0 + float(lm.x) * cw) / w, (y0 + float(lm.y) * ch) / h) for lm in det.hand_landmarks[0]]
        return pts, det.handedness

    def _remember_hand(self, pts: list[tuple[float, float]], w: int, h: int) -> None:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ext = max((max(xs) - min(xs)) * w, (max(ys) - min(ys)) * h)
        self._last_hand_box = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, ext)
        self._last_hand_ts = time.perf_counter()

    def _process_mediapipe(self, rgb_frame: np.ndarray) -> HandTrackingResult:
        import mediapipe as mp

        res = HandTrackingResult(engine_name=self.engine_name, draw_mode=self._draw_mode)
        ts_ms = int(time.perf_counter() * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        h, w = rgb_frame.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection = self._detector.detect_for_video(mp_image, ts_ms)

        pts: list[tuple[float, float]] | None = None
        handedness = None
        if detection.hand_landmarks:
            # Check for BOTH HANDS raised simultaneously -> toggle Invisibility Cloak!
            if len(detection.hand_landmarks) >= 2:
                pts0 = [(float(lm.x), float(lm.y)) for lm in detection.hand_landmarks[0]]
                pts1 = [(float(lm.x), float(lm.y)) for lm in detection.hand_landmarks[1]]
                # Ensure the two detections are genuinely two distinct hands (wrists separated)
                if _dist(pts0[0], pts1[0]) > 0.08:
                    res.hand_present = True
                    res.hand_count = 2
                    res.landmarks = pts0
                    res.secondary_landmarks = pts1
                    conf = 0.96
                    if detection.handedness and detection.handedness[0]:
                        conf = float(detection.handedness[0][0].score)
                    fired, hold_prog = self._state.check_hold("both_hands_vanish", True, hold_s=0.45, cooldown_s=1.8)
                    res.gesture_id = "g_both_hands_vanish"
                    res.gesture_label = "Both Hands • Vanish"
                    res.confidence = conf
                    res.discrete_trigger = fired
                    res.both_hands_hold_progress = hold_prog
                    self._state.reset_scroll()
                    self._state.check_open_palm_toggle(False)
                    self._state.release_pen()
                    return res

            self._state.check_hold("both_hands_vanish", False)
            pts = [(float(lm.x), float(lm.y)) for lm in detection.hand_landmarks[0]]
            handedness = detection.handedness
        elif self._small_hand_boost:
            self._state.check_hold("both_hands_vanish", False)
            pts, handedness = self._detect_zoomed(rgb_frame)
            res.zoom_assisted = pts is not None
        else:
            self._state.check_hold("both_hands_vanish", False)

        if not pts:
            self._state.reset()
            return res

        self._remember_hand(pts, w, h)
        res.hand_present = True
        res.hand_count = 1
        res.landmarks = pts

        conf = 0.95
        if handedness and handedness[0]:
            conf = float(handedness[0][0].score)

        wrist = pts[0]
        middle_mcp = pts[9]
        # Small floor only guards against division by zero; a larger floor made small hands look pinched
        hand_scale = max(0.012, _dist(wrist, middle_mcp))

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
        is_three_fingers = (not is_pinched) and index_up and middle_up and ring_up and not pinky_up
        is_index_only = (not is_pinched) and (not is_mid_pinched) and index_up and not middle_up and not ring_up and not pinky_up

        if self._draw_mode:
            return self._classify_draw(
                res, pts, conf, hand_scale, is_pinched, is_released,
                is_open_palm, is_two_fingers, is_three_fingers,
            )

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
            self._state.reset_scroll()
            self._state.check_open_palm_toggle(False)
            return res

        # Priority 1b: Thumb + Middle Finger Pinch -> instant 1-motion Double-Click for desktop folders
        mid_dbl = self._state.check_middle_pinch(is_mid_pinched, is_mid_released)
        if mid_dbl or is_mid_pinched:
            res.gesture_id = "g_double_click"
            res.gesture_label = "Thumb + Middle Double-Click"
            res.confidence = conf
            res.discrete_trigger = mid_dbl
            self._state.reset_scroll()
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
            self._state.reset_scroll()
            return res
        self._state.check_open_palm_toggle(False)

        # Debounce continuous poses so a single noisy frame doesn't interrupt cursor / scroll
        candidate = "two" if is_two_fingers else ("index" if is_index_only else "none")
        pose = self._state.stable_pose(candidate)
        is_two_fingers = pose == "two" and index_up
        is_index_only = pose == "index" and index_up

        # Priority 3: Two Fingers — up/down scroll or sideways (left/right) scroll
        if is_two_fingers:
            mid_x = (pts[8][0] + pts[12][0]) * 0.5
            mid_y = (pts[8][1] + pts[12][1]) * 0.5
            self._fill_two_finger_scroll(res, mid_x, mid_y, hand_scale, conf)
            return res
        self._state.reset_scroll()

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

    def _fill_two_finger_scroll(
        self, res: HandTrackingResult, mid_x: float, mid_y: float, hand_scale: float, conf: float
    ) -> None:
        v_ticks, h_ticks = self._state.compute_two_finger_scroll(mid_x, mid_y, hand_scale)
        res.confidence = conf
        if self._state.scroll_axis == "h":
            res.gesture_id = "g_two_fingers_side"
            res.gesture_label = "Two Fingers Swipe ←→"
            res.hscroll_delta = h_ticks
            res.discrete_trigger = h_ticks != 0
        else:
            res.gesture_id = "g_two_fingers_up"
            res.gesture_label = "Two Fingers Scroll"
            res.scroll_delta = v_ticks
            res.discrete_trigger = v_ticks != 0

    def _classify_draw(
        self,
        res: HandTrackingResult,
        pts: list[tuple[float, float]],
        conf: float,
        hand_scale: float,
        is_pinched: bool,
        is_released: bool,
        is_open_palm: bool,
        is_two_fingers: bool,
        is_three_fingers: bool,
    ) -> HandTrackingResult:
        """Draw Mode gestures: hover, pinch-and-hold to draw, three-finger hold to undo."""
        res.confidence = conf
        pen = self._state.update_pen(is_pinched, is_released)

        if not pen:
            # Open Palm keeps working as the safety pause
            if is_open_palm:
                toggled, hold_prog = self._state.check_open_palm_toggle(True)
                res.gesture_id = "g_open_palm"
                res.gesture_label = "Open Palm"
                res.discrete_trigger = toggled
                res.palm_hold_progress = hold_prog
                self._state.reset_scroll()
                self._state.check_hold("undo", False)
                return res
            self._state.check_open_palm_toggle(False)

            # Three fingers held ~0.4s -> Undo last stroke
            fired, prog = self._state.check_hold("undo", is_three_fingers, hold_s=0.4, cooldown_s=0.9)
            if is_three_fingers:
                res.gesture_id = "g_draw_undo"
                res.gesture_label = "Three Fingers → Undo"
                res.discrete_trigger = fired
                res.hold_progress = prog
                self._state.reset_scroll()
                return res

            # Two fingers still scroll / pan the canvas
            if is_two_fingers:
                mid_x = (pts[8][0] + pts[12][0]) * 0.5
                mid_y = (pts[8][1] + pts[12][1]) * 0.5
                self._fill_two_finger_scroll(res, mid_x, mid_y, hand_scale, conf)
                return res
        self._state.reset_scroll()
        self._state.check_hold("undo", False)

        # Pointer follows the index knuckle: it barely moves while fingertips pinch together,
        # so pen-down / pen-up never leaves a hook at the start or end of a stroke.
        anchor = ((pts[5][0] * 2 + pts[8][0]) / 3, (pts[5][1] * 2 + pts[8][1]) / 3)
        res.pointer_xy = self._state.smooth_pointer(anchor[0], anchor[1], self._smoothing)
        if pen:
            res.gesture_id = "g_draw_pen"
            res.gesture_label = "Pinch → Drawing"
        else:
            res.gesture_id = "g_draw_hover"
            res.gesture_label = "Pen Up (Hover)"
        return res

    # ------------------------------------------------------------------
    # Engine 2: Built-In OpenCV Local Hand Contour & Fingertip Tracker
    # ------------------------------------------------------------------

    def _process_opencv(self, rgb_frame: np.ndarray) -> HandTrackingResult:
        res = HandTrackingResult(engine_name=self.engine_name, draw_mode=self._draw_mode)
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
        # Fewer opening passes when boosting so thin small-hand fingers are not eroded away
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1 if self._small_hand_boost else 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._state.reset()
            return res

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if self._small_hand_boost:
            min_frac = max(0.005, 0.02 - (self._sensitivity / 100.0) * 0.012)
        else:
            min_frac = max(0.015, 0.045 - (self._sensitivity / 100.0) * 0.025)
        min_area = (proc_w * proc_h) * min_frac
        if area < min_area:
            self._state.reset()
            return res

        # Simplify contour for clean UI rendering
        eps = 0.01 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, eps, True)
        res.hand_present = True
        res.contour_points = [(float(pt[0][0]) / proc_w, float(pt[0][1]) / proc_h) for pt in approx]

        x, y, bw, bh = cv2.boundingRect(largest)
        min_side = 12 if self._small_hand_boost else 20
        if bw < min_side or bh < min_side:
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

        # Deduplicate nearby fingertips (closer spacing allowed for small hands)
        merge_dist = 0.035 if self._small_hand_boost else 0.055
        merged_tips: list[tuple[float, float]] = []
        for tip in fingertip_pts:
            if all(_dist(tip, existing) > merge_dist for existing in merged_tips):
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
            self._state.reset_scroll()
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
            self._state.reset_scroll()
            return res

        # Priority 3: Two Fingers (Scroll up/down or swipe left/right)
        if finger_count == 2:
            tips = merged_tips[:2]
            mid_x = sum(p[0] for p in tips) / max(1, len(tips))
            mid_y = sum(p[1] for p in tips) / max(1, len(tips))
            hand_scale = max(0.02, (bh / proc_h) * 0.45)
            self._fill_two_finger_scroll(res, mid_x, mid_y, hand_scale, 0.86)
            return res
        self._state.reset_scroll()

        # Priority 4: Index Finger (Move Mouse Cursor)
        if finger_count == 1:
            sx, sy = self._state.smooth_pointer(top_norm[0], top_norm[1], self._smoothing)
            res.gesture_id = "g_index_move"
            res.gesture_label = "Index Finger"
            res.confidence = 0.87
            res.pointer_xy = (sx, sy)
            return res

        return res
