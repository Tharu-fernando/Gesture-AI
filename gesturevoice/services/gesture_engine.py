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

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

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
    # g_index_move | g_fist_clutch | g_pinch_click | g_double_click | g_right_click | g_pinch_drag |
    # g_two_fingers_up | g_two_fingers_side | g_open_palm | g_both_hands_vanish |
    # g_draw_hover | g_draw_pen | g_draw_undo | ""
    gesture_id: str = ""
    gesture_label: str = ""
    confidence: float = 0.0
    discrete_trigger: bool = False  # True on debounced rising-edge events (click, pause toggle, undo, vanish)

    # Continuous control payloads
    pointer_xy: tuple[float, float] | None = None        # Normalized (0..1, 0..1) target (Draw Mode / HUD)
    cursor_delta_px: tuple[float, float] | None = None   # Relative touchpad pixel delta (dx_px, dy_px)
    drag_event: Literal["", "start", "move", "end"] = "" # Drag & drop lifecycle
    scroll_delta: int = 0                                # Legacy coarse ticks (positive = up, negative = down)
    scroll_wheel_units: int = 0                          # Smooth high-resolution wheel units (120 = 1 notch)
    hscroll_delta: int = 0                               # Positive = hand moved right, Negative = left
    palm_hold_progress: float = 0.0                      # 0..1 visual hold ring while showing Open Palm
    both_hands_hold_progress: float = 0.0                # 0..1 visual hold ring while showing Both Hands
    hold_progress: float = 0.0                           # 0..1 hold ring for Draw Mode undo
    draw_mode: bool = False
    zoom_assisted: bool = False                          # True when found via Small-Hand Boost crop
    frame_too_dark: bool = False                         # True when camera illumination is too low
    tracking_lost_grace: bool = False                    # True during <=200ms brief dropout grace window
    frame_ts: float = 0.0                                # Capture timestamp (perf_counter) for latency metrics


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
    """Shared smoothing, touchpad velocity acceleration, hysteresis, hold-time, and cooldown filter."""

    def __init__(self, clock_fn=None) -> None:
        self._clock = clock_fn or time.perf_counter
        self._smooth_x: float | None = None
        self._smooth_y: float | None = None
        self._filter_x = _OneEuroFilter()
        self._filter_y = _OneEuroFilter()

        # Touchpad relative cursor tracking state (scale-invariant, velocity-accelerated)
        self._tp_filter_x = _OneEuroFilter(min_cutoff=1.3, beta=18.0, d_cutoff=1.2)
        self._tp_filter_y = _OneEuroFilter(min_cutoff=1.3, beta=18.0, d_cutoff=1.2)
        self._tp_prev_xy: tuple[float, float] | None = None
        self._tp_prev_ts: float | None = None
        self._tp_reanchor_next: bool = False

        # Pose debounce: a continuous pose (index / two fingers / none) must be seen on 2 consecutive
        # frames before it takes over, so one flickery frame doesn't stop the cursor or start a scroll.
        self._stable_pose: str = "none"
        self._pose_candidate: str = "none"
        self._pose_count: int = 0

        self._pinch_active: bool = False
        self._pinch_down_ts: float = 0.0
        self._pinch_start_anchor: tuple[float, float] | None = None
        self._pinch_dragging: bool = False
        self._prev_pinch_ratio: float = 1.0
        self._last_click_ts: float = 0.0
        self._cursor_lock_until: float = 0.0
        self._pinch_cooldown_until: float = 0.0

        self._mid_pinch_active: bool = False
        self._last_right_click_ts: float = 0.0

        self._palm_hold_start: float | None = None
        self._palm_hold_anchor: tuple[float, float] | None = None
        self._palm_prev_xy: tuple[float, float] | None = None
        self._palm_prev_ts: float = 0.0
        self._palm_toggled_this_hold: bool = False
        self._last_palm_toggle_ts: float = 0.0

        # Two-finger smooth proportional scroll (axis-locked per stroke)
        self._last_two_finger_xy: tuple[float, float] | None = None
        self._last_scroll_ts: float = 0.0
        self._scroll_axis: Literal["v", "h"] | None = None
        self._axis_accum: list[float] = [0.0, 0.0]
        self._last_scroll_motion_ts: float = 0.0
        self._scroll_vel_ema: float = 0.0

        # Draw Mode
        self._pen_down: bool = False
        self._pen_candidate_ts: float | None = None
        self._hold_start: dict[str, float] = {}
        self._hold_last_fire: dict[str, float] = {}

    @property
    def scroll_axis(self) -> Literal["v", "h"] | None:
        return self._scroll_axis

    def reset_touchpad_anchor(self) -> None:
        """Clear relative touchpad origin (used on fist clutch or mode switches so resume never jumps)."""
        self._tp_prev_xy = None
        self._tp_prev_ts = None
        self._tp_filter_x.reset()
        self._tp_filter_y.reset()
        self._tp_reanchor_next = False

    def mark_brief_dropout(self) -> None:
        """Called during <=200ms tracking dropout: keep state alive, just re-anchor cleanly on return."""
        self._tp_reanchor_next = True

    @property
    def is_dragging(self) -> bool:
        return self._pinch_dragging

    def suppress_pinch_briefly(self, duration_s: float = 0.22) -> None:
        """Prevent accidental clicks right after scrolling, open palm, or fist."""
        self._pinch_cooldown_until = max(self._pinch_cooldown_until, self._clock() + duration_s)

    def force_end_drag(self) -> bool:
        """Guarantee left mouse button is released if drag is interrupted. Returns True if drag was active."""
        was_dragging = self._pinch_dragging
        self._pinch_dragging = False
        self._pinch_active = False
        self._pinch_start_anchor = None
        return was_dragging

    def reset(self) -> None:
        self._smooth_x = None
        self._smooth_y = None
        self._filter_x.reset()
        self._filter_y.reset()
        self.reset_touchpad_anchor()
        self._stable_pose = "none"
        self._pose_candidate = "none"
        self._pose_count = 0
        self._pinch_active = False
        self._pinch_dragging = False
        self._pinch_start_anchor = None
        self._mid_pinch_active = False
        self._palm_hold_start = None
        self._palm_hold_anchor = None
        self._palm_prev_xy = None
        self._palm_toggled_this_hold = False
        self.reset_scroll()
        self._pen_down = False
        self._pen_candidate_ts = None
        self._hold_start.clear()

    def compute_touchpad_delta(
        self,
        nx: float,
        ny: float,
        hand_scale: float,
        aspect: float,
        cursor_speed: int,
        cursor_precision: int,
        screen_w: int = 1920,
    ) -> tuple[float, float] | None:
        """Compute touchpad-style relative pixel delta `(dx_px, dy_px)`.

        - Scale-invariant: normalized by `hand_scale`, so near and far hands feel identical.
        - Velocity-accelerated: slow movement is pixel-accurate; quick flick crosses full screen < 0.5s.
        - Standstill stable: One-Euro + micro-velocity deadband eliminates shaking when hand is still.
        """
        now = self._clock()
        if now < self._cursor_lock_until:
            self._tp_prev_xy = (nx, ny)
            self._tp_prev_ts = now
            return (0.0, 0.0)

        # Configure One-Euro stabilization from cursor_precision (10=snappy .. 100=ultra steady)
        prec_t = max(0.0, min(1.0, (cursor_precision - 10) / 90.0))
        min_cut = 2.1 - prec_t * 1.55  # 2.1 Hz -> 0.55 Hz
        for flt in (self._tp_filter_x, self._tp_filter_y):
            flt.min_cutoff = min_cut
            flt.beta = 20.0

        if self._tp_reanchor_next or self._tp_prev_xy is None or self._tp_prev_ts is None:
            self._tp_filter_x.reset()
            self._tp_filter_y.reset()
            fx = self._tp_filter_x(nx, now)
            fy = self._tp_filter_y(ny, now)
            self._tp_prev_xy = (fx, fy)
            self._tp_prev_ts = now
            self._tp_reanchor_next = False
            return None  # Fresh anchor: zero jump!

        fx = self._tp_filter_x(nx, now)
        fy = self._tp_filter_y(ny, now)
        dt = max(1.0 / 120.0, min(0.15, now - self._tp_prev_ts))
        prev_x, prev_y = self._tp_prev_xy
        self._tp_prev_xy = (fx, fy)
        self._tp_prev_ts = now

        # Aspect-corrected displacement expressed in hand-widths (near == far!)
        eff_scale = max(0.025, hand_scale)
        dx_hw = ((fx - prev_x) * aspect) / eff_scale
        dy_hw = (fy - prev_y) / eff_scale
        dist_hw = math.hypot(dx_hw, dy_hw)
        vel_hw_s = dist_hw / dt

        # Standstill micro-jitter deadband (zero shaking when hand is still)
        deadband_hw = 0.0020 + prec_t * 0.0040   # 0.002 .. 0.006 hand-widths per frame
        deadband_vel = 0.040 + prec_t * 0.055    # 0.040 .. 0.095 hand-widths/sec
        if dist_hw < deadband_hw and vel_hw_s < deadband_vel:
            return (0.0, 0.0)

        # Touchpad velocity acceleration curve:
        #   slow movement -> precision gain; fast flick -> crosses full screen (<0.5s)
        speed_mult = 0.50 + (max(10, min(100, cursor_speed)) / 100.0) * 1.65  # 0.665 .. 2.15
        prec_gain = 1.20 - prec_t * 0.55                                       # 1.20 .. 0.65
        screen_scale = max(0.75, min(2.5, screen_w / 1920.0))

        # Smooth ramp from precision (v <= 0.65 hw/s) up to 4.5x fast-flick boost (v >= 2.8 hw/s)
        if vel_hw_s <= 0.65:
            accel = 1.0
        else:
            t_acc = min(1.0, (vel_hw_s - 0.65) / 2.15)
            accel = 1.0 + 3.6 * (t_acc ** 1.2)

        px_per_hw = 450.0 * speed_mult * prec_gain * accel * screen_scale
        return (dx_hw * px_per_hw, dy_hw * px_per_hw)

    def reset_scroll(self) -> None:
        self._last_two_finger_xy = None
        self._scroll_axis = None
        self._axis_accum = [0.0, 0.0]
        self._scroll_vel_ema = 0.0

    def stable_pose(self, candidate: str, frames: int = 2) -> str:
        if candidate == self._stable_pose:
            self._pose_count = 0
            return self._stable_pose
        # Instant entry from idle ("none" -> "index") removes 33ms startup lag;
        # keep 2-frame debounce when switching between active poses ("index" <-> "two").
        if self._stable_pose == "none" and candidate == "index":
            self._stable_pose = "index"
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

    def update_pinch_interaction(
        self,
        is_pinched: bool,
        is_released: bool,
        anchor_xy: tuple[float, float],
        hand_scale: float,
        aspect: float,
    ) -> str:
        """Unified Thumb + Index Pinch state machine:
        - Quick pinch release (< 0.26s, small move) -> 'click' (or 'double_click' if 2nd within 0.48s)
        - Pinch held >= 0.26s OR moved >= 0.20 hand-widths -> 'drag_start', then 'drag_move', then 'drag_end'
        - While pinched waiting to see click vs drag -> 'pinch_hold' (cursor locked on target!)
        """
        now = self._clock()
        if not self._pinch_active and now < self._pinch_cooldown_until:
            return ""

        if not self._pinch_active:
            if is_pinched:
                self._pinch_active = True
                self._pinch_down_ts = now
                self._pinch_start_anchor = anchor_xy
                self._pinch_dragging = False
                # Lock cursor on target while deciding quick-click vs drag so target never slips
                self._cursor_lock_until = now + 0.26
                return "pinch_hold"
            return ""

        # Currently pinched: check release first
        if is_released:
            self._pinch_active = False
            self._pinch_start_anchor = None
            if self._pinch_dragging:
                self._pinch_dragging = False
                self._cursor_lock_until = now + 0.14
                self.reset_touchpad_anchor()
                return "drag_end"
            self._cursor_lock_until = now + 0.20
            if self._last_click_ts > 0.0 and (now - self._last_click_ts) <= 0.48:
                self._last_click_ts = 0.0
                return "double_click"
            self._last_click_ts = now
            return "click"

        # Still holding pinch (including hysteresis band between pinch_enter and pinch_exit)
        if self._pinch_dragging:
            return "drag_move"

        held_s = now - self._pinch_down_ts
        sx, sy = self._pinch_start_anchor or anchor_xy
        moved_hw = math.hypot((anchor_xy[0] - sx) * aspect, anchor_xy[1] - sy) / max(0.025, hand_scale)
        if held_s >= 0.26 or moved_hw >= 0.20:
            self._pinch_dragging = True
            self._cursor_lock_until = 0.0
            self.reset_touchpad_anchor()
            return "drag_start"
        return "pinch_hold"

    def check_right_click_pinch(self, is_pinched: bool, is_released: bool) -> bool:
        """Thumb + Middle Finger pinch -> instant Right-Click (suppressed during drag / cooldown)."""
        now = self._clock()
        if not self._mid_pinch_active and now < self._pinch_cooldown_until:
            return False
        if is_pinched and not self._mid_pinch_active and (now - self._last_right_click_ts) > 0.45:
            self._mid_pinch_active = True
            self._last_right_click_ts = now
            self._cursor_lock_until = now + 0.24
            return True
        if is_released:
            self._mid_pinch_active = False
        return False

    def check_open_palm_toggle(
        self,
        is_open_palm: bool,
        palm_xy: tuple[float, float] | None = None,
        hand_scale: float = 0.16,
        aspect: float = 16.0 / 9.0,
    ) -> tuple[bool, float]:
        """Hold a steady open palm for ~0.50s to toggle Pause/Resume ONCE per hold.

        Moving or waving the hand resets the hold timer so waving never triggers pause/resume.
        """
        now = self._clock()
        if not is_open_palm:
            self._palm_hold_start = None
            self._palm_hold_anchor = None
            self._palm_prev_xy = None
            self._palm_toggled_this_hold = False
            return False, 0.0

        # Strictly once per hold: do NOT re-toggle while user keeps holding the same open palm
        if self._palm_toggled_this_hold:
            return False, 1.0

        if (now - self._last_palm_toggle_ts) < 0.70:
            return False, 0.0

        eff_scale = max(0.025, hand_scale)
        if palm_xy is not None:
            # Anti-wave instantaneous velocity check
            if self._palm_prev_xy is not None and self._palm_prev_ts > 0.0:
                dt = max(1.0 / 120.0, min(0.2, now - self._palm_prev_ts))
                step_hw = math.hypot((palm_xy[0] - self._palm_prev_xy[0]) * aspect, palm_xy[1] - self._palm_prev_xy[1]) / eff_scale
                if (step_hw / dt) > 0.65:
                    self._palm_hold_start = None
                    self._palm_hold_anchor = palm_xy
                    self._palm_prev_xy = palm_xy
                    self._palm_prev_ts = now
                    return False, 0.0
            self._palm_prev_xy = palm_xy
            self._palm_prev_ts = now

            # Anti-drift total displacement check from where the hold started
            if self._palm_hold_anchor is not None:
                drift_hw = math.hypot((palm_xy[0] - self._palm_hold_anchor[0]) * aspect, palm_xy[1] - self._palm_hold_anchor[1]) / eff_scale
                if drift_hw > 0.30:
                    self._palm_hold_start = now
                    self._palm_hold_anchor = palm_xy
                    return False, 0.05

        if self._palm_hold_start is None:
            self._palm_hold_start = now
            self._palm_hold_anchor = palm_xy
            return False, 0.05

        hold_duration = 0.50
        held = now - self._palm_hold_start
        progress = min(1.0, held / hold_duration)
        if held >= hold_duration:
            self._last_palm_toggle_ts = now
            self._palm_toggled_this_hold = True
            return True, 1.0
        return False, progress

    def check_hold(self, key: str, active: bool, hold_s: float = 0.4, cooldown_s: float = 1.0) -> tuple[bool, float]:
        """Generic hold-to-trigger with cooldown. Returns (fired, progress 0..1)."""
        now = self._clock()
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
        now = self._clock()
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

    def compute_two_finger_scroll(
        self,
        mid_x: float,
        mid_y: float,
        hand_scale: float,
        aspect: float = 16.0 / 9.0,
        scroll_speed: int = 60,
    ) -> tuple[int, int, int]:
        """Return `(vertical_wheel_units, legacy_v_ticks, legacy_h_ticks)`.

        - Smooth proportional scrolling: wheel units follow hand speed continuously.
        - Scale-invariant: normalized by `hand_scale`.
        - Axis-locked per stroke so vertical scrolling never drifts sideways.
        """
        now = self._clock()
        if self._last_two_finger_xy is None:
            self._last_two_finger_xy = (mid_x, mid_y)
            self._scroll_axis = None
            self._axis_accum = [0.0, 0.0]
            self._last_scroll_motion_ts = now
            self._last_scroll_ts = now
            self._scroll_vel_ema = 0.0
            return 0, 0, 0

        if (now - self._last_scroll_ts) < 0.020:
            return 0, 0, 0

        lx, ly = self._last_two_finger_xy
        eff_scale = max(0.025, hand_scale)
        dx_hw = ((mid_x - lx) * aspect) / eff_scale
        dy_hw = (ly - mid_y) / eff_scale  # positive when fingers move UP
        self._last_two_finger_xy = (mid_x, mid_y)

        if abs(dx_hw) < 0.008 and abs(dy_hw) < 0.008:
            self._scroll_vel_ema *= 0.5
            if self._scroll_axis is not None and now - self._last_scroll_motion_ts > 0.45:
                self._scroll_axis = None
                self._axis_accum = [0.0, 0.0]
            return 0, 0, 0
        self._last_scroll_motion_ts = now

        if self._scroll_axis is None:
            self._axis_accum[0] += abs(dx_hw)
            self._axis_accum[1] += abs(dy_hw)
            ax, ay = self._axis_accum
            if max(ax, ay) < 0.035:
                return 0, 0, 0
            # Strongly favor vertical scrolling unless sideways motion clearly dominates
            self._scroll_axis = "h" if ax > ay * 1.45 else "v"

        d_hw = dy_hw if self._scroll_axis == "v" else dx_hw
        if abs(d_hw) < 0.010:
            return 0, 0, 0

        self._last_scroll_ts = now
        speed_mult = 0.40 + (max(10, min(100, scroll_speed)) / 100.0) * 1.60  # 0.56 .. 2.00
        # Smoothly blend motion velocity so scrolling feels fluid like a laptop touchpad
        self._scroll_vel_ema = 0.65 * d_hw + 0.35 * self._scroll_vel_ema
        # Gentle non-linear boost for faster swipes while keeping slow scrolls silky smooth
        mag = abs(self._scroll_vel_ema)
        boost = 1.0 + min(2.2, mag * 4.0)
        raw_units = self._scroll_vel_ema * 780.0 * speed_mult * boost
        wheel_units = int(max(-480, min(480, round(raw_units))))
        if wheel_units == 0:
            wheel_units = 15 if d_hw > 0 else -15
        legacy_ticks = int(max(-10, min(10, round(wheel_units / 90.0)))) or (1 if wheel_units > 0 else -1)
        if self._scroll_axis == "v":
            return wheel_units, legacy_ticks, 0
        return 0, 0, legacy_ticks


class GestureEngine:
    """Real-time hand tracker that uses MediaPipe HandLandmarker when available, else OpenCV."""

    def __init__(self, model_path: Path | str | None = None, clock_fn=None) -> None:
        self._model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._clock = clock_fn or time.perf_counter
        self._detector = None
        self._image_detector = None  # IMAGE-mode detector for zoomed small-hand crops
        self._mode: Literal["mediapipe", "opencv"] = "opencv"
        self._state = _GestureStateMachine(clock_fn=self._clock)
        self._sensitivity: int = 75
        self._smoothing: int = 60
        self._cursor_speed: int = 65
        self._cursor_precision: int = 60
        self._pinch_sensitivity: int = 65
        self._scroll_speed: int = 60
        self._screen_w: int = 1920
        self._screen_h: int = 1080
        self._last_ts_ms: int = 0

        self._small_hand_boost: bool = True
        self._draw_mode: bool = False
        self._needs_reinit: bool = False
        self._built_sensitivity: int = -1

        # Last known hand location & dropout survival grace window (200 ms)
        self._last_hand_box: tuple[float, float, float] | None = None
        self._last_hand_ts: float = 0.0
        self._miss_grace_s: float = 0.20
        self._search_flip: int = 0
        self._empty_zoom_tick: int = 0
        self._last_error: str = ""

        self._init_backend()

    @property
    def engine_name(self) -> str:
        return "MediaPipe 21-pt AI" if self._mode == "mediapipe" else "OpenCV Hand Tracker"

    @property
    def is_mediapipe_active(self) -> bool:
        return self._mode == "mediapipe"

    @property
    def is_fallback(self) -> bool:
        return self._mode != "mediapipe"

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def model_path(self) -> Path:
        return self._model_path

    def retry_mediapipe(self) -> tuple[bool, str]:
        """Explicitly retry initializing MediaPipe HandLandmarker and return `(ok, reason_or_status)`."""
        self.close()
        self._init_backend()
        if self._mode == "mediapipe":
            return True, "MediaPipe 21-pt AI loaded successfully."
        return False, self._last_error or "Could not initialize MediaPipe HandLandmarker."

    @property
    def draw_mode(self) -> bool:
        return self._draw_mode

    def set_screen_size(self, width: int, height: int) -> None:
        self._screen_w = max(640, int(width))
        self._screen_h = max(480, int(height))

    def update_tuning(self, sensitivity: int, smoothing: int) -> None:
        self._sensitivity = max(10, min(100, int(sensitivity)))
        self._smoothing = max(10, min(100, int(smoothing)))
        if self._mode == "mediapipe" and abs(self._sensitivity - self._built_sensitivity) >= 5:
            self._needs_reinit = True  # rebuilt on the camera thread before the next frame

    def update_hand_tuning(
        self,
        *,
        cursor_speed: int | None = None,
        cursor_precision: int | None = None,
        pinch_sensitivity: int | None = None,
        scroll_speed: int | None = None,
        sensitivity: int | None = None,
        smoothing: int | None = None,
    ) -> None:
        if cursor_speed is not None:
            self._cursor_speed = max(10, min(100, int(cursor_speed)))
        if cursor_precision is not None:
            self._cursor_precision = max(10, min(100, int(cursor_precision)))
        if pinch_sensitivity is not None:
            self._pinch_sensitivity = max(10, min(100, int(pinch_sensitivity)))
        if scroll_speed is not None:
            self._scroll_speed = max(10, min(100, int(scroll_speed)))
        if sensitivity is not None or smoothing is not None:
            self.update_tuning(
                sensitivity if sensitivity is not None else self._sensitivity,
                smoothing if smoothing is not None else self._smoothing,
            )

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
        self._last_error = ""
        if not self._model_path.exists():
            self._mode = "opencv"
            self._detector = None
            self._last_error = (
                f"Hand tracking model file not found ({self._model_path.name}). "
                "Using OpenCV fallback."
            )
            logger.warning("HandLandmarker model missing at %s — falling back to OpenCV.", self._model_path)
            return
        if self._model_path.stat().st_size < 100_000:
            self._mode = "opencv"
            self._detector = None
            self._last_error = (
                f"Hand tracking model file looks damaged or incomplete ({self._model_path.name}). "
                "Using OpenCV fallback."
            )
            logger.warning("HandLandmarker model appears damaged (%d bytes) — falling back to OpenCV.", self._model_path.stat().st_size)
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
            self._last_error = ""
        except Exception as exc:
            self.close()
            self._mode = "opencv"
            self._last_error = f"MediaPipe hand model failed to load: {exc}"
            logger.warning("MediaPipe HandLandmarker initialization failed (%s) — falling back to OpenCV.", exc)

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
            # Search: only run zoomed scan every 3rd empty frame so idle FPS stays at 25-30 FPS
            self._empty_zoom_tick = (self._empty_zoom_tick + 1) % 3
            if self._empty_zoom_tick != 0:
                return None, None
            # Alternate overlapping left / right 60% strips (~1.7x zoom on 16:9 webcams)
            self._search_flip ^= 1
            cw = int(w * 0.6)
            crop = (0 if self._search_flip else w - cw, 0, cw, h)

        x0, y0, cw, ch = crop
        sub = rgb_frame[y0:y0 + ch, x0:x0 + cw]
        max_side = max(cw, ch)
        if max_side > 480:
            scale = 480.0 / max_side
            sub = cv2.resize(sub, (max(64, int(cw * scale)), max(64, int(ch * scale))), interpolation=cv2.INTER_LINEAR)
        sub = np.ascontiguousarray(sub)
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
        self._last_hand_ts = self._clock()

    def _process_mediapipe(self, rgb_frame: np.ndarray) -> HandTrackingResult:
        import mediapipe as mp

        frame_ts = self._clock()
        ts_ms = int(frame_ts * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        h, w = rgb_frame.shape[:2]
        aspect = float(w) / float(max(1, h))
        # Downscale 720p+ frames to 480px wide for primary MediaPipe pass (~2x faster than 640px, still accurate)
        if w > 480:
            det_w = 480
            det_h = max(180, int(round(h * (det_w / float(w)))))
            det_rgb = np.ascontiguousarray(cv2.resize(rgb_frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR))
        else:
            det_rgb = rgb_frame

        # Fast lighting check (<0.05 ms) to show "Too dark" guidance when illumination is poor
        too_dark = float(det_rgb[::8, ::8].mean()) < 38.0

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=det_rgb)
        detection = self._detector.detect_for_video(mp_image, ts_ms)

        pts: list[tuple[float, float]] | None = None
        secondary_pts: list[tuple[float, float]] | None = None
        handedness = None
        zoom_assisted = False

        if detection.hand_landmarks:
            if len(detection.hand_landmarks) >= 2:
                pts0 = [(float(lm.x), float(lm.y)) for lm in detection.hand_landmarks[0]]
                pts1 = [(float(lm.x), float(lm.y)) for lm in detection.hand_landmarks[1]]
                if _dist(pts0[0], pts1[0]) > 0.08:
                    pts = pts0
                    secondary_pts = pts1
                    handedness = detection.handedness
            if pts is None:
                pts = [(float(lm.x), float(lm.y)) for lm in detection.hand_landmarks[0]]
                handedness = detection.handedness
        elif self._small_hand_boost:
            # When recently tracking a hand, run zoomed crop immediately; when idle with no hand,
            # probe every 3rd frame so empty-room CPU cost stays ~2x faster (30+ FPS at 720p)
            recently_seen = self._last_hand_box is not None and (frame_ts - self._last_hand_ts) < 1.2
            self._empty_zoom_tick = (self._empty_zoom_tick + 1) % 3
            if recently_seen or self._empty_zoom_tick == 0:
                pts, handedness = self._detect_zoomed(rgb_frame)
                zoom_assisted = pts is not None

        conf = 0.95
        if handedness and handedness[0]:
            conf = float(handedness[0][0].score)

        return self.process_landmarks(
            pts,
            secondary_pts=secondary_pts,
            conf=conf,
            frame_w=w,
            frame_h=h,
            aspect=aspect,
            zoom_assisted=zoom_assisted,
            frame_too_dark=too_dark,
            frame_ts=frame_ts,
        )

    def process_landmarks(
        self,
        pts: list[tuple[float, float]] | None,
        *,
        secondary_pts: list[tuple[float, float]] | None = None,
        conf: float = 0.95,
        frame_w: int = 1280,
        frame_h: int = 720,
        aspect: float | None = None,
        zoom_assisted: bool = False,
        frame_too_dark: bool = False,
        frame_ts: float | None = None,
    ) -> HandTrackingResult:
        """Classify 21-point landmarks into fast touchpad cursor, click, scroll, palm, or draw events.

        Also used directly by automated tests with synthetic landmarks (zero real camera/mouse).
        """
        now = frame_ts if frame_ts is not None else self._clock()
        asp = aspect if aspect is not None else (float(frame_w) / float(max(1, frame_h)))
        res = HandTrackingResult(
            engine_name=self.engine_name,
            draw_mode=self._draw_mode,
            zoom_assisted=zoom_assisted,
            frame_too_dark=frame_too_dark,
            frame_ts=now,
        )

        # Case 0: Both Hands Raised -> Invisibility Cloak toggle
        if pts is not None and secondary_pts is not None and len(pts) == 21 and len(secondary_pts) == 21:
            if _dist(pts[0], secondary_pts[0]) > 0.08:
                if self._state.force_end_drag():
                    res.drag_event = "end"
                self._remember_hand(pts, frame_w, frame_h)
                res.hand_present = True
                res.hand_count = 2
                res.landmarks = pts
                res.secondary_landmarks = secondary_pts
                fired, hold_prog = self._state.check_hold("both_hands_vanish", True, hold_s=0.45, cooldown_s=1.8)
                res.gesture_id = "g_both_hands_vanish"
                res.gesture_label = "Both Hands • Vanish"
                res.confidence = conf
                res.discrete_trigger = fired
                res.both_hands_hold_progress = hold_prog
                self._state.reset_scroll()
                self._state.reset_touchpad_anchor()
                self._state.check_open_palm_toggle(False)
                self._state.release_pen()
                return res

        self._state.check_hold("both_hands_vanish", False)

        # Dropout survival: tolerate 150-200 ms of lost tracking without resetting or jumping!
        if not pts or len(pts) < 21:
            if self._last_hand_ts > 0.0 and (now - self._last_hand_ts) <= self._miss_grace_s:
                res.tracking_lost_grace = True
                self._state.mark_brief_dropout()
                return res
            if self._state.force_end_drag():
                res.drag_event = "end"
            self._state.reset()
            return res

        self._remember_hand(pts, frame_w, frame_h)
        res.hand_present = True
        res.hand_count = 1
        res.landmarks = pts

        wrist = pts[0]
        middle_mcp = pts[9]
        # Aspect-corrected hand scale (invariant to distance AND 16:9 frame ratio)
        def _adist(a: tuple[float, float], b: tuple[float, float]) -> float:
            return math.hypot((a[0] - b[0]) * asp, a[1] - b[1])

        hand_scale = max(0.020, _adist(wrist, middle_mcp))

        # Finger extension checks (relaxed for comfortable natural hand posture)
        index_up = _adist(pts[8], wrist) > _adist(pts[6], wrist) * 1.07
        middle_up = _adist(pts[12], wrist) > _adist(pts[10], wrist) * 1.12
        ring_up = _adist(pts[16], wrist) > _adist(pts[14], wrist) * 1.12
        pinky_up = _adist(pts[20], wrist) > _adist(pts[18], wrist) * 1.12
        thumb_open = _adist(pts[4], pts[5]) > hand_scale * 0.42

        # True closed fist: all 4 fingertips curled back near/below the knuckles (never a pinch!)
        index_curled_in_palm = _adist(pts[8], wrist) < _adist(pts[5], wrist) * 1.12
        is_fist = (
            index_curled_in_palm
            and (not index_up)
            and (not middle_up)
            and (not ring_up)
            and (not pinky_up)
            and (not thumb_open)
        )

        pinch_ratio = _adist(pts[4], pts[8]) / hand_scale
        mid_pinch_ratio = _adist(pts[4], pts[12]) / hand_scale
        pinch_thresh = 0.26 + (self._pinch_sensitivity / 100.0) * 0.20  # 0.28..0.46 (default 65 -> 0.39)

        is_pinched = (not is_fist) and pinch_ratio < pinch_thresh
        is_released = is_fist or pinch_ratio > pinch_thresh * 1.40
        is_mid_pinched = (not is_fist) and (not is_pinched) and mid_pinch_ratio < (pinch_thresh * 0.92) and index_up
        is_mid_released = is_fist or mid_pinch_ratio > pinch_thresh * 1.38

        is_open_palm = (
            (not is_fist)
            and (not is_pinched)
            and (not is_mid_pinched)
            and index_up
            and middle_up
            and ring_up
            and pinky_up
            and thumb_open
        )
        is_two_fingers = (
            (not is_pinched)
            and (not is_mid_pinched)
            and index_up
            and middle_up
            and (not ring_up)
            and (not pinky_up)
        )
        is_three_fingers = (not is_pinched) and index_up and middle_up and ring_up and not pinky_up
        # Relaxed pointing hand: index extended, not open palm, not two-finger scroll, not fist, not pinching
        # Allows slightly relaxed ring/pinky or thumb resting casually near index without stopping cursor!
        is_relaxed_point = (
            (not is_pinched)
            and (not is_mid_pinched)
            and (not is_open_palm)
            and (not is_two_fingers)
            and index_up
        )

        if self._draw_mode:
            return self._classify_draw(
                res, pts, conf, hand_scale, is_pinched, is_released,
                is_open_palm, is_two_fingers, is_three_fingers,
            )

        # Stable anchor (65% index knuckle + 35% index tip) resists tip curl during pinch
        anchor_x = pts[5][0] * 0.65 + pts[8][0] * 0.35
        anchor_y = pts[5][1] * 0.65 + pts[8][1] * 0.35

        # Detect pinch-approach closing motion so cursor freezes right before contact (keeps 40-px aim!)
        pinch_closing = (
            (not is_fist)
            and (pinch_ratio < pinch_thresh * 1.32)
            and (pinch_ratio < self._state._prev_pinch_ratio - 0.015)
        )
        self._state._prev_pinch_ratio = pinch_ratio

        # Priority 1: Thumb + Index Pinch (Quick Click, Quick Double-Click, or Hold+Move Drag & Drop)
        pinch_evt = self._state.update_pinch_interaction(
            is_pinched, is_released, (anchor_x, anchor_y), hand_scale, asp
        )
        if pinch_evt:
            self._state.reset_scroll()
            self._state.check_open_palm_toggle(False)
            res.confidence = conf
            if pinch_evt == "click":
                res.gesture_id = "g_pinch_click"
                res.gesture_label = "Thumb + Index Pinch • Click"
                res.discrete_trigger = True
            elif pinch_evt == "double_click":
                res.gesture_id = "g_double_click"
                res.gesture_label = "Double-Click"
                res.discrete_trigger = True
            elif pinch_evt == "drag_start":
                res.gesture_id = "g_pinch_drag"
                res.gesture_label = "Pinch & Hold • Dragging"
                res.drag_event = "start"
                res.discrete_trigger = True
                # Prime anchor for smooth drag delta on next frame
                self._state.compute_touchpad_delta(
                    anchor_x, anchor_y, hand_scale, asp, self._cursor_speed, self._cursor_precision, self._screen_w
                )
            elif pinch_evt == "drag_move":
                res.gesture_id = "g_pinch_drag"
                res.gesture_label = "Pinch & Hold • Dragging"
                res.drag_event = "move"
                res.cursor_delta_px = self._state.compute_touchpad_delta(
                    anchor_x, anchor_y, hand_scale, asp, self._cursor_speed, self._cursor_precision, self._screen_w
                )
                res.pointer_xy = (anchor_x, anchor_y)
            elif pinch_evt == "drag_end":
                res.gesture_id = "g_pinch_drag"
                res.gesture_label = "Released • Dropped"
                res.drag_event = "end"
                res.discrete_trigger = True
            else:  # "pinch_hold" — holding cursor still on target
                res.gesture_id = "g_pinch_click"
                res.gesture_label = "Thumb + Index Pinch"
            return res

        # Priority 1b: Thumb + Middle Finger Pinch -> instant Right-Click (context menu)
        right_clk = self._state.check_right_click_pinch(is_mid_pinched, is_mid_released)
        if right_clk or is_mid_pinched:
            res.gesture_id = "g_right_click"
            res.gesture_label = "Thumb + Middle • Right-Click"
            res.confidence = conf
            res.discrete_trigger = right_clk
            self._state.reset_scroll()
            self._state.check_open_palm_toggle(False)
            return res

        # Priority 2: Open Palm (Hold steady ~0.50s to Pause / Resume ONCE per hold; waving ignored!)
        if is_open_palm:
            if self._state.force_end_drag():
                res.drag_event = "end"
            toggled, hold_prog = self._state.check_open_palm_toggle(
                True, palm_xy=pts[9], hand_scale=hand_scale, aspect=asp
            )
            res.gesture_id = "g_open_palm"
            res.gesture_label = "Open Palm"
            res.confidence = conf
            res.discrete_trigger = toggled
            res.palm_hold_progress = hold_prog
            self._state.reset_scroll()
            self._state.reset_touchpad_anchor()
            self._state.suppress_pinch_briefly(0.28)
            return res
        self._state.check_open_palm_toggle(False)

        # Priority 2b: Fist Clutch (stops cursor so user can reposition hand with zero jump)
        if is_fist:
            if self._state.force_end_drag():
                res.drag_event = "end"
            self._state.reset_touchpad_anchor()
            self._state.reset_scroll()
            self._state.suppress_pinch_briefly(0.18)
            res.gesture_id = "g_fist_clutch"
            res.gesture_label = "Fist • Cursor Stopped (Reposition)"
            res.confidence = conf
            return res

        # Debounce continuous poses so a single noisy frame doesn't interrupt cursor / scroll
        candidate = "two" if is_two_fingers else ("index" if is_relaxed_point else "none")
        pose = self._state.stable_pose(candidate)
        is_two_fingers = pose == "two" and index_up
        is_relaxed_point = pose == "index" and index_up

        # Priority 3: Two Fingers — smooth proportional scroll (cursor & click locked out!)
        if is_two_fingers:
            self._state.reset_touchpad_anchor()
            self._state.suppress_pinch_briefly(0.25)
            mid_x = (pts[8][0] + pts[12][0]) * 0.5
            mid_y = (pts[8][1] + pts[12][1]) * 0.5
            self._fill_two_finger_scroll(res, mid_x, mid_y, hand_scale, conf, aspect=asp)
            return res
        self._state.reset_scroll()

        # Priority 4: Index Finger — Touchpad-style relative cursor control
        if is_relaxed_point:
            if pinch_closing:
                # Freeze cursor during rapid pinch closing so aim never drifts off a 40-px target
                res.cursor_delta_px = (0.0, 0.0)
            else:
                res.cursor_delta_px = self._state.compute_touchpad_delta(
                    anchor_x,
                    anchor_y,
                    hand_scale=hand_scale,
                    aspect=asp,
                    cursor_speed=self._cursor_speed,
                    cursor_precision=self._cursor_precision,
                    screen_w=self._screen_w,
                )
            res.pointer_xy = (anchor_x, anchor_y)
            res.gesture_id = "g_index_move"
            res.gesture_label = "Index Finger"
            res.confidence = conf
            return res

        self._state.reset_touchpad_anchor()
        return res

    def _fill_two_finger_scroll(
        self,
        res: HandTrackingResult,
        mid_x: float,
        mid_y: float,
        hand_scale: float,
        conf: float,
        aspect: float = 16.0 / 9.0,
    ) -> None:
        wheel_units, v_ticks, h_ticks = self._state.compute_two_finger_scroll(
            mid_x, mid_y, hand_scale, aspect=aspect, scroll_speed=self._scroll_speed
        )
        res.confidence = conf
        if self._state.scroll_axis == "h":
            res.gesture_id = "g_two_fingers_side"
            res.gesture_label = "Two Fingers Swipe ←→"
            res.hscroll_delta = h_ticks
            res.discrete_trigger = h_ticks != 0
        else:
            res.gesture_id = "g_two_fingers_up"
            res.gesture_label = "Two Fingers Scroll"
            res.scroll_wheel_units = wheel_units
            res.scroll_delta = v_ticks
            res.discrete_trigger = wheel_units != 0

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
                toggled, hold_prog = self._state.check_open_palm_toggle(
                    True, palm_xy=pts[9], hand_scale=hand_scale
                )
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
        too_dark = bool(rgb_frame.size > 0 and float(rgb_frame[::8, ::8].mean()) < 38.0)
        res = HandTrackingResult(
            engine_name=self.engine_name,
            draw_mode=self._draw_mode,
            frame_too_dark=too_dark,
        )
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
