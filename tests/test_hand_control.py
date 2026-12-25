"""Automated tests for GestureVoice fast hand control (simulated landmarks + mocked mouse).

NEVER moves or clicks the real OS mouse. Uses deterministic synthetic 21-point
MediaPipe landmarks and an injectable monotonic clock.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gesturevoice.services.gesture_engine import GestureEngine
from gesturevoice.services.system_executor import SystemExecutor


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _MockMouseBackend:
    """In-memory multi-monitor mouse backend — NEVER touches the real OS mouse."""

    def __init__(self, vrect: tuple[int, int, int, int] = (0, 0, 1920, 1080), start_xy=(960, 540)) -> None:
        self._vrect = vrect
        self.x, self.y = start_xy
        self.moves: list[tuple[int, int, bool]] = []
        self.left_clicks: list[tuple[int, int]] = []
        self.double_clicks: list[tuple[int, int]] = []
        self.right_clicks: list[tuple[int, int]] = []
        self.left_is_down: bool = False
        self.left_downs: int = 0
        self.left_ups: int = 0
        self.scrolls: list[int] = []
        self.hscrolls: list[int] = []

    def virtual_screen_rect(self) -> tuple[int, int, int, int]:
        return self._vrect

    def get_cursor_pos(self) -> tuple[int, int]:
        return int(self.x), int(self.y)

    def set_cursor_pos(self, x: int, y: int, drag: bool = False) -> None:
        self.x, self.y = int(x), int(y)
        self.moves.append((self.x, self.y, bool(drag)))

    def left_click(self) -> None:
        self.left_clicks.append((self.x, self.y))

    def double_click(self) -> None:
        self.double_clicks.append((self.x, self.y))

    def right_click(self) -> None:
        self.right_clicks.append((self.x, self.y))

    def left_down(self) -> None:
        self.left_is_down = True
        self.left_downs += 1

    def left_up(self) -> None:
        self.left_is_down = False
        self.left_ups += 1

    def scroll(self, wheel_units: int) -> None:
        self.scrolls.append(int(wheel_units))

    def hscroll(self, wheel_units: int) -> None:
        self.hscrolls.append(int(wheel_units))


def make_hand(
    cx: float = 0.5,
    cy: float = 0.5,
    scale: float = 0.16,
    *,
    index_up: bool = True,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    thumb_open: bool = True,
    pinch_index: bool = False,
    pinch_middle: bool = False,
    thumb_near_index: bool = False,
    aspect: float = 16.0 / 9.0,
) -> list[tuple[float, float]]:
    """Build a realistic 21-point MediaPipe hand landmark skeleton centered around `(cx, cy)`."""
    # Express local offsets in aspect-corrected height units, then divide X by aspect
    def _pt(dx_h: float, dy_h: float) -> tuple[float, float]:
        return (cx + (dx_h * scale) / aspect, cy + dy_h * scale)

    pts: list[tuple[float, float]] = [(0.0, 0.0)] * 21
    # Wrist (0) at bottom, middle MCP (9) one `scale` above wrist
    pts[0] = _pt(0.0, 0.50)
    pts[1] = _pt(-0.30, 0.25)
    pts[2] = _pt(-0.46, 0.02)
    pts[3] = _pt(-0.56, -0.22)
    pts[4] = _pt(-0.70, -0.42) if thumb_open else _pt(-0.22, -0.18)

    # Index finger (5-8)
    pts[5] = _pt(-0.26, -0.45)
    pts[6] = _pt(-0.28, -0.82)
    pts[7] = _pt(-0.29, -1.12)
    pts[8] = _pt(-0.30, -1.42) if index_up else _pt(-0.22, -0.35)

    # Middle finger (9-12)
    pts[9] = _pt(0.0, -0.50)
    pts[10] = _pt(0.0, -0.88)
    pts[11] = _pt(0.0, -1.20)
    pts[12] = _pt(0.0, -1.52) if middle_up else _pt(0.02, -0.36)

    # Ring finger (13-16)
    pts[13] = _pt(0.24, -0.44)
    pts[14] = _pt(0.26, -0.78)
    pts[15] = _pt(0.27, -1.06)
    pts[16] = _pt(0.28, -1.34) if ring_up else _pt(0.22, -0.32)

    # Pinky finger (17-20)
    pts[17] = _pt(0.46, -0.34)
    pts[18] = _pt(0.48, -0.62)
    pts[19] = _pt(0.50, -0.84)
    pts[20] = _pt(0.52, -1.08) if pinky_up else _pt(0.40, -0.24)

    if thumb_near_index:
        # Thumb resting naturally near index (~0.55x hand_scale away — NOT pinched)
        pts[4] = _pt(-0.30 - 0.56, -1.42 + 0.12)
    if pinch_index:
        pts[8] = _pt(-0.30, -1.08)
        pts[4] = _pt(-0.32, -1.02)  # ~0.06x hand_scale apart
    if pinch_middle:
        pts[12] = _pt(0.0, -1.06)
        pts[4] = _pt(-0.04, -1.02)  # ~0.06x hand_scale apart
    return pts


class TestGesture1MoveCursor(unittest.TestCase):
    """Step 2 — Gesture 1: Touchpad-style Move Cursor."""

    def _make_pair(self, vrect=(0, 0, 1920, 1080), start_xy=(100, 540)):
        clock = _FakeClock()
        mouse = _MockMouseBackend(vrect=vrect, start_xy=start_xy)
        ex = SystemExecutor(mouse_backend=mouse)
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)
        ge.set_screen_size(1920, 1080)
        return clock, mouse, ex, ge

    def test_01_fast_flick_crosses_full_screen_under_half_second_with_small_hand_move(self) -> None:
        """A small relaxed ~1.1 hand-width flick crosses the entire 1920px screen in < 0.5s."""
        clock, mouse, ex, ge = self._make_pair(start_xy=(20, 540))
        scale = 0.16
        aspect = 16.0 / 9.0
        # 2 settle frames + 12 frames (~0.40s) moving just ~10% of frame width (~1.1 hand-widths)
        x = 0.45
        for _ in range(2):
            clock.advance(1.0 / 30.0)
            ge.process_landmarks(make_hand(cx=x, cy=0.5, scale=scale))

        t_start = clock()
        for _ in range(12):
            clock.advance(1.0 / 30.0)
            x += 0.009  # total frame travel = 0.108 (~11% of camera width, NOT 72%!)
            res = ge.process_landmarks(make_hand(cx=x, cy=0.5, scale=scale, aspect=aspect))
            if res.cursor_delta_px is not None:
                ex.move_cursor_by_delta(*res.cursor_delta_px)
        elapsed = clock() - t_start
        self.assertLess(elapsed, 0.50)
        self.assertGreaterEqual(mouse.x, 1850, f"Expected full screen cross, reached x={mouse.x}")

    def test_02_slow_movement_is_precise_and_still_hand_has_zero_shake(self) -> None:
        """Slow motion gives fine precision; stationary hand with micro-noise produces zero shaking."""
        clock, mouse, ex, ge = self._make_pair(start_xy=(960, 540))
        # Prime pointing pose
        for _ in range(3):
            clock.advance(1.0 / 30.0)
            res = ge.process_landmarks(make_hand(cx=0.5, cy=0.5))
            if res.cursor_delta_px is not None:
                ex.move_cursor_by_delta(*res.cursor_delta_px)

        # Stationary with realistic MediaPipe micro-jitter (+/- 0.00025 normalized) -> ZERO cursor drift!
        start_x, start_y = mouse.x, mouse.y
        for i in range(20):
            clock.advance(1.0 / 30.0)
            jx = 0.00022 if (i % 2 == 0) else -0.00022
            jy = -0.00018 if (i % 3 == 0) else 0.00018
            res = ge.process_landmarks(make_hand(cx=0.5 + jx, cy=0.5 + jy))
            if res.cursor_delta_px is not None:
                ex.move_cursor_by_delta(*res.cursor_delta_px)
        self.assertLessEqual(abs(mouse.x - start_x), 1, "Stationary hand must not shake cursor X")
        self.assertLessEqual(abs(mouse.y - start_y), 1, "Stationary hand must not shake cursor Y")

        # Slow movement -> small controlled pixel travel (precise)
        x = 0.5
        for _ in range(10):
            clock.advance(1.0 / 30.0)
            x += 0.0012
            res = ge.process_landmarks(make_hand(cx=x, cy=0.5))
            if res.cursor_delta_px is not None:
                ex.move_cursor_by_delta(*res.cursor_delta_px)
        moved = mouse.x - start_x
        self.assertGreater(moved, 10)
        self.assertLess(moved, 220, f"Slow move should stay precise, moved {moved}px")

    def test_03_near_and_far_hands_feel_identical(self) -> None:
        """Moving 0.5 hand-widths near camera (scale=0.28) vs far (scale=0.09) moves nearly the same pixels."""
        deltas = []
        for scale in (0.28, 0.09):
            clock, mouse, ex, ge = self._make_pair(start_xy=(400, 540))
            aspect = 16.0 / 9.0
            x = 0.45
            for _ in range(3):
                clock.advance(1.0 / 30.0)
                ge.process_landmarks(make_hand(cx=x, cy=0.5, scale=scale, aspect=aspect))
            step_x = (0.5 * scale / aspect) / 10.0  # 0.5 hand-widths over 10 frames
            for _ in range(10):
                clock.advance(1.0 / 30.0)
                x += step_x
                res = ge.process_landmarks(make_hand(cx=x, cy=0.5, scale=scale, aspect=aspect))
                if res.cursor_delta_px is not None:
                    ex.move_cursor_by_delta(*res.cursor_delta_px)
            deltas.append(mouse.x - 400)
        near_px, far_px = deltas
        self.assertGreater(near_px, 150)
        self.assertAlmostEqual(near_px, far_px, delta=near_px * 0.12, msg=f"near={near_px} vs far={far_px}")

    def test_04_fist_clutch_stops_cursor_and_repositions_without_jump(self) -> None:
        """Making a fist stops the cursor; moving fist back & re-pointing causes ZERO jump."""
        clock, mouse, ex, ge = self._make_pair(start_xy=(500, 540))
        x = 0.5
        for _ in range(6):
            clock.advance(1.0 / 30.0)
            x += 0.008
            res = ge.process_landmarks(make_hand(cx=x, cy=0.5))
            if res.cursor_delta_px is not None:
                ex.move_cursor_by_delta(*res.cursor_delta_px)
        stopped_x = mouse.x
        self.assertGreater(stopped_x, 600)

        # Make a fist and pull hand way back to the left (0.25)
        for step in range(8):
            clock.advance(1.0 / 30.0)
            x -= 0.035
            res = ge.process_landmarks(
                make_hand(cx=x, cy=0.5, index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_open=False)
            )
            self.assertEqual(res.gesture_id, "g_fist_clutch")
            self.assertIsNone(res.cursor_delta_px)
        self.assertEqual(mouse.x, stopped_x)

        # Re-open index finger at new position (x ~ 0.27) -> ZERO jump!
        for _ in range(2):
            clock.advance(1.0 / 30.0)
            res = ge.process_landmarks(make_hand(cx=x, cy=0.5))
            if res.cursor_delta_px is not None:
                ex.move_cursor_by_delta(*res.cursor_delta_px)
        self.assertEqual(mouse.x, stopped_x, "Resuming from fist clutch must NEVER jump the cursor!")

    def test_05_relaxed_pointing_and_dropout_survival_and_multimonitor(self) -> None:
        """Relaxed fingers, thumb near index, 180ms lost tracking, and multi-monitor negative X all work cleanly."""
        # Dual monitor: left monitor [-1920..0), primary [0..1920)
        clock, mouse, ex, ge = self._make_pair(vrect=(-1920, 0, 3840, 1080), start_xy=(50, 540))
        x = 0.55
        # Relaxed hand: ring finger slightly open + thumb resting near index
        for _ in range(8):
            clock.advance(1.0 / 30.0)
            x -= 0.008
            res = ge.process_landmarks(make_hand(cx=x, cy=0.5, index_up=True, ring_up=True, thumb_near_index=True))
            self.assertEqual(res.gesture_id, "g_index_move")
            if res.cursor_delta_px is not None:
                ex.move_cursor_by_delta(*res.cursor_delta_px)
        # Crossed smoothly into left monitor (negative X)!
        self.assertLess(mouse.x, 0, f"Expected cursor to cross onto left monitor (<0), got x={mouse.x}")
        before_drop_x = mouse.x

        # Drop 5 frames (~167 ms < 200 ms grace) -> MUST NOT reset or jump when hand returns
        for _ in range(5):
            clock.advance(1.0 / 30.0)
            res_miss = ge.process_landmarks(None)
            self.assertTrue(res_miss.tracking_lost_grace)
        # Hand reappears slightly shifted -> first recovered frame re-anchors with ZERO jump
        clock.advance(1.0 / 30.0)
        res_back = ge.process_landmarks(make_hand(cx=x - 0.05, cy=0.52, index_up=True, ring_up=True))
        if res_back.cursor_delta_px is not None:
            ex.move_cursor_by_delta(*res_back.cursor_delta_px)
        self.assertEqual(mouse.x, before_drop_x, "Returning from <=200ms dropout must not jump!")


class TestGesture2ClickDragRightClick(unittest.TestCase):
    """Step 2 — Gesture 2: Left Click, Double-Click, Drag & Drop, Right-Click & Stuck-Button Safety."""

    def _dispatch(self, res, ex: SystemExecutor) -> None:
        if res.drag_event == "start":
            ex.mouse_down_left()
        elif res.drag_event == "move" and res.cursor_delta_px is not None:
            ex.move_cursor_by_delta(*res.cursor_delta_px, drag=True)
        elif res.drag_event == "end":
            ex.mouse_up_left()
        elif res.gesture_id == "g_pinch_click" and res.discrete_trigger:
            ex.click_mouse()
        elif res.gesture_id == "g_double_click" and res.discrete_trigger:
            ex.double_click_mouse()
        elif res.gesture_id == "g_right_click" and res.discrete_trigger:
            ex.right_click_mouse()
        elif res.gesture_id == "g_index_move" and res.cursor_delta_px is not None:
            ex.move_cursor_by_delta(*res.cursor_delta_px)

    def test_01_quick_pinch_clicks_40px_target_without_drift_and_double_pinch_double_clicks(self) -> None:
        """20 consecutive quick pinches land inside a 40px target (>=95% accuracy); two quick pinches double-click."""
        clock = _FakeClock()
        mouse = _MockMouseBackend(start_xy=(500, 500))
        ex = SystemExecutor(mouse_backend=mouse)
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)

        hits = 0
        for trial in range(20):
            # Reset cursor cleanly to center of a 40x40 target (target radius = 20 px)
            mouse.x, mouse.y = 500, 500
            clock.advance(0.60)  # Separate trials so each is a single quick pinch
            for _ in range(3):
                clock.advance(1.0 / 30.0)
                self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5)), ex)
            # Pinch closes for 3 frames (~100ms), then releases
            for _ in range(3):
                clock.advance(1.0 / 30.0)
                self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=True)), ex)
            clock.advance(1.0 / 30.0)
            self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=False)), ex)
            if len(mouse.left_clicks) == trial + 1:
                cx, cy = mouse.left_clicks[-1]
                if abs(cx - 500) <= 20 and abs(cy - 500) <= 20:
                    hits += 1

        accuracy = hits / 20.0
        self.assertGreaterEqual(accuracy, 0.95, f"40-px click accuracy {accuracy:.0%} below 95% target")

        # Two quick pinches within 0.45s -> double-click
        mouse.left_clicks.clear()
        mouse.double_clicks.clear()
        clock.advance(0.80)
        for _ in range(2):
            for _ in range(2):
                clock.advance(1.0 / 30.0)
                self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=True)), ex)
            for _ in range(2):
                clock.advance(1.0 / 30.0)
                self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=False)), ex)
        self.assertEqual(len(mouse.left_clicks), 1)
        self.assertEqual(len(mouse.double_clicks), 1)

    def test_02_pinch_hold_and_move_drags_and_releases_cleanly(self) -> None:
        """Holding a pinch and moving starts drag (left_down), moves with drag=True, and drops on release."""
        clock = _FakeClock()
        mouse = _MockMouseBackend(start_xy=(400, 400))
        ex = SystemExecutor(mouse_backend=mouse)
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)

        x = 0.45
        for _ in range(2):
            clock.advance(1.0 / 30.0)
            self._dispatch(ge.process_landmarks(make_hand(cx=x, cy=0.5)), ex)

        # Hold pinch for ~0.33s (10 frames) while moving right
        for _ in range(14):
            clock.advance(1.0 / 30.0)
            x += 0.008
            self._dispatch(ge.process_landmarks(make_hand(cx=x, cy=0.5, pinch_index=True)), ex)
        self.assertTrue(mouse.left_is_down, "Pinch+hold+move must hold left mouse button down")
        self.assertGreater(mouse.x, 500, "Dragging must move the cursor across the screen")
        self.assertTrue(any(d for _, _, d in mouse.moves), "Moves during drag must pass drag=True")

        # Release pinch -> drop!
        clock.advance(1.0 / 30.0)
        self._dispatch(ge.process_landmarks(make_hand(cx=x, cy=0.5, pinch_index=False)), ex)
        self.assertFalse(mouse.left_is_down, "Releasing pinch must release left mouse button")
        self.assertEqual(len(mouse.left_clicks), 0, "A drag must NOT fire an extra click on release")

    def test_03_thumb_middle_pinch_triggers_right_click(self) -> None:
        """Thumb + Middle finger pinch executes right-click, never left-click or double-click."""
        clock = _FakeClock()
        mouse = _MockMouseBackend(start_xy=(600, 500))
        ex = SystemExecutor(mouse_backend=mouse)
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)

        for _ in range(2):
            clock.advance(1.0 / 30.0)
            self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5)), ex)
        for _ in range(3):
            clock.advance(1.0 / 30.0)
            self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_middle=True)), ex)
        self.assertEqual(len(mouse.right_clicks), 1)
        self.assertEqual(len(mouse.left_clicks), 0)
        self.assertEqual(len(mouse.double_clicks), 0)

    def test_04_drag_never_leaves_mouse_button_stuck_on_hand_loss_or_stop(self) -> None:
        """If hand disappears (>200ms) or stop/close is called mid-drag, left mouse button is released."""
        clock = _FakeClock()
        mouse = _MockMouseBackend(start_xy=(400, 400))
        ex = SystemExecutor(mouse_backend=mouse)
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)

        # Enter drag
        for _ in range(10):
            clock.advance(1.0 / 30.0)
            self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=True)), ex)
        self.assertTrue(mouse.left_is_down)

        # Hand disappears for 250 ms (> 200ms grace) -> MUST auto-release left button!
        for _ in range(8):
            clock.advance(1.0 / 30.0)
            self._dispatch(ge.process_landmarks(None), ex)
        self.assertFalse(mouse.left_is_down, "Mouse button must NEVER stay stuck when hand disappears!")

        # Re-enter drag and call stop_operation() -> MUST release left button!
        for _ in range(10):
            clock.advance(1.0 / 30.0)
            self._dispatch(ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=True)), ex)
        self.assertTrue(mouse.left_is_down)
        ex.stop_operation()
        self.assertFalse(mouse.left_is_down, "stop_operation() must release held mouse button!")


class TestGesture3And4ScrollAndPalm(unittest.TestCase):
    """Step 2 — Gesture 3 (Scroll), Gesture 4 (Open Palm Pause/Resume) + Draw Mode / Both Hands preservation."""

    def test_01_two_finger_scroll_up_down_proportional_with_zero_cursor_move_or_click(self) -> None:
        """Two fingers up/down scroll smoothly proportionally with zero accidental cursor moves or clicks."""
        clock = _FakeClock()
        mouse = _MockMouseBackend(start_xy=(700, 500))
        ex = SystemExecutor(mouse_backend=mouse)
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)

        # Enter two-finger pose and move UP slowly, then fast
        y = 0.65
        for _ in range(3):
            clock.advance(1.0 / 30.0)
            res = ge.process_landmarks(make_hand(cx=0.5, cy=y, index_up=True, middle_up=True))
            self.assertIsNone(res.cursor_delta_px)
            self.assertNotIn(res.gesture_id, ("g_pinch_click", "g_right_click"))

        slow_up: list[int] = []
        for _ in range(8):
            clock.advance(1.0 / 30.0)
            y -= 0.006  # slow upward move
            res = ge.process_landmarks(make_hand(cx=0.5, cy=y, index_up=True, middle_up=True))
            if res.scroll_wheel_units:
                ex.scroll_smooth(res.scroll_wheel_units)
                slow_up.append(res.scroll_wheel_units)

        fast_up: list[int] = []
        for _ in range(6):
            clock.advance(1.0 / 30.0)
            y -= 0.020  # fast upward move
            res = ge.process_landmarks(make_hand(cx=0.5, cy=y, index_up=True, middle_up=True))
            if res.scroll_wheel_units:
                ex.scroll_smooth(res.scroll_wheel_units)
                fast_up.append(res.scroll_wheel_units)

        self.assertTrue(len(slow_up) > 0 and all(u > 0 for u in slow_up))
        self.assertTrue(len(fast_up) > 0 and all(u > 0 for u in fast_up))
        self.assertGreater(sum(fast_up) / len(fast_up), sum(slow_up) / len(slow_up))

        # Move DOWN -> negative scroll units
        down_units: list[int] = []
        for _ in range(8):
            clock.advance(1.0 / 30.0)
            y += 0.014
            res = ge.process_landmarks(make_hand(cx=0.5, cy=y, index_up=True, middle_up=True))
            if res.scroll_wheel_units:
                ex.scroll_smooth(res.scroll_wheel_units)
                down_units.append(res.scroll_wheel_units)
        self.assertTrue(len(down_units) > 0 and all(u < 0 for u in down_units))

        # Immediately pinching within 100ms of stopping scroll MUST NOT fire an accidental click!
        for _ in range(2):
            clock.advance(1.0 / 30.0)
            res_post = ge.process_landmarks(make_hand(cx=0.5, cy=y, pinch_index=True))
            self.assertFalse(res_post.discrete_trigger and res_post.gesture_id == "g_pinch_click")

        self.assertEqual(mouse.moves, [], "Two-finger scroll must NEVER move the cursor!")
        self.assertEqual(mouse.left_clicks, [], "Two-finger scroll must NEVER trigger accidental clicks!")

    def test_02_open_palm_holds_half_second_toggles_once_per_hold_and_ignores_waving(self) -> None:
        """Steady open palm shows progress ring and toggles ONCE at ~0.5s; waving never triggers."""
        clock = _FakeClock()
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)

        # 1) Waving an open palm side-to-side for 1.2s -> ZERO toggles!
        x = 0.35
        wave_triggers = 0
        for i in range(36):
            clock.advance(1.0 / 30.0)
            x += 0.015 if (i % 12 < 6) else -0.015
            res = ge.process_landmarks(
                make_hand(cx=x, cy=0.5, index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_open=True)
            )
            if res.gesture_id == "g_open_palm" and res.discrete_trigger:
                wave_triggers += 1
        self.assertEqual(wave_triggers, 0, "Waving an open hand must NEVER toggle pause/resume!")

        # 2) Steady open palm held for 2.0s -> shows progress ring and toggles STRICTLY ONCE at ~0.5s!
        progress_seen: list[float] = []
        toggles = 0
        toggle_time: float | None = None
        t0 = clock()
        for _ in range(60):
            clock.advance(1.0 / 30.0)
            res = ge.process_landmarks(
                make_hand(cx=0.5, cy=0.5, index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_open=True)
            )
            self.assertEqual(res.gesture_id, "g_open_palm")
            progress_seen.append(res.palm_hold_progress)
            if res.discrete_trigger:
                toggles += 1
                toggle_time = clock() - t0
        self.assertEqual(toggles, 1, "Holding open palm continuously must toggle STRICTLY ONCE per hold!")
        self.assertIsNotNone(toggle_time)
        assert toggle_time is not None
        self.assertGreaterEqual(toggle_time, 0.45)
        self.assertLessEqual(toggle_time, 0.70)
        self.assertTrue(any(0.1 < p < 0.9 for p in progress_seen), "Must expose smooth progress ring 0..1")

        # 3) Drop palm -> re-hold -> toggles a 2nd time cleanly!
        for _ in range(25):
            clock.advance(1.0 / 30.0)
            ge.process_landmarks(make_hand(cx=0.5, cy=0.5, index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_open=False))
        toggles2 = 0
        for _ in range(25):
            clock.advance(1.0 / 30.0)
            res = ge.process_landmarks(
                make_hand(cx=0.5, cy=0.5, index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_open=True)
            )
            if res.discrete_trigger:
                toggles2 += 1
        self.assertEqual(toggles2, 1, "Second distinct steady open palm hold must resume cleanly!")

    def test_03_paint_draw_mode_and_both_hands_vanish_preserved(self) -> None:
        """Both-hands invisibility toggle and MS Paint Draw Mode remain fully functional."""
        clock = _FakeClock()
        ge = GestureEngine(model_path="__no_model__", clock_fn=clock)

        # Both hands raised for 0.5s -> fires g_both_hands_vanish
        h_left = make_hand(cx=0.30, cy=0.5, index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        h_right = make_hand(cx=0.70, cy=0.5, index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        vanish_fired = False
        for _ in range(18):
            clock.advance(1.0 / 30.0)
            res = ge.process_landmarks(h_left, secondary_pts=h_right)
            self.assertEqual(res.gesture_id, "g_both_hands_vanish")
            if res.discrete_trigger:
                vanish_fired = True
        self.assertTrue(vanish_fired, "Both-hands invisibility gesture must remain working!")

        # Paint Draw Mode -> hover, pinch-to-draw (g_draw_pen), and 3-finger undo (g_draw_undo)
        ge.set_draw_mode(True)
        clock.advance(1.0 / 30.0)
        r_hov = ge.process_landmarks(make_hand(cx=0.5, cy=0.5))
        self.assertEqual(r_hov.gesture_id, "g_draw_hover")
        self.assertIsNotNone(r_hov.pointer_xy)

        for _ in range(4):
            clock.advance(1.0 / 30.0)
            r_pen = ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=True))
        self.assertEqual(r_pen.gesture_id, "g_draw_pen")

        # Release pen, then 3-finger hold for undo
        clock.advance(1.0 / 30.0)
        ge.process_landmarks(make_hand(cx=0.5, cy=0.5, pinch_index=False))
        undo_fired = False
        for _ in range(16):
            clock.advance(1.0 / 30.0)
            r_undo = ge.process_landmarks(make_hand(cx=0.5, cy=0.5, index_up=True, middle_up=True, ring_up=True, pinky_up=False))
            if r_undo.gesture_id == "g_draw_undo" and r_undo.discrete_trigger:
                undo_fired = True
        self.assertTrue(undo_fired, "Paint Draw Mode 3-finger undo must remain working!")


class TestStep3DecoupledFastTracking(unittest.TestCase):
    """Step 3 — Latest-frame dropping & cursor tracking decoupled from slow visual effects / UI."""

    def test_01_latest_frame_slot_drops_stale_frames(self) -> None:
        """Publishing multiple frames before consumer reads delivers ONLY the newest frame."""
        import numpy as np
        from gesturevoice.services.camera_worker import _LatestFrameSlot

        slot = _LatestFrameSlot()
        for idx in range(1, 6):
            slot.publish(np.full((4, 4, 3), idx, dtype=np.uint8), float(idx))
        seq, frame, ts = slot.wait_next(0, timeout=0.05)
        self.assertEqual(seq, 5)
        self.assertEqual(ts, 5.0)
        assert frame is not None
        self.assertEqual(int(frame[0, 0, 0]), 5)
        slot.close()

    def test_02_slow_visual_effects_do_not_delay_fast_cursor_tracking(self) -> None:
        """Even when visual effects take 100ms/frame (10 FPS), fast hand tracking stays <50ms delay & ~30 FPS."""
        import threading
        import time
        import numpy as np
        from gesturevoice.services.camera_worker import _LatestFrameSlot

        hand_slot = _LatestFrameSlot()
        fx_slot = _LatestFrameSlot()
        stop_ev = threading.Event()
        delays_ms: list[float] = []
        fx_frames = 0

        mouse = _MockMouseBackend(start_xy=(500, 500))
        ex = SystemExecutor(mouse_backend=mouse)
        ge = GestureEngine(model_path="__no_model__")

        def _fast_hand_worker() -> None:
            seq = 0
            step = 0
            while not stop_ev.is_set():
                seq, frm, cap_ts = hand_slot.wait_next(seq, timeout=0.02)
                if frm is None:
                    continue
                step += 1
                res = ge.process_landmarks(make_hand(cx=0.45 + step * 0.005, cy=0.5), frame_ts=cap_ts)
                if res.cursor_delta_px is not None:
                    ex.move_cursor_by_delta(*res.cursor_delta_px)
                delays_ms.append((time.perf_counter() - cap_ts) * 1000.0)

        def _slow_effects_worker() -> None:
            nonlocal fx_frames
            seq = 0
            while not stop_ev.is_set():
                seq, frm, _ts = fx_slot.wait_next(seq, timeout=0.02)
                if frm is None:
                    continue
                time.sleep(0.10)  # Simulate heavy 100ms AI background + virtual camera
                fx_frames += 1

        t_hand = threading.Thread(target=_fast_hand_worker, daemon=True)
        t_fx = threading.Thread(target=_slow_effects_worker, daemon=True)
        t_hand.start()
        t_fx.start()
        try:
            dummy = np.zeros((16, 16, 3), dtype=np.uint8)
            for _ in range(18):
                ts = time.perf_counter()
                hand_slot.publish(dummy, ts)
                fx_slot.publish(dummy, ts)
                time.sleep(1.0 / 30.0)
            time.sleep(0.05)
        finally:
            stop_ev.set()
            hand_slot.close()
            fx_slot.close()
            t_hand.join(timeout=1.0)
            t_fx.join(timeout=1.0)

        avg_delay = sum(delays_ms) / max(1, len(delays_ms))
        self.assertGreaterEqual(len(delays_ms), 14, f"Expected fast tracking on most frames, got {len(delays_ms)}")
        self.assertLess(fx_frames, len(delays_ms), "Slow effects thread should drop frames independently")
        self.assertLess(avg_delay, 50.0, f"Average cursor delay {avg_delay:.2f}ms exceeded 50ms target!")


class TestStep4UIAndSettingsAndPractice(unittest.TestCase):
    """Step 4 — Live guide cards, safe Developer page, persisted settings, helpful messages & practice screen."""

    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_01_guide_cards_show_tip_only_never_run_mouse_and_light_up_on_real_action(self) -> None:
        """Clicking a guide card opens its How-To tip and NEVER runs any OS mouse action; Done ✓ appears only after real action."""
        import tempfile
        from gesturevoice.services.gesture_engine import HandTrackingResult
        from gesturevoice.state import AppController
        from gesturevoice.ui.widgets.simulator_bar import SimulatorCard

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            ctrl = AppController(settings_path=cfg)
            mouse = _MockMouseBackend(start_xy=(500, 500))
            ctrl.executor = SystemExecutor(mouse_backend=mouse)
            panel = SimulatorCard(ctrl)
            try:
                # Clicking every guide card shows a How-To tip and causes ZERO mouse moves/clicks/scrolls!
                for key, card in panel.guide_cards.items():
                    card.clicked.emit(key)
                    self.assertIn("How to:", panel.tip_title_lbl.text())
                self.assertEqual(mouse.moves, [])
                self.assertEqual(mouse.left_clicks, [])
                self.assertEqual(mouse.scrolls, [])

                # Camera sees pinch (not yet executed) -> lights up 'Detected', NOT 'Done ✓'
                seen_only = HandTrackingResult(hand_present=True, gesture_id="g_pinch_click", confidence=0.95)
                ctrl.hand_tracked.emit(seen_only)
                self.assertEqual(panel.guide_cards["g_pinch_click"].badge_lbl.text(), "Detected")

                # Real action executes -> card shows 'Done ✓'
                ctrl.gesture_action_executed.emit("g_pinch_click", "Left mouse click executed")
                self.assertEqual(panel.guide_cards["g_pinch_click"].badge_lbl.text(), "Done ✓")

                # Helpful status messages: Too dark, Paused
                ctrl.hand_tracked.emit(HandTrackingResult(hand_present=False, frame_too_dark=True))
                self.assertIn("Too dark", panel.status_hint_lbl.text())
                ctrl.set_gesture_paused(True, source="Test")
                self.assertIn("Paused - hold open palm to resume", panel.status_hint_lbl.text())
                self.assertIn("PAUSED", panel.active_state_pill.text())
                ctrl.set_gesture_paused(False, source="Test")
                self.assertEqual(panel.active_state_pill.text(), "ACTIVE")
            finally:
                panel.close()
                ctrl.shutdown()
                self.app.processEvents()

    def test_02_developer_simulator_never_moves_or_clicks_real_mouse(self) -> None:
        """All buttons on the hidden Developer page run simulate_only=True and NEVER execute real mouse actions."""
        import tempfile
        from gesturevoice.state import AppController
        from gesturevoice.ui.views.developer_view import DeveloperSimulatorView

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            ctrl = AppController(settings_path=cfg)
            mouse = _MockMouseBackend(start_xy=(500, 500))
            ctrl.executor = SystemExecutor(mouse_backend=mouse)
            dev = DeveloperSimulatorView(ctrl)
            try:
                for btn in dev.sim_gesture_buttons:
                    btn.click()
                self.assertEqual(mouse.moves, [])
                self.assertEqual(mouse.left_clicks, [])
                self.assertEqual(mouse.double_clicks, [])
                self.assertEqual(mouse.right_clicks, [])
                self.assertEqual(mouse.scrolls, [])
            finally:
                dev.close()
                ctrl.shutdown()
                self.app.processEvents()

    def test_03_new_hand_settings_apply_live_and_survive_restart(self) -> None:
        """Cursor Speed, Precision, Pinch Sensitivity, and Scroll Speed save and reload cleanly."""
        import tempfile
        from gesturevoice.state import AppController
        from gesturevoice.ui.views.settings_view import SettingsView

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            c1 = AppController(settings_path=cfg)
            ui = SettingsView(c1)
            try:
                ui.cursor_speed_slider.setValue(85)
                ui.cursor_precision_slider.setValue(72)
                ui.pinch_sens_slider.setValue(55)
                ui.scroll_speed_slider.setValue(80)
                self.assertEqual(c1.settings.cursor_speed, 85)
                self.assertEqual(c1.settings.cursor_precision, 72)
                self.assertEqual(c1.settings.pinch_sensitivity, 55)
                self.assertEqual(c1.settings.scroll_speed, 80)
            finally:
                ui.close()
                c1.shutdown()

            # Reload from disk in fresh controller
            c2 = AppController(settings_path=cfg)
            try:
                self.assertEqual(c2.settings.cursor_speed, 85)
                self.assertEqual(c2.settings.cursor_precision, 72)
                self.assertEqual(c2.settings.pinch_sensitivity, 55)
                self.assertEqual(c2.settings.scroll_speed, 80)
            finally:
                c2.shutdown()
                self.app.processEvents()

    def test_04_practice_dialog_measures_speed_missed_and_accidental_clicks(self) -> None:
        """Practice screen tracks 40-px hits, missed clicks, scroll phase, and accidental clicks."""
        import tempfile
        from PySide6.QtCore import QPointF
        from gesturevoice.state import AppController
        from gesturevoice.ui.practice_dialog import GesturePracticeDialog, _TARGET_POSITIONS

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            ctrl = AppController(settings_path=cfg)
            dlg = GesturePracticeDialog(ctrl)
            dlg.resize(580, 460)
            try:
                # 1 missed click far from target
                dlg.arena.record_external_click(QPointF(5.0, 5.0))
                self.assertEqual(dlg.arena.missed_clicks, 1)

                # Hit all 7 targets dead-center with measurable reaction delay
                import time as _time
                for _ in range(len(_TARGET_POSITIONS)):
                    _time.sleep(0.005)
                    c = dlg.arena.target_rect().center()
                    dlg.arena.record_external_click(c)
                self.assertEqual(dlg.arena.hits, len(_TARGET_POSITIONS))
                self.assertEqual(dlg.arena.phase, "scroll")
                self.assertGreater(dlg.arena.avg_speed_ms, 0.0)

                # Click during scroll drill counts as accidental click
                dlg.arena.record_external_click(QPointF(200.0, 150.0))
                self.assertEqual(dlg.arena.accidental_clicks, 1)

                # 3 scroll events finish practice
                for _ in range(3):
                    dlg.arena.record_scroll_step()
                self.assertEqual(dlg.arena.phase, "done")
            finally:
                dlg.close()
                ctrl.shutdown()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
