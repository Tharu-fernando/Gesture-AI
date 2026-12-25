"""Non-blocking OpenCV webcam with decoupled Fast Hand Tracking + Visual Effects + Virtual Camera.

Architecture (low-latency cursor tracking):
- Capture thread (`CameraWorker.run`): grabs frames from the webcam and publishes the latest RGB
  frame into two single-slot mailboxes (`_hand_slot`, `_fx_slot`), always dropping stale frames.
- Fast Hand Tracking thread (`_hand_loop`): consumes ONLY the newest frame, runs `GestureEngine`,
  and dispatches cursor/click/drag/scroll directly via `fast_hand_action_cb` WITHOUT waiting on
  the PySide6 UI thread, visual effects, or Virtual Camera.
- Effects / Preview / Virtual Cam thread (`_effects_loop`): independently processes Invisibility,
  Auto Framing, AI Background Replacement, OBS Virtual Camera, and UI preview QImages.
"""

from __future__ import annotations

import ctypes
import logging
import platform
import queue
import threading
import time
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from gesturevoice.services.auto_framing_engine import AutoFramingEngine, AutoFramingStatus
from gesturevoice.services.background_engine import BackgroundReplacementEngine, BackgroundStatus
from gesturevoice.services.gesture_engine import GestureEngine, HandTrackingResult
from gesturevoice.services.invisibility_engine import InvisibilityEngine, InvisibilityStatus
from gesturevoice.services.virtual_camera import OBSVirtualCamOutput, VirtualCamStatus, is_obs_virtualcam_installed

logger = logging.getLogger(__name__)


def _boost_thread_priority() -> None:
    if platform.system() != "Windows":
        return
    try:
        ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), 1)
    except Exception:
        pass


class _LatestFrameSlot:
    """Single-slot thread-safe latest-frame mailbox: always delivers the newest frame and drops old ones."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq: int = 0
        self._frame: np.ndarray | None = None
        self._ts: float = 0.0
        self._closed: bool = False

    def publish(self, frame: np.ndarray, capture_ts: float) -> None:
        with self._cond:
            self._frame = frame
            self._ts = capture_ts
            self._seq += 1
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 0.05) -> tuple[int, np.ndarray | None, float]:
        with self._cond:
            if not self._closed and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            if self._closed or self._seq == last_seq:
                return last_seq, None, 0.0
            return self._seq, self._frame, self._ts

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._frame = None
            self._cond.notify_all()


class CameraWorker(QThread):
    """Captures live frames from OpenCV with a dedicated low-latency hand tracking thread
    decoupled from UI rendering, visual effects, and Virtual Camera streaming."""

    frame_ready = Signal(QImage, float, str)  # (local_preview_frame, fps, "WxH")
    clean_frame_ready = Signal(QImage)        # un-mirrored clean broadcast frame for Clean Stream Pop-Out
    hand_updated = Signal(object)             # HandTrackingResult
    invisibility_updated = Signal(object)     # InvisibilityStatus
    background_updated = Signal(object)       # BackgroundStatus
    auto_framing_updated = Signal(object)     # AutoFramingStatus
    virtual_cam_status = Signal(bool, str)    # (active, status_message)
    virtual_cam_telemetry = Signal(object)    # VirtualCamStatus (state/fps/res/drops/error)
    hand_tracker_status = Signal(str, bool, str)  # (engine_name, is_fallback, error_reason)
    status_changed = Signal(str, bool)        # (status_message, is_live)

    def __init__(
        self,
        camera_index: int = 0,
        mirror: bool = True,
        gesture_enabled: bool = True,
        sensitivity: int = 75,
        smoothing: int = 60,
        cursor_speed: int = 65,
        cursor_precision: int = 60,
        pinch_sensitivity: int = 65,
        scroll_speed: int = 60,
        screen_size: tuple[int, int] = (1920, 1080),
        model_path: str | None = None,
        small_hand_boost: bool = True,
        draw_mode: bool = False,
        initial_background=None,
        fast_hand_action_cb: Callable[[HandTrackingResult], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._mirror = mirror
        self._gesture_enabled = gesture_enabled
        self._running = False
        self._pending_model_path: str | None = None
        self._pending_retry_hand: bool = False
        self._pending_bg_capture: float | None = None
        self._pending_invisible: bool | None = None
        self._pending_vcam: bool | None = None
        self._pending_flip_bg: bool = False
        self._pending_bg_cmds: queue.Queue[dict] = queue.Queue()
        self._pending_af_cmds: queue.Queue[dict] = queue.Queue()
        self._preview_active: bool = True
        self._clean_preview_active: bool = False
        self._fast_hand_action_cb = fast_hand_action_cb
        self._backend_label: str = ""

        # Decoupled single-slot mailboxes (always drop stale frames)
        self._hand_slot = _LatestFrameSlot()
        self._fx_slot = _LatestFrameSlot()
        self._hand_thread: threading.Thread | None = None
        self._fx_thread: threading.Thread | None = None

        # Live tracking performance metrics
        self._tracking_fps: float = 0.0
        self._avg_cursor_delay_ms: float = 0.0

        self.engine = GestureEngine(model_path=model_path)
        self.engine.set_screen_size(screen_size[0], screen_size[1])
        self.engine.update_hand_tuning(
            cursor_speed=cursor_speed,
            cursor_precision=cursor_precision,
            pinch_sensitivity=pinch_sensitivity,
            scroll_speed=scroll_speed,
            sensitivity=sensitivity,
            smoothing=smoothing,
        )
        self.engine.set_small_hand_boost(small_hand_boost)
        self.engine.set_draw_mode(draw_mode)
        self.invisibility = InvisibilityEngine()
        if initial_background is not None:
            self.invisibility.set_background(initial_background)
        # Share the single MediaPipe Selfie Segmenter instance with AI Background Replacement
        # (uses strict fail-closed wrapper so segmentation failure never exposes the real room)
        self.bg_engine = BackgroundReplacementEngine(
            segment_fn=self.invisibility.segment_person_mask_strict,
            segmenter_ready_fn=lambda: self.invisibility.segmenter_ready,
        )
        self.auto_framing = AutoFramingEngine()
        self.virtual_cam = OBSVirtualCamOutput()

    @property
    def tracking_fps(self) -> float:
        return self._tracking_fps

    @property
    def avg_cursor_delay_ms(self) -> float:
        return self._avg_cursor_delay_ms

    def set_mirror(self, mirror: bool) -> None:
        self._mirror = bool(mirror)

    def set_preview_active(self, active: bool, clean_popout_active: bool | None = None) -> None:
        self._preview_active = bool(active)
        if clean_popout_active is not None:
            self._clean_preview_active = bool(clean_popout_active)

    def set_gesture_enabled(self, enabled: bool) -> None:
        self._gesture_enabled = enabled

    def set_tuning(self, sensitivity: int, smoothing: int) -> None:
        self.engine.update_tuning(sensitivity, smoothing)

    def set_hand_tuning(
        self,
        *,
        cursor_speed: int | None = None,
        cursor_precision: int | None = None,
        pinch_sensitivity: int | None = None,
        scroll_speed: int | None = None,
        sensitivity: int | None = None,
        smoothing: int | None = None,
    ) -> None:
        self.engine.update_hand_tuning(
            cursor_speed=cursor_speed,
            cursor_precision=cursor_precision,
            pinch_sensitivity=pinch_sensitivity,
            scroll_speed=scroll_speed,
            sensitivity=sensitivity,
            smoothing=smoothing,
        )

    def set_small_hand_boost(self, enabled: bool) -> None:
        self.engine.set_small_hand_boost(enabled)

    def set_draw_mode(self, enabled: bool) -> None:
        self.engine.set_draw_mode(enabled)

    def request_model_reload(self, model_path: str) -> None:
        self._pending_model_path = model_path

    def request_retry_hand_tracker(self) -> None:
        """Schedule a clean MediaPipe HandLandmarker reload on the hand-tracking thread."""
        self._pending_retry_hand = True

    def request_background_capture(self, countdown_s: float = 3.0) -> None:
        """Schedule a clean empty-room background capture on the effects thread."""
        self._pending_bg_capture = countdown_s

    def set_invisible(self, enabled: bool) -> None:
        self._pending_invisible = bool(enabled)

    def set_virtual_cam_enabled(self, enabled: bool) -> None:
        self._pending_vcam = bool(enabled)

    def configure_background(self, config: dict) -> None:
        """Queue an AI Background Replacement command to execute safely on the effects thread."""
        self._pending_bg_cmds.put(dict(config))

    def _apply_pending_bg_commands(self) -> None:
        while True:
            try:
                cmd = self._pending_bg_cmds.get_nowait()
            except queue.Empty:
                break
            action = str(cmd.get("action", "set_mode"))
            if action == "reset":
                st = self.bg_engine.reset()
            elif action == "video_pause":
                st = self.bg_engine.set_video_paused(bool(cmd.get("paused", True)))
            elif action == "video_toggle_pause":
                st = self.bg_engine.toggle_video_paused()
            elif action == "set_relight":
                st = self.bg_engine.set_relight(
                    enabled=cmd.get("enabled"),
                    strength=cmd.get("strength"),
                )
            elif action == "set_advanced":
                st = self.bg_engine.set_advanced_options(
                    match_soften=cmd.get("match_soften"),
                    match_noise=cmd.get("match_noise"),
                    edge_refine=cmd.get("edge_refine"),
                    decontaminate=cmd.get("decontaminate"),
                    auto_quality_scaling=cmd.get("auto_quality_scaling"),
                )
            else:
                mode = str(cmd.get("mode", "none"))
                if mode == "none":
                    st = self.bg_engine.reset()
                elif mode == "blur":
                    st = self.bg_engine.set_blur(cmd.get("blur_strength", "medium"))
                elif mode == "image":
                    st = self.bg_engine.set_image_background(cmd.get("source_path", ""))
                elif mode == "video":
                    st = self.bg_engine.set_video_background(cmd.get("source_path", ""))
                elif mode == "remove":
                    st = self.bg_engine.set_remove_background(cmd.get("remove_bg_color"))
                else:
                    st = self.bg_engine.status()
            self.background_updated.emit(st)

    def configure_auto_framing(self, config: dict) -> None:
        """Queue an AI Auto Framing config update to execute safely on the effects thread."""
        self._pending_af_cmds.put(dict(config))

    def _apply_pending_af_commands(self) -> None:
        while True:
            try:
                cmd = self._pending_af_cmds.get_nowait()
            except queue.Empty:
                break
            if "enabled" in cmd:
                self.auto_framing.set_enabled(bool(cmd["enabled"]))
            if "mode" in cmd:
                self.auto_framing.set_mode(cmd["mode"])
            if "face_centering" in cmd:
                self.auto_framing.set_face_centering(bool(cmd["face_centering"]))
            if "max_zoom" in cmd:
                self.auto_framing.set_max_zoom(float(cmd["max_zoom"]))
            if cmd.get("reset"):
                self.auto_framing.reset()
            self.auto_framing_updated.emit(self.auto_framing.status())

    @staticmethod
    def _detect_sleep_wake_jump(prev_wall_ts: float, now_wall_ts: float, threshold_s: float = 5.0) -> bool:
        """Return True when wall-clock jumps forward unexpectedly (Windows sleep/hibernate wake)."""
        return (now_wall_ts - prev_wall_ts) >= threshold_s

    def begin_stop(self) -> None:
        """Non-blocking signal to stop capture and wake waiting worker slots immediately."""
        self._running = False
        self._hand_slot.close()
        self._fx_slot.close()

    def stop_capture(self, timeout_ms: int = 1800) -> None:
        self.begin_stop()
        if self.isRunning():
            self.wait(max(300, int(timeout_ms)))
        deadline = time.perf_counter() + 0.7
        for thr in (self._hand_thread, self._fx_thread):
            if thr is not None and thr.is_alive():
                rem = max(0.05, deadline - time.perf_counter())
                thr.join(timeout=rem)
        self.engine.close()
        self.auto_framing.close()
        self.bg_engine.close()
        self.invisibility.close()
        self.virtual_cam.stop()

    def _open_camera(self) -> tuple[cv2.VideoCapture | None, str]:
        """Open the laptop webcam, preferring Media Foundation (30 FPS HD on Windows UVC webcams)."""
        is_windows = platform.system() == "Windows"
        backends = (
            [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("AUTO", cv2.CAP_ANY)]
            if is_windows
            else [("AUTO", cv2.CAP_ANY)]
        )

        for label, backend in backends:
            cap = cv2.VideoCapture(self._camera_index, backend)
            if cap is not None and cap.isOpened():
                # MJPG enables full 30 FPS at 1280x720 on USB2.0 HD laptop webcams
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                for _ in range(8):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        return cap, label
                    time.sleep(0.03)
            if cap is not None:
                cap.release()
        return None, ""

    # ------------------------------------------------------------------
    # Dedicated Fast Hand-Tracking Thread (decoupled from UI & effects!)
    # ------------------------------------------------------------------

    def _hand_loop(self) -> None:
        _boost_thread_priority()
        last_seq = 0
        tracked_frames = 0
        fps_ts = time.perf_counter()
        delay_ema_ms = 0.0

        # Report actual tracker backend immediately (never wait for first frame!)
        self.hand_tracker_status.emit(
            self.engine.engine_name,
            self.engine.is_fallback,
            self.engine.last_error,
        )

        while self._running:
            if self._pending_retry_hand:
                self._pending_retry_hand = False
                self.engine.retry_mediapipe()
                self.hand_tracker_status.emit(
                    self.engine.engine_name,
                    self.engine.is_fallback,
                    self.engine.last_error,
                )
                if self._backend_label:
                    self.status_changed.emit(
                        f"Camera #{self._camera_index} Live ({self._backend_label} • {self.engine.engine_name})",
                        True,
                    )

            if self._pending_model_path is not None:
                new_path = self._pending_model_path
                self._pending_model_path = None
                self.engine.load_model(new_path)
                self.hand_tracker_status.emit(
                    self.engine.engine_name,
                    self.engine.is_fallback,
                    self.engine.last_error,
                )
                if self._backend_label:
                    self.status_changed.emit(
                        f"Camera #{self._camera_index} Live ({self._backend_label} • {self.engine.engine_name})",
                        True,
                    )

            seq, raw_rgb, cap_ts = self._hand_slot.wait_next(last_seq, timeout=0.05)
            if raw_rgb is None:
                continue
            last_seq = seq

            if self._gesture_enabled:
                try:
                    hand_result = self.engine.process_frame(raw_rgb)
                    hand_result.frame_ts = cap_ts
                except Exception as exc:
                    logger.warning("Hand tracking frame error (skipping frame): %s", exc)
                    hand_result = HandTrackingResult(engine_name=self.engine.engine_name, frame_ts=cap_ts)
            else:
                hand_result = HandTrackingResult(engine_name=self.engine.engine_name, frame_ts=cap_ts)

            # Direct low-latency OS cursor/click/drag/scroll dispatch (bypasses PySide6 UI thread!)
            if self._fast_hand_action_cb is not None:
                try:
                    self._fast_hand_action_cb(hand_result)
                except Exception as exc:
                    logger.warning("Fast hand action callback failed: %s", exc)

            now = time.perf_counter()
            delay_ms = (now - cap_ts) * 1000.0
            delay_ema_ms = delay_ms if delay_ema_ms <= 0.0 else (0.8 * delay_ema_ms + 0.2 * delay_ms)
            self._avg_cursor_delay_ms = delay_ema_ms

            tracked_frames += 1
            if now - fps_ts >= 0.5:
                self._tracking_fps = tracked_frames / (now - fps_ts)
                tracked_frames = 0
                fps_ts = now

            # Emit asynchronously to UI thread for skeleton overlay & live guide cards
            self.hand_updated.emit(hand_result)

    # ------------------------------------------------------------------
    # Independent Visual Effects, Virtual Camera & UI Preview Thread
    # ------------------------------------------------------------------

    def _process_pending_effects_commands(self) -> None:
        self._apply_pending_bg_commands()
        self._apply_pending_af_commands()

        if self._pending_vcam is not None:
            want = self._pending_vcam
            self._pending_vcam = None
            if want:
                self.virtual_cam_telemetry.emit(
                    VirtualCamStatus(
                        state="starting",
                        active=False,
                        backend_available=is_obs_virtualcam_installed(),
                        message="Virtual Cam: STARTING",
                    )
                )
                ok_v, msg_v = self.virtual_cam.start(1280, 720, 30, require_driver=True, threaded=True)
                self.virtual_cam_status.emit(ok_v, msg_v)
                self.virtual_cam_telemetry.emit(self.virtual_cam.status())
            else:
                self.virtual_cam.stop()
                self.virtual_cam_status.emit(False, "Virtual Cam: OFF")
                self.virtual_cam_telemetry.emit(self.virtual_cam.status())

        if self._pending_flip_bg:
            self._pending_flip_bg = False
            self.invisibility.flip_background_horizontal()

        if self._pending_invisible is not None:
            self.invisibility.set_enabled(self._pending_invisible)
            self._pending_invisible = None

    def _effects_loop(self) -> None:
        last_seq = 0
        frame_count = 0
        fps = 0.0
        last_fps_time = time.perf_counter()

        while self._running:
            self._process_pending_effects_commands()
            seq, raw_rgb, _cap_ts = self._fx_slot.wait_next(last_seq, timeout=0.04)
            if raw_rgb is None:
                continue
            last_seq = seq

            # Start the 3-second empty-room countdown ONLY once real webcam frames are flowing
            if self._pending_bg_capture is not None:
                cd = self._pending_bg_capture
                self._pending_bg_capture = None
                self.invisibility.start_background_capture(cd)

            # Gate heavy video effects when ALL visual consumers are hidden/inactive
            # (keeps Virtual Camera, Clean Stream Pop-Out, and BG Capture 100% live!)
            need_video_pipeline = (
                self._preview_active
                or self._clean_preview_active
                or self.virtual_cam.active
                or (self.invisibility._capture_start_ts is not None)
            )
            if not need_video_pipeline:
                continue

            has_active_ai_bg = self.bg_engine.mode != "none"
            capturing_empty_bg = self.invisibility._capture_start_ts is not None

            # When an AI Background (Image / Video / Remove / Blur) is active and we are NOT
            # capturing an empty room, keep the active background consistent whether Invisible Mode
            # is ON or OFF: advance only the smooth 0.6s invisibility fade alpha and let bg_engine
            # fade the person smoothly into the exact same chosen background (never revealing the real room).
            if has_active_ai_bg and not capturing_empty_bg:
                display_rgb = raw_rgb
                try:
                    inv_status = self.invisibility.step_alpha_only()
                except Exception as exc:
                    logger.warning("Invisibility timer step error: %s", exc)
                    inv_status = InvisibilityStatus()
                self.invisibility_updated.emit(inv_status)

                # Apply AI Auto Framing to the person BEFORE final AI Background Replacement
                # Zero processing time when Auto Framing is OFF and already at 1.00x!
                if self.auto_framing.enabled or self.auto_framing._cur_zoom > 1.005:
                    try:
                        display_rgb, af_status = self.auto_framing.apply(display_rgb, detect_rgb=raw_rgb)
                        self.auto_framing_updated.emit(af_status)
                    except Exception as exc:
                        logger.warning("AI Auto Framing error (continuing without crop): %s", exc)

                try:
                    empty_room_ref = self.invisibility.get_background() if (self.bg_engine.mode == "blur" and inv_status.alpha > 0.005) else None
                    display_rgb, bg_status = self.bg_engine.apply(
                        display_rgb,
                        invisible_alpha=inv_status.alpha,
                        empty_room_rgb=empty_room_ref,
                    )
                    self.background_updated.emit(bg_status)
                except Exception as exc:
                    logger.warning("AI Background processing error (fail-closed privacy): %s", exc)
                    display_rgb = self.bg_engine.fail_closed_frame(display_rgb.shape, display_rgb)
                    self.background_updated.emit(self.bg_engine.status())
            else:
                # Classic Empty-Room Invisibility Cloak OR active 3s Empty-Room Capture
                try:
                    display_rgb, inv_status = self.invisibility.apply(raw_rgb)
                except Exception as exc:
                    logger.warning("Invisibility apply error: %s", exc)
                    display_rgb = raw_rgb
                    inv_status = InvisibilityStatus()
                self.invisibility_updated.emit(inv_status)

                if not inv_status.capturing_bg:
                    if self.auto_framing.enabled or self.auto_framing._cur_zoom > 1.005:
                        try:
                            display_rgb, af_status = self.auto_framing.apply(display_rgb, detect_rgb=raw_rgb)
                            self.auto_framing_updated.emit(af_status)
                        except Exception as exc:
                            logger.warning("AI Auto Framing error (continuing without crop): %s", exc)
                elif has_active_ai_bg:
                    self.background_updated.emit(self.bg_engine.status(yielded_to_invisibility=True))

            # Stream clean display frame (ZERO HUD!) to OBS Virtual Camera
            if self.virtual_cam.active:
                try:
                    self.virtual_cam.submit_rgb(display_rgb)
                except Exception as exc:
                    self.virtual_cam.stop()
                    self.virtual_cam_status.emit(False, f"Virtual Cam: ERROR — {exc}")
                    self.virtual_cam_telemetry.emit(
                        VirtualCamStatus(
                            state="error",
                            active=False,
                            backend_available=is_obs_virtualcam_installed(),
                            message=f"Virtual Cam: ERROR — {exc}",
                            error=str(exc),
                        )
                    )
            elif self.virtual_cam.state == "error":
                st_v = self.virtual_cam.status()
                self.virtual_cam_status.emit(False, st_v.message)
                self.virtual_cam_telemetry.emit(st_v)
                self.virtual_cam.stop()

            frame_count += 1
            now = time.perf_counter()
            elapsed = now - last_fps_time
            if elapsed >= 0.5:
                fps = frame_count / elapsed
                frame_count = 0
                last_fps_time = now
                if self.virtual_cam.active:
                    self.virtual_cam_telemetry.emit(self.virtual_cam.status())

            if self._clean_preview_active or self._preview_active:
                h, w, ch = display_rgb.shape
                if self._clean_preview_active:
                    # Clean Stream Pop-Out gets exact un-mirrored broadcast frame (matches Virtual Cam)
                    clean_qimg = QImage(display_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                    self.clean_frame_ready.emit(clean_qimg)
                if self._preview_active:
                    # Local UI preview honours mirror_camera so user self-view & hand skeleton align
                    preview_rgb = cv2.flip(display_rgb, 1) if self._mirror else display_rgb
                    qt_img = QImage(preview_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                    self.frame_ready.emit(qt_img, fps, f"{w}×{h}")

    # ------------------------------------------------------------------
    # Camera Capture Loop (always grabs newest frame & publishes immediately)
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._running = True
        self._hand_slot = _LatestFrameSlot()
        self._fx_slot = _LatestFrameSlot()
        _boost_thread_priority()
        self.status_changed.emit(f"Connecting to Laptop Camera #{self._camera_index}...", False)

        self._hand_thread = threading.Thread(target=self._hand_loop, name="FastHandTracker", daemon=True)
        self._fx_thread = threading.Thread(target=self._effects_loop, name="CameraEffects", daemon=True)
        self._hand_thread.start()
        self._fx_thread.start()

        cap: cv2.VideoCapture | None = None
        reconnect_attempts = 0
        consecutive_failures = 0
        last_wall_ts = time.time()

        try:
            while self._running:
                now_wall_ts = time.time()
                if cap is not None and self._detect_sleep_wake_jump(last_wall_ts, now_wall_ts):
                    logger.info("System sleep/wake detected — reconnecting Camera #%d cleanly.", self._camera_index)
                    self.status_changed.emit(f"Reconnecting Camera #{self._camera_index} after sleep/wake...", False)
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    consecutive_failures = 0
                last_wall_ts = now_wall_ts
                if cap is None:
                    cap, backend_label = self._open_camera()
                    if cap is None:
                        reconnect_attempts += 1
                        if self._pending_bg_capture is not None:
                            self._pending_bg_capture = None
                            self.invisibility_updated.emit(
                                self.invisibility.cancel_background_capture(
                                    f"Camera #{self._camera_index} unavailable — cannot capture background."
                                )
                            )
                        if reconnect_attempts == 1:
                            self.status_changed.emit(
                                f"Camera #{self._camera_index} unavailable or in use (switch Discord to 'OBS Virtual Camera')",
                                False,
                            )
                        deadline = time.perf_counter() + min(5.0, 1.5 + reconnect_attempts * 0.6)
                        while self._running and time.perf_counter() < deadline:
                            time.sleep(0.1)
                        continue
                    self._backend_label = backend_label
                    reconnect_attempts = 0
                    consecutive_failures = 0
                    self.status_changed.emit(
                        f"Camera #{self._camera_index} Live ({backend_label} • {self.engine.engine_name})", True
                    )

                ok, frame = cap.read()
                cap_ts = time.perf_counter()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= 20:
                        self.status_changed.emit(f"Reconnecting Camera #{self._camera_index}...", False)
                        if self.invisibility._capture_start_ts is not None:
                            self.invisibility_updated.emit(
                                self.invisibility.cancel_background_capture(
                                    f"Camera #{self._camera_index} disconnected during background capture."
                                )
                            )
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                        consecutive_failures = 0
                        time.sleep(0.3)
                    else:
                        time.sleep(0.025)
                    continue
                consecutive_failures = 0

                raw_unmirrored_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Hand tracking gets mirrored view when mirror=True so cursor matches user movement;
                # Visual effects + Virtual Camera always run un-mirrored so person & BG image text
                # appear the right way round to other people on Zoom/Discord/Meet/Teams.
                hand_rgb = cv2.flip(raw_unmirrored_rgb, 1) if self._mirror else raw_unmirrored_rgb
                self._hand_slot.publish(hand_rgb, cap_ts)
                self._fx_slot.publish(raw_unmirrored_rgb, cap_ts)
        finally:
            self._running = False
            self._hand_slot.close()
            self._fx_slot.close()
            if self._hand_thread is not None and self._hand_thread.is_alive():
                self._hand_thread.join(timeout=1.2)
            if self._fx_thread is not None and self._fx_thread.is_alive():
                self._fx_thread.join(timeout=1.2)
            if cap is not None:
                cap.release()
            self.engine.close()
            self.auto_framing.close()
            self.bg_engine.close()
            self.invisibility.close()
            self.virtual_cam.stop()
            self.virtual_cam_status.emit(False, "Virtual Cam: OFF")
            self.virtual_cam_telemetry.emit(self.virtual_cam.status())
            self.status_changed.emit("Camera Off", False)
