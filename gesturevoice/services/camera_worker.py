"""Non-blocking OpenCV webcam + live Hand Gesture Recognition + Option A Invisibility worker."""

from __future__ import annotations

import platform
import time

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from gesturevoice.services.gesture_engine import GestureEngine, HandTrackingResult
from gesturevoice.services.invisibility_engine import InvisibilityEngine, InvisibilityStatus
from gesturevoice.services.virtual_camera import OBSVirtualCamOutput


class CameraWorker(QThread):
    """Captures live frames from OpenCV, runs GestureEngine on raw frames, applies InvisibilityEngine,
    and optionally streams clean frames to OBS Virtual Camera for Discord / Zoom / Meet."""

    frame_ready = Signal(QImage, float, str)  # (frame, fps, "WxH")
    hand_updated = Signal(object)             # HandTrackingResult
    invisibility_updated = Signal(object)     # InvisibilityStatus
    virtual_cam_status = Signal(bool, str)    # (active, status_message)
    status_changed = Signal(str, bool)        # (status_message, is_live)

    def __init__(
        self,
        camera_index: int = 0,
        mirror: bool = True,
        gesture_enabled: bool = True,
        sensitivity: int = 75,
        smoothing: int = 60,
        model_path: str | None = None,
        small_hand_boost: bool = True,
        draw_mode: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._mirror = mirror
        self._gesture_enabled = gesture_enabled
        self._running = False
        self._pending_model_path: str | None = None
        self._pending_bg_capture: float | None = None
        self._pending_invisible: bool | None = None
        self._pending_vcam: bool | None = None

        self.engine = GestureEngine(model_path=model_path)
        self.engine.update_tuning(sensitivity, smoothing)
        self.engine.set_small_hand_boost(small_hand_boost)
        self.engine.set_draw_mode(draw_mode)
        self.invisibility = InvisibilityEngine()
        self.virtual_cam = OBSVirtualCamOutput()

    def set_mirror(self, mirror: bool) -> None:
        self._mirror = mirror

    def set_gesture_enabled(self, enabled: bool) -> None:
        self._gesture_enabled = enabled

    def set_tuning(self, sensitivity: int, smoothing: int) -> None:
        self.engine.update_tuning(sensitivity, smoothing)

    def set_small_hand_boost(self, enabled: bool) -> None:
        self.engine.set_small_hand_boost(enabled)

    def set_draw_mode(self, enabled: bool) -> None:
        self.engine.set_draw_mode(enabled)

    def request_model_reload(self, model_path: str) -> None:
        self._pending_model_path = model_path

    def request_background_capture(self, countdown_s: float = 3.0) -> None:
        """Schedule a clean empty-room background capture on the camera thread."""
        self._pending_bg_capture = countdown_s

    def set_invisible(self, enabled: bool) -> None:
        self._pending_invisible = bool(enabled)

    def set_virtual_cam_enabled(self, enabled: bool) -> None:
        self._pending_vcam = bool(enabled)

    def stop_capture(self) -> None:
        self._running = False
        if self.isRunning():
            self.wait(1800)
        self.engine.close()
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

    def run(self) -> None:
        self._running = True
        self.status_changed.emit(f"Connecting to Laptop Camera #{self._camera_index}...", False)

        cap, backend_label = self._open_camera()
        if cap is None:
            self.status_changed.emit(
                f"Camera #{self._camera_index} unavailable or in use by another app (switch Discord to 'OBS Virtual Camera')",
                False,
            )
            self._running = False
            return

        self.status_changed.emit(
            f"Camera #{self._camera_index} Live ({backend_label} • {self.engine.engine_name})", True
        )

        frame_count = 0
        fps = 0.0
        last_fps_time = time.perf_counter()
        consecutive_failures = 0

        try:
            while self._running:
                if self._pending_model_path is not None:
                    new_path = self._pending_model_path
                    self._pending_model_path = None
                    self.engine.load_model(new_path)
                    self.status_changed.emit(
                        f"Camera #{self._camera_index} Live ({backend_label} • {self.engine.engine_name})", True
                    )

                if self._pending_bg_capture is not None:
                    cd = self._pending_bg_capture
                    self._pending_bg_capture = None
                    self.invisibility.start_background_capture(cd)

                if self._pending_invisible is not None:
                    self.invisibility.set_enabled(self._pending_invisible)
                    self._pending_invisible = None

                if self._pending_vcam is not None:
                    want = self._pending_vcam
                    self._pending_vcam = None
                    if want:
                        ok_v, msg_v = self.virtual_cam.start()
                        self.virtual_cam_status.emit(ok_v, msg_v)
                    else:
                        self.virtual_cam.stop()
                        self.virtual_cam_status.emit(False, "Virtual Cam Off")

                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 20:
                        # Auto-recover if laptop webcam slept or briefly disconnected
                        self.status_changed.emit(f"Reconnecting Camera #{self._camera_index}...", False)
                        cap.release()
                        time.sleep(0.4)
                        cap, backend_label = self._open_camera()
                        if cap is None:
                            self.status_changed.emit(
                                f"Camera #{self._camera_index} lost (in use by another app?)", False
                            )
                            break
                        consecutive_failures = 0
                        self.status_changed.emit(
                            f"Camera #{self._camera_index} Live ({backend_label} • {self.engine.engine_name})", True
                        )
                    else:
                        time.sleep(0.025)
                    continue
                consecutive_failures = 0

                if self._mirror:
                    frame = cv2.flip(frame, 1)

                raw_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Always run hand tracking on the RAW frame so raising both hands works EVEN WHILE INVISIBLE!
                if self._gesture_enabled:
                    try:
                        hand_result = self.engine.process_frame(raw_rgb)
                    except Exception:
                        hand_result = HandTrackingResult(engine_name=self.engine.engine_name)
                else:
                    hand_result = HandTrackingResult(engine_name=self.engine.engine_name)
                self.hand_updated.emit(hand_result)

                # Apply Option A Empty-Room Invisibility Cloak to the displayed frame
                try:
                    display_rgb, inv_status = self.invisibility.apply(raw_rgb)
                except Exception:
                    display_rgb = raw_rgb
                    inv_status = InvisibilityStatus()
                self.invisibility_updated.emit(inv_status)

                # Stream clean display frame (including Option A Invisibility!) to OBS Virtual Camera
                if self.virtual_cam.active:
                    try:
                        self.virtual_cam.send_rgb(display_rgb)
                    except Exception:
                        pass

                h, w, ch = display_rgb.shape
                qt_img = QImage(display_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()

                frame_count += 1
                now = time.perf_counter()
                elapsed = now - last_fps_time
                if elapsed >= 0.5:
                    fps = frame_count / elapsed
                    frame_count = 0
                    last_fps_time = now

                self.frame_ready.emit(qt_img, fps, f"{w}×{h}")
                time.sleep(0.001)
        finally:
            if cap is not None:
                cap.release()
            self.engine.close()
            self.invisibility.close()
            self.virtual_cam.stop()
            self.virtual_cam_status.emit(False, "Virtual Cam Off")
            self.status_changed.emit("Camera Off", False)
