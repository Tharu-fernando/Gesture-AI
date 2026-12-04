"""Non-blocking OpenCV webcam + live Hand Gesture Recognition worker running on a QThread."""

from __future__ import annotations

import platform
import time

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from gesturevoice.services.gesture_engine import GestureEngine, HandTrackingResult


class CameraWorker(QThread):
    """Captures live frames from OpenCV, runs GestureEngine, and emits Qt-safe results."""

    frame_ready = Signal(QImage, float, str)  # (frame, fps, "WxH")
    hand_updated = Signal(object)             # HandTrackingResult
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

        self.engine = GestureEngine(model_path=model_path)
        self.engine.update_tuning(sensitivity, smoothing)
        self.engine.set_small_hand_boost(small_hand_boost)
        self.engine.set_draw_mode(draw_mode)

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

    def stop_capture(self) -> None:
        self._running = False
        if self.isRunning():
            self.wait(1800)
        self.engine.close()

    def _open_camera(self) -> cv2.VideoCapture | None:
        is_windows = platform.system() == "Windows"
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if is_windows else [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self._camera_index, backend)
            if cap is not None and cap.isOpened():
                # MJPG lets most USB / laptop webcams deliver 720p at a full 30 fps
                # (the default uncompressed YUY2 mode often drops to 5-10 fps at 720p)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always process the newest frame
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                # Allow a few warmup reads for USB webcams
                for _ in range(6):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        return cap
                    time.sleep(0.04)
            if cap is not None:
                cap.release()
        return None

    def run(self) -> None:
        self._running = True
        self.status_changed.emit(f"Connecting to Camera #{self._camera_index}...", False)

        cap = self._open_camera()
        if cap is None:
            self.status_changed.emit(
                f"No webcam detected on Camera #{self._camera_index} (Simulator & voice still active)",
                False,
            )
            self._running = False
            return

        self.status_changed.emit(f"Camera #{self._camera_index} Live ({self.engine.engine_name})", True)

        frame_count = 0
        fps = 0.0
        last_fps_time = time.perf_counter()

        try:
            while self._running:
                if self._pending_model_path is not None:
                    new_path = self._pending_model_path
                    self._pending_model_path = None
                    self.engine.load_model(new_path)
                    self.status_changed.emit(
                        f"Camera #{self._camera_index} Live ({self.engine.engine_name})", True
                    )

                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue

                if self._mirror:
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Run live hand gesture recognition when enabled (isolated so frame errors never kill stream)
                if self._gesture_enabled:
                    try:
                        hand_result = self.engine.process_frame(rgb)
                    except Exception:
                        hand_result = HandTrackingResult(engine_name=self.engine.engine_name)
                else:
                    hand_result = HandTrackingResult(engine_name=self.engine.engine_name)
                self.hand_updated.emit(hand_result)

                h, w, ch = rgb.shape
                qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()

                frame_count += 1
                now = time.perf_counter()
                elapsed = now - last_fps_time
                if elapsed >= 0.5:
                    fps = frame_count / elapsed
                    frame_count = 0
                    last_fps_time = now

                self.frame_ready.emit(qt_img, fps, f"{w}×{h}")
                time.sleep(0.001)  # cap.read() already waits for the next frame
        finally:
            cap.release()
            self.engine.close()
            self.status_changed.emit("Camera Off", False)
