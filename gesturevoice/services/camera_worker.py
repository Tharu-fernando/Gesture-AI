"""Non-blocking OpenCV webcam capture worker running on a dedicated QThread."""

from __future__ import annotations

import platform
import time

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage


class CameraWorker(QThread):
    """Captures live frames from an OpenCV webcam and emits Qt-safe QImages."""

    frame_ready = Signal(QImage, float, str)  # (frame, fps, "WxH")
    status_changed = Signal(str, bool)        # (status_message, is_live)

    def __init__(self, camera_index: int = 0, mirror: bool = True, parent=None) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._mirror = mirror
        self._running = False

    def set_mirror(self, mirror: bool) -> None:
        self._mirror = mirror

    def set_camera_index(self, index: int) -> None:
        self._camera_index = index

    def stop_capture(self) -> None:
        self._running = False
        if self.isRunning():
            self.wait(1500)

    def _open_camera(self) -> cv2.VideoCapture | None:
        is_windows = platform.system() == "Windows"
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if is_windows else [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self._camera_index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                # Verify we can actually read a frame
                ok, _ = cap.read()
                if ok:
                    return cap
            if cap is not None:
                cap.release()
        return None

    def run(self) -> None:
        self._running = True
        self.status_changed.emit(f"Connecting to Camera #{self._camera_index}...", False)

        cap = self._open_camera()
        if cap is None:
            self.status_changed.emit(
                f"No webcam detected on Camera #{self._camera_index} (Demo overlay ready)",
                False,
            )
            self._running = False
            return

        self.status_changed.emit(f"Camera #{self._camera_index} Live", True)

        frame_count = 0
        fps = 0.0
        last_fps_time = time.perf_counter()

        try:
            while self._running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue

                if self._mirror:
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                bytes_per_line = ch * w
                qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()

                frame_count += 1
                now = time.perf_counter()
                elapsed = now - last_fps_time
                if elapsed >= 0.5:
                    fps = frame_count / elapsed
                    frame_count = 0
                    last_fps_time = now

                self.frame_ready.emit(qt_img, fps, f"{w}×{h}")
                # Cap loop softly around ~30-35 FPS to keep CPU low
                time.sleep(0.025)
        finally:
            cap.release()
            self.status_changed.emit("Camera Off", False)
