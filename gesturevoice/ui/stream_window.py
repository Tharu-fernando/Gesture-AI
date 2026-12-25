"""Clean HUD-free Pop-Out Stream Window for Discord Screen Share or OBS Window Capture."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QCloseEvent, QColor, QFont, QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QMenu, QWidget

from gesturevoice.state import AppController


class StreamPopoutWindow(QWidget):
    """Pure 16:9 camera output window with ZERO HUD text, skeleton lines, or buttons.

    Designed for:
    - Discord -> Share Screen -> Application Window -> "GestureVoice Stream"
    - OBS Studio -> Window Capture -> Start Virtual Camera
    Double-click toggles borderless mode; right-click opens quick controls.
    """

    closed = Signal()

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._frame: QImage | None = None
        self._offline_message: str = (
            "Waiting for GestureVoice camera feed...\n(Right-click for options • Double-click for borderless)"
        )
        self._borderless: bool = False
        self._always_on_top: bool = False
        self._drag_offset: QPoint | None = None

        self.setWindowTitle("GestureVoice Stream — Discord / OBS")
        self.resize(960, 540)
        self.setMinimumSize(480, 270)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_context_menu)

    def set_frame(self, image: QImage) -> None:
        self._frame = image
        if self.isVisible():
            self.update()

    def set_offline(self, message: str = "Camera offline — waiting to reconnect...") -> None:
        self._frame = None
        self._offline_message = f"{message}\n(Right-click for options • Double-click for borderless)"
        if self.isVisible():
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect())
        painter.fillRect(rect, QColor("#05070D"))

        if self._frame is not None and not self._frame.isNull():
            iw, ih = self._frame.width(), self._frame.height()
            scale = min(rect.width() / max(1, iw), rect.height() / max(1, ih))
            dw, dh = iw * scale, ih * scale
            target = QRectF(rect.center().x() - dw / 2, rect.center().y() - dh / 2, dw, dh)
            painter.drawImage(target, self._frame)
        else:
            painter.setPen(QColor("#94A3B8"))
            painter.setFont(QFont("Segoe UI", 12, QFont.Weight.DemiBold))
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                self._offline_message,
            )
        painter.end()

    def _apply_window_flags(self) -> None:
        geom = self.geometry()
        flags = Qt.WindowType.Window
        if self._borderless:
            flags |= Qt.WindowType.FramelessWindowHint
        if self._always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setGeometry(geom)
        self.show()

    def _toggle_borderless(self) -> None:
        self._borderless = not self._borderless
        self._apply_window_flags()

    def _toggle_on_top(self) -> None:
        self._always_on_top = not self._always_on_top
        self._apply_window_flags()

    def build_context_menu(self) -> QMenu:
        """Build the right-click quick control menu (also reusable in automated UI tests)."""
        menu = QMenu(self)

        act_bg = QAction("Capture Background", self)
        act_bg.triggered.connect(lambda: self.controller.request_background_capture(3.0))
        menu.addAction(act_bg)

        act_inv_on = QAction("Invisible Mode", self)
        act_inv_on.setCheckable(True)
        act_inv_on.setChecked(self.controller.invisible)
        act_inv_on.triggered.connect(lambda: self.controller.set_invisible(True, source="Stream Window"))
        menu.addAction(act_inv_on)

        act_inv_off = QAction("Become Visible / Reappear", self)
        act_inv_off.setEnabled(self.controller.invisible)
        act_inv_off.triggered.connect(lambda: self.controller.set_invisible(False, source="Stream Window"))
        menu.addAction(act_inv_off)

        menu.addSeparator()

        act_border = QAction("Borderless Mode", self)
        act_border.setCheckable(True)
        act_border.setChecked(self._borderless)
        act_border.triggered.connect(self._toggle_borderless)
        menu.addAction(act_border)

        act_top = QAction("Always on Top", self)
        act_top.setCheckable(True)
        act_top.setChecked(self._always_on_top)
        act_top.triggered.connect(self._toggle_on_top)
        menu.addAction(act_top)

        menu.addSeparator()
        act_close = QAction("Close Stream Window", self)
        act_close.triggered.connect(self.close)
        menu.addAction(act_close)
        return menu

    def _open_context_menu(self, pos: QPoint) -> None:
        menu = self.build_context_menu()
        menu.exec(self.mapToGlobal(pos))

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closed.emit()
        super().closeEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._toggle_borderless()
            event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._borderless and event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._borderless and self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        event.accept()
