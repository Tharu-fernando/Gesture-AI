"""Always-on-top compact draggable Mini Floating HUD for GestureVoice."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class FloatingHUD(QWidget):
    """Compact always-on-top status & control pill that floats above other applications."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._drag_offset: QPoint | None = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(470)
        self.setWindowOpacity(controller.settings.hud_opacity / 100.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        # Top row: Brand + Live Modality Pills + Expand button
        top = QHBoxLayout()
        top.setSpacing(8)

        brand = QLabel("GestureVoice")
        brand.setStyleSheet(f"color: {COLORS['accent_vision']}; font-weight: 700; font-size: 13px;")
        top.addWidget(brand)

        self.vision_pill = QLabel("● Vision: Active")
        self.vision_pill.setStyleSheet(
            f"background-color: #102436; color: {COLORS['accent_vision']}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
        )
        top.addWidget(self.vision_pill)

        self.voice_pill = QLabel("● Voice: Listening")
        self.voice_pill.setStyleSheet(
            f"background-color: #1F1838; color: {COLORS['accent_voice']}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
        )
        top.addWidget(self.voice_pill)
        top.addStretch()

        expand_btn = QPushButton("Dashboard")
        expand_btn.setObjectName("PrimaryButton")
        expand_btn.setFixedHeight(26)
        expand_btn.setStyleSheet("padding: 3px 10px; font-size: 11px; border-radius: 7px;")
        expand_btn.clicked.connect(lambda: controller.hud_mode_requested.emit(False))
        top.addWidget(expand_btn)
        root.addLayout(top)

        # Middle row: Latest gesture & voice status readouts
        status_row = QHBoxLayout()
        status_row.setSpacing(10)

        self.last_gesture_lbl = QLabel("Gesture: Ready")
        self.last_gesture_lbl.setStyleSheet("color: #CBD5E1; font-size: 11px;")
        self.last_voice_lbl = QLabel('Voice: "Listening..."')
        self.last_voice_lbl.setStyleSheet("color: #DDD6FE; font-size: 11px;")

        status_row.addWidget(self.last_gesture_lbl, 1)
        status_row.addWidget(self.last_voice_lbl, 1)
        root.addLayout(status_row)

        # Bottom row: Quick action controls
        actions = QHBoxLayout()
        actions.setSpacing(6)

        self.pause_btn = QPushButton("Pause Gestures")
        self.pause_btn.setFixedHeight(28)
        self.pause_btn.clicked.connect(
            lambda: controller.set_gesture_paused(not controller.gesture_paused, source="Mini HUD")
        )

        self.mic_btn = QPushButton("Mute Voice")
        self.mic_btn.setFixedHeight(28)
        self.mic_btn.clicked.connect(lambda: controller.set_voice_enabled(not controller.voice_enabled))

        sim_btn = QPushButton("Demo Click")
        sim_btn.setFixedHeight(28)
        sim_btn.setToolTip("Simulate Thumb + Index Pinch click")
        sim_btn.clicked.connect(lambda: controller.trigger_gesture("g_pinch_click", 0.96))

        stop_btn = QPushButton("Stop")
        stop_btn.setObjectName("DangerButton")
        stop_btn.setFixedHeight(28)
        stop_btn.clicked.connect(controller.stop_all_operations)

        actions.addWidget(self.pause_btn)
        actions.addWidget(self.mic_btn)
        actions.addWidget(sim_btn)
        actions.addWidget(stop_btn)
        root.addLayout(actions)

        # Sync with controller
        controller.gesture_enabled_changed.connect(self._sync)
        controller.gesture_paused_changed.connect(self._sync)
        controller.voice_enabled_changed.connect(self._sync)
        controller.gesture_detected.connect(self._sync)
        controller.voice_command_detected.connect(self._sync)
        controller.system_stopped.connect(self._sync)
        controller.settings_changed.connect(self._sync_settings)
        self._sync()

    def _sync(self, *_args) -> None:
        c = self.controller
        if not c.gesture_enabled:
            self.vision_pill.setText("● Vision: Off")
            self.vision_pill.setStyleSheet(
                "background-color: #1E293B; color: #94A3B8; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        elif c.gesture_paused:
            self.vision_pill.setText("● Vision: Paused")
            self.vision_pill.setStyleSheet(
                f"background-color: #3B2B08; color: {COLORS['accent_warning']}; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        else:
            self.vision_pill.setText("● Vision: Active")
            self.vision_pill.setStyleSheet(
                f"background-color: #102436; color: {COLORS['accent_vision']}; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )

        if c.voice_enabled:
            self.voice_pill.setText("● Voice: Listening")
            self.voice_pill.setStyleSheet(
                f"background-color: #1F1838; color: {COLORS['accent_voice']}; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        else:
            self.voice_pill.setText("● Voice: Muted")
            self.voice_pill.setStyleSheet(
                "background-color: #1E293B; color: #94A3B8; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )

        self.pause_btn.setText("Resume Gestures" if c.gesture_paused else "Pause Gestures")
        self.mic_btn.setText("Mute Voice" if c.voice_enabled else "Unmute Voice")
        self.last_gesture_lbl.setText(f"Gesture: {c.last_gesture}")
        self.last_voice_lbl.setText(f"Voice: {c.last_voice}")

    def _sync_settings(self, settings) -> None:
        self.setWindowOpacity(settings.hud_opacity / 100.0)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setBrush(QColor(11, 16, 28, 238))
        border_col = QColor(COLORS["accent_warning"] if self.controller.gesture_paused else "#263B5E")
        painter.setPen(QPen(border_col, 1.5))
        painter.drawRoundedRect(rect, 16, 16)
        painter.end()

    # Smooth drag support
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        event.accept()
