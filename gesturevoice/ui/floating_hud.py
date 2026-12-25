"""Always-on-top compact draggable Mini Floating HUD for GestureVoice.

Commercial safety & ergonomics guarantees:
- NEVER steals keyboard focus from the user's active app (`WindowDoesNotAcceptFocus` + `WA_ShowWithoutActivating`).
- ZERO fake/demo buttons that send real mouse clicks.
- Compact pill by default with an Expand button, draggable with persistent position clamped to visible screens.
- Fades cleanly when the cursor passes near it, while staying crisp & usable when directly over Pause/Stop.
- Displays the exact truthful state: Ready, No hand, Moving, Click, Drag, Scroll, Paused, Camera lost,
  Preview, or Windows UIPI elevation warning.
- Closing the HUD (e.g. Alt+F4) never strands the app headless — emits `hud_closed` to restore Dashboard/Tray.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QColor, QCursor, QGuiApplication, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.health_monitor import evaluate_unified_status
from gesturevoice.services.settings_store import save_settings
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


def clamp_point_to_visible_screens(pos: QPoint, width: int, height: int) -> QPoint:
    """Clamp window top-left `(x, y)` so the HUD always stays fully inside a visible monitor."""
    screens = QGuiApplication.screens()
    if not screens:
        return QPoint(max(0, pos.x()), max(0, pos.y()))

    # Pick the screen containing the center of the HUD, or nearest screen by center distance
    center = QPoint(pos.x() + width // 2, pos.y() + height // 2)
    best_geom: QRect = screens[0].availableGeometry()
    best_dist = float("inf")
    for scr in screens:
        g = scr.availableGeometry()
        if g.contains(center):
            best_geom = g
            break
        sc = g.center()
        dist = (sc.x() - center.x()) ** 2 + (sc.y() - center.y()) ** 2
        if dist < best_dist:
            best_dist = dist
            best_geom = g

    x = max(best_geom.left() + 8, min(best_geom.right() - width - 8, pos.x()))
    y = max(best_geom.top() + 8, min(best_geom.bottom() - height - 8, pos.y()))
    return QPoint(x, y)


class FloatingHUD(QWidget):
    """Non-focus-stealing compact always-on-top status & safety pill."""

    hud_closed = Signal()

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._drag_offset: QPoint | None = None
        self._expanded: bool = bool(controller.settings.hud_expanded)
        self._allow_real_close: bool = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowOpacity(controller.settings.hud_opacity / 100.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 9, 12, 9)
        root.setSpacing(7)

        # --- Compact Primary Row (always visible, small footprint) ---
        top = QHBoxLayout()
        top.setSpacing(6)

        self.state_pill = QLabel("● Ready")
        self.state_pill.setStyleSheet(
            f"background-color: #102436; color: {COLORS['accent_vision']}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
        )
        top.addWidget(self.state_pill)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.pause_btn.setFixedHeight(26)
        self.pause_btn.setStyleSheet("padding: 2px 9px; font-size: 11px; border-radius: 7px;")
        self.pause_btn.clicked.connect(
            lambda: controller.set_gesture_paused(not controller.gesture_paused, source="Mini HUD")
        )
        top.addWidget(self.pause_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stop_btn.setFixedHeight(26)
        self.stop_btn.setStyleSheet("padding: 2px 9px; font-size: 11px; border-radius: 7px;")
        self.stop_btn.clicked.connect(controller.stop_all_operations)
        top.addWidget(self.stop_btn)

        self.expand_btn = QPushButton("▾")
        self.expand_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.expand_btn.setFixedSize(26, 26)
        self.expand_btn.setToolTip("Expand / collapse Mini HUD details")
        self.expand_btn.setStyleSheet("padding: 0px; font-size: 12px; border-radius: 7px;")
        self.expand_btn.clicked.connect(self._toggle_expanded)
        top.addWidget(self.expand_btn)
        root.addLayout(top)

        # --- Expanded Details Panel (hidden by default in compact mode) ---
        self.details_box = QWidget(self)
        det_lay = QVBoxLayout(self.details_box)
        det_lay.setContentsMargins(0, 2, 0, 0)
        det_lay.setSpacing(6)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.voice_pill = QLabel(f"● Voice: {controller.voice_state_label}")
        self.voice_pill.setStyleSheet(
            f"background-color: #1F1838; color: {COLORS['accent_voice']}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
        )
        row2.addWidget(self.voice_pill)
        row2.addStretch()

        self.hotkey_lbl = QLabel(f"Stop: {controller.settings.stop_hotkey}")
        self.hotkey_lbl.setStyleSheet("color: #94A3B8; font-size: 10px; font-weight: 600;")
        row2.addWidget(self.hotkey_lbl)
        det_lay.addLayout(row2)

        row3 = QHBoxLayout()
        row3.setSpacing(6)
        self.mic_btn = QPushButton("Mute Voice")
        self.mic_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mic_btn.setFixedHeight(26)
        self.mic_btn.setStyleSheet("padding: 2px 9px; font-size: 11px; border-radius: 7px;")
        self.mic_btn.clicked.connect(lambda: controller.set_voice_enabled(not controller.voice_enabled))

        self.dashboard_btn = QPushButton("Dashboard")
        self.dashboard_btn.setObjectName("PrimaryButton")
        self.dashboard_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.dashboard_btn.setFixedHeight(26)
        self.dashboard_btn.setStyleSheet("padding: 2px 10px; font-size: 11px; border-radius: 7px;")
        self.dashboard_btn.clicked.connect(lambda: controller.hud_mode_requested.emit(False))

        row3.addWidget(self.mic_btn)
        row3.addStretch()
        row3.addWidget(self.dashboard_btn)
        det_lay.addLayout(row3)

        self.last_status_lbl = QLabel("Gesture: Ready")
        self.last_status_lbl.setStyleSheet("color: #CBD5E1; font-size: 10px;")
        det_lay.addWidget(self.last_status_lbl)

        root.addWidget(self.details_box)

        # Compatibility aliases (used by existing inspection/telemetry)
        self.vision_pill = self.state_pill
        self.last_gesture_lbl = self.last_status_lbl

        # Proximity fade timer: fades HUD when cursor passes nearby, stays clear when hovering controls
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(120)
        self._fade_timer.timeout.connect(self._update_cursor_fade)

        # Sync signals
        controller.camera_enabled_changed.connect(self._sync)
        controller.camera_status_changed.connect(self._sync)
        controller.gesture_enabled_changed.connect(self._sync)
        controller.gesture_paused_changed.connect(self._sync)
        controller.os_control_enabled_changed.connect(self._sync)
        controller.voice_enabled_changed.connect(self._sync)
        controller.voice_status_changed.connect(self._sync)
        controller.voice_listening_state_changed.connect(self._sync)
        controller.unified_status_changed.connect(self._sync)
        controller.hud_state_changed.connect(self._sync)
        controller.uipi_warning_changed.connect(self._sync)
        controller.gesture_detected.connect(self._sync)
        controller.voice_command_detected.connect(self._sync)
        controller.system_stopped.connect(self._sync)
        controller.settings_changed.connect(self._sync_settings)

        self._apply_expanded_state(save=False)
        self._sync()

    def set_allow_real_close(self, allow: bool) -> None:
        self._allow_real_close = bool(allow)

    def _toggle_expanded(self) -> None:
        self._expanded = not self._expanded
        self._apply_expanded_state(save=True)

    def _apply_expanded_state(self, *, save: bool) -> None:
        self.details_box.setVisible(self._expanded)
        self.expand_btn.setText("▴" if self._expanded else "▾")
        self.setFixedWidth(370 if self._expanded else 285)
        self.adjustSize()
        if self.isVisible():
            self.move(clamp_point_to_visible_screens(self.pos(), self.width(), self.height()))
        if save:
            self.controller.settings.hud_expanded = self._expanded
            save_settings(self.controller.settings, self.controller._settings_path)

    def place_on_visible_screen(self) -> None:
        """Restore saved HUD coordinates (or default top-right) clamped inside a visible monitor."""
        s = self.controller.settings
        self.adjustSize()
        if not (s.hud_pos_x == -1 and s.hud_pos_y == -1):
            target = QPoint(s.hud_pos_x, s.hud_pos_y)
        else:
            scr = QGuiApplication.primaryScreen()
            avail = scr.availableGeometry() if scr else QRect(0, 0, 1280, 720)
            target = QPoint(avail.right() - self.width() - 24, avail.top() + 24)
        self.move(clamp_point_to_visible_screens(target, self.width(), self.height()))

    def _update_cursor_fade(self) -> None:
        if not self.isVisible():
            return
        base_opacity = max(0.50, min(1.0, self.controller.settings.hud_opacity / 100.0))
        if self._drag_offset is not None:
            self.setWindowOpacity(base_opacity)
            return
        gpos = QCursor.pos()
        rect = self.frameGeometry()
        if rect.contains(gpos):
            # Directly over HUD controls (Pause / Stop / Expand) -> keep crisp & usable!
            self.setWindowOpacity(max(base_opacity, 0.94))
        elif rect.adjusted(-48, -48, 48, 48).contains(gpos):
            # Cursor is near HUD (interacting with buttons underneath) -> fade out of the way
            self.setWindowOpacity(0.36)
        else:
            self.setWindowOpacity(base_opacity)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fade_timer.start()
        self._sync()

    def hideEvent(self, event) -> None:
        self._fade_timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._allow_real_close:
            self._fade_timer.stop()
            event.accept()
            return
        # Never allow Alt+F4 on HUD to strand GestureVoice running invisibly with no window!
        event.ignore()
        self.hide()
        self.hud_closed.emit()

    def _sync(self, *_args) -> None:
        c = self.controller
        state_text = c.hud_state_label
        short_state = "Blocked (Admin app)" if "Windows does not allow" in state_text else state_text
        self.state_pill.setText(f"● {short_state}")
        self.state_pill.setToolTip(state_text)

        if state_text == "Camera lost" or "Windows does not allow" in state_text:
            bg, fg = "#3B0D14", COLORS["accent_danger"]
        elif state_text in ("Paused", "Preview", "Too dark"):
            bg, fg = "#3B2B08", COLORS["accent_warning"]
        elif state_text == "Starting...":
            bg, fg = "#172554", "#93C5FD"
        elif state_text in ("Drag", "Click", "Scroll", "Moving"):
            bg, fg = "#064E3B", COLORS["accent_fusion"]
        elif state_text in ("No hand", "Camera off"):
            bg, fg = "#1E293B", "#94A3B8"
        else:
            bg, fg = "#102436", COLORS["accent_vision"]

        self.state_pill.setStyleSheet(
            f"background-color: {bg}; color: {fg}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
        )

        stop_hk = c.settings.stop_hotkey
        self.stop_btn.setToolTip(f"Emergency Stop ({stop_hk}) — releases mouse & pauses hand control")
        self.hotkey_lbl.setText(f"Stop: {stop_hk}")

        unified = evaluate_unified_status(c)
        voice_c = unified.component("Voice")
        if not c.voice_enabled:
            self.voice_pill.setText("● Voice: Muted")
            self.voice_pill.setStyleSheet(
                "background-color: #1E293B; color: #94A3B8; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        elif voice_c is not None and voice_c.level == "Error":
            self.voice_pill.setText("● Voice: Unavailable")
            self.voice_pill.setStyleSheet(
                f"background-color: #3B0D14; color: {COLORS['accent_danger']}; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        elif c.voice_state_key == "loading":
            self.voice_pill.setText("● Voice: Loading model...")
            self.voice_pill.setStyleSheet(
                "background-color: #172554; color: #93C5FD; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )
        else:
            self.voice_pill.setText(f"● Voice: {c.voice_state_label}")
            self.voice_pill.setStyleSheet(
                f"background-color: #1F1838; color: {COLORS['accent_voice']}; "
                "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 600;"
            )

        self.pause_btn.setText("Resume" if c.gesture_paused else "Pause")
        self.mic_btn.setText("Mute Voice" if c.voice_enabled else "Unmute Voice")
        self.last_status_lbl.setText(
            state_text if "Windows does not allow" in state_text else f"Status: {state_text}  •  {c.last_gesture}"
        )
        self.update()

    def _sync_settings(self, settings) -> None:
        self.setWindowOpacity(settings.hud_opacity / 100.0)
        self.hotkey_lbl.setText(f"Stop: {settings.stop_hotkey}")
        self.stop_btn.setToolTip(f"Emergency Stop ({settings.stop_hotkey}) — releases mouse & pauses hand control")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setBrush(QColor(11, 16, 28, 238))
        st = self.controller.hud_state_label
        if st == "Camera lost" or "Windows does not allow" in st:
            border_col = QColor(COLORS["accent_danger"])
        elif st in ("Paused", "Preview"):
            border_col = QColor(COLORS["accent_warning"])
        else:
            border_col = QColor("#263B5E")
        painter.setPen(QPen(border_col, 1.5))
        painter.drawRoundedRect(rect, 14, 14)
        painter.end()

    # Drag support with persistent position clamped to visible screen
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            raw_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(clamp_point_to_visible_screens(raw_pos, self.width(), self.height()))
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            clamped = clamp_point_to_visible_screens(self.pos(), self.width(), self.height())
            self.move(clamped)
            self.controller.settings.hud_pos_x = clamped.x()
            self.controller.settings.hud_pos_y = clamped.y()
            save_settings(self.controller.settings, self.controller._settings_path)
        event.accept()
