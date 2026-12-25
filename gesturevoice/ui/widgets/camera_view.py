"""Live OpenCV webcam viewport with animated AI gesture HUD overlay."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.gesture_engine import HAND_CONNECTIONS, HandTrackingResult
from gesturevoice.services.health_monitor import DARK_CAMERA_MESSAGE
from gesturevoice.services.invisibility_engine import InvisibilityStatus
from gesturevoice.services.virtual_camera import VirtualCamStatus, is_obs_virtualcam_installed
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class _VideoCanvas(QWidget):
    """Custom painted video canvas that renders webcam frames + futuristic HUD overlays."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setMinimumHeight(300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._frame: QImage | None = None
        self._fps: float = 0.0
        self._resolution: str = ""
        self._status_text: str = "Initializing webcam..."
        self._is_live: bool = False
        self._video_draw_rect: QRectF = QRectF()
        self._hand_result: HandTrackingResult | None = None
        self._last_hand_seen_ts: float = 0.0
        self._inv_status: InvisibilityStatus = InvisibilityStatus()

        # Active simulated / detected gesture overlay state
        self._active_gesture_id: str = ""
        self._active_gesture_label: str = ""
        self._active_confidence: float = 0.0
        self._gesture_start_ts: float = 0.0
        self._gesture_duration: float = 2.8

        # Screenshot flash effect
        self._flash_alpha: float = 0.0

        # Smooth animation timer (~30fps for reticle / standby grid / flash)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._tick_animation)
        self._anim_timer.start()

    def set_frame(self, image: QImage, fps: float, resolution: str) -> None:
        self._frame = image
        self._fps = fps
        self._resolution = resolution
        self._is_live = True
        self.update()

    def set_offline(self, status_text: str) -> None:
        self._frame = None
        self._is_live = False
        self._fps = 0.0
        self._resolution = ""
        self._hand_result = None
        self._status_text = status_text
        self.update()

    def set_hand_result(self, result: HandTrackingResult) -> None:
        self._hand_result = result
        if result.hand_present:
            self._last_hand_seen_ts = time.perf_counter()
        self.update()

    def set_invisibility_status(self, status: InvisibilityStatus) -> None:
        self._inv_status = status
        self.update()

    def show_gesture_effect(self, gesture_id: str, label: str, confidence: float) -> None:
        self._active_gesture_id = gesture_id
        self._active_gesture_label = label
        self._active_confidence = confidence
        self._gesture_start_ts = time.perf_counter()
        self.update()

    def clear_gesture_effect(self) -> None:
        self._active_gesture_id = ""
        self._active_gesture_label = ""
        self.update()

    def trigger_flash(self) -> None:
        self._flash_alpha = 0.85
        self.update()

    def _tick_animation(self) -> None:
        needs_repaint = False
        now = time.perf_counter()

        if self._active_gesture_id:
            if now - self._gesture_start_ts > self._gesture_duration:
                self._active_gesture_id = ""
                self._active_gesture_label = ""
            needs_repaint = True

        if self._flash_alpha > 0.01:
            self._flash_alpha = max(0.0, self._flash_alpha - 0.08)
            needs_repaint = True

        if not self._is_live:
            needs_repaint = True

        if needs_repaint:
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = QRectF(self.rect())
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 12, 12)
        painter.setClipPath(clip_path)

        # Background fill
        painter.fillRect(rect, QColor("#070B14"))

        if self._frame is not None and self.controller.camera_enabled:
            self._draw_video_frame(painter, rect)
        else:
            self._video_draw_rect = rect
            self._draw_standby_backdrop(painter, rect)

        if self.controller.settings.show_overlay_hud:
            self._draw_live_hand_overlay(painter, self._video_draw_rect)
            self._draw_hud_chrome(painter, rect)
            self._draw_gesture_simulation(painter, rect)
            self._draw_invisibility_overlays(painter, rect)

        # Paused or helpful guidance banners ("Paused - hold open palm to resume", "Too dark", "No hand found")
        if self.controller.gesture_paused and self.controller.gesture_enabled:
            self._draw_paused_banner(painter, rect)
        elif self._is_live and self.controller.gesture_enabled and self.controller.settings.show_overlay_hud:
            self._draw_guidance_banner(painter, rect)

        # Screenshot shutter flash
        if self._flash_alpha > 0.01:
            painter.fillRect(rect, QColor(255, 255, 255, int(255 * self._flash_alpha)))

        # Crisp border (reset brush so we don't fill over the video!)
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        border_color = QColor(COLORS["accent_warning"] if self.controller.gesture_paused else COLORS["border"])
        painter.setPen(QPen(border_color, 1.2))
        painter.drawRoundedRect(rect.adjusted(0.6, 0.6, -0.6, -0.6), 12, 12)
        painter.end()

    def _draw_video_frame(self, painter: QPainter, rect: QRectF) -> None:
        assert self._frame is not None
        img_w = self._frame.width()
        img_h = self._frame.height()
        if img_w <= 0 or img_h <= 0:
            return

        # Cover-fit scaling while preserving aspect ratio
        scale = max(rect.width() / img_w, rect.height() / img_h)
        draw_w = img_w * scale
        draw_h = img_h * scale
        x = rect.center().x() - draw_w / 2
        y = rect.center().y() - draw_h / 2
        self._video_draw_rect = QRectF(x, y, draw_w, draw_h)
        painter.drawImage(self._video_draw_rect, self._frame)

        # Subtle dark top/bottom vignette for HUD legibility
        grad = QLinearGradient(0, 0, 0, rect.height())
        grad.setColorAt(0.0, QColor(9, 13, 22, 135))
        grad.setColorAt(0.22, QColor(9, 13, 22, 0))
        grad.setColorAt(0.78, QColor(9, 13, 22, 0))
        grad.setColorAt(1.0, QColor(9, 13, 22, 150))
        painter.fillRect(rect, grad)

    def _draw_standby_backdrop(self, painter: QPainter, rect: QRectF) -> None:
        # Subtle cyber grid
        pen = QPen(QColor(34, 211, 238, 18), 1)
        painter.setPen(pen)
        step = 32
        x = 0.0
        while x < rect.width():
            painter.drawLine(QPointF(x, 0), QPointF(x, rect.height()))
            x += step
        y = 0.0
        while y < rect.height():
            painter.drawLine(QPointF(0, y), QPointF(rect.width(), y))
            y += step

        # Soft pulsing radar circle in center
        cx, cy = rect.center().x(), rect.center().y() - 22
        pulse = (math.sin(time.perf_counter() * 2.2) + 1.0) * 0.5
        for idx, base_r in enumerate((34, 56, 80)):
            alpha = int(42 - idx * 10 + pulse * 18)
            painter.setPen(QPen(QColor(34, 211, 238, max(10, alpha)), 1.3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy - 12), base_r + pulse * 4, base_r + pulse * 4)

        # Status copy
        painter.setPen(QColor(COLORS["text_primary"]))
        title_font = QFont("Segoe UI", 12, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        heading = "Camera Off" if not self.controller.camera_enabled else "Webcam Standby"
        painter.drawText(
            QRectF(20, cy + 32, rect.width() - 40, 24),
            Qt.AlignmentFlag.AlignCenter,
            heading,
        )

        painter.setPen(QColor(COLORS["text_secondary"]))
        sub_font = QFont("Segoe UI", 10)
        painter.setFont(sub_font)
        msg = (
            "Click 'Camera: On' above to resume live OpenCV preview"
            if not self.controller.camera_enabled
            else self._status_text
        )
        painter.drawText(
            QRectF(24, cy + 56, rect.width() - 48, 34),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            msg,
        )

    def _draw_live_hand_overlay(self, painter: QPainter, target: QRectF) -> None:
        """Render real-time MediaPipe 21-pt skeleton (1 or 2 hands) or OpenCV contour & fingertips."""
        res = self._hand_result
        if res is None or not res.hand_present or target.isEmpty():
            return
        # While fully invisible, hide single-hand skeleton so you truly look vanished
        # (still show the hold ring when raising both hands to reappear!)
        if self._inv_status.alpha > 0.65 and res.gesture_id != "g_both_hands_vanish":
            return

        def _map(pt: tuple[float, float]) -> QPointF:
            return QPointF(target.left() + pt[0] * target.width(), target.top() + pt[1] * target.height())

        # Case 0: Both Hands Raised -> draw dual glowing violet/cyan skeletons + vanish progress ring
        if res.gesture_id == "g_both_hands_vanish" and len(res.landmarks) == 21 and len(res.secondary_landmarks) == 21:
            cloak_col = QColor(COLORS["accent_voice"])
            cloak_col.setAlpha(220)
            painter.setPen(QPen(cloak_col, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for hand_pts in (res.landmarks, res.secondary_landmarks):
                for a_idx, b_idx in HAND_CONNECTIONS:
                    painter.drawLine(_map(hand_pts[a_idx]), _map(hand_pts[b_idx]))
                for idx, pt in enumerate(hand_pts):
                    qp = _map(pt)
                    painter.setBrush(QColor(COLORS["accent_vision"] if idx in {4, 8, 12, 16, 20} else "#E2E8F0"))
                    painter.drawEllipse(qp, 5.0 if idx in {4, 8, 12, 16, 20} else 2.8, 5.0 if idx in {4, 8, 12, 16, 20} else 2.8)

            # Progress ring right between both hands
            c0 = _map(res.landmarks[9])
            c1 = _map(res.secondary_landmarks[9])
            mid = QPointF((c0.x() + c1.x()) * 0.5, (c0.y() + c1.y()) * 0.5)
            if res.both_hands_hold_progress > 0.01:
                arc_rect = QRectF(mid.x() - 34, mid.y() - 34, 68, 68)
                painter.setPen(QPen(QColor(COLORS["accent_voice"]), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.setBrush(QColor(15, 23, 42, 160))
                painter.drawEllipse(arc_rect)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawArc(arc_rect, 90 * 16, int(-res.both_hands_hold_progress * 360 * 16))
            lbl = "Hold to Reappear" if self._inv_status.enabled else "Hold to Vanish"
            pill = QRectF(mid.x() - 90, mid.y() + 42, 180, 26)
            painter.setPen(QPen(cloak_col, 1.2))
            painter.setBrush(QColor(15, 16, 36, 220))
            painter.drawRoundedRect(pill, 13, 13)
            painter.setPen(QColor("#EDE9FE"))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, lbl)
            return

        # Case 1: MediaPipe 21-point hand skeleton
        if len(res.landmarks) == 21:
            # Show absolute zone guide ONLY in MS Paint Draw Mode (cursor control is touchpad-relative anywhere)
            if self.controller.draw_mode_active:
                zone = QRectF(
                    target.left() + 0.14 * target.width(),
                    target.top() + 0.14 * target.height(),
                    0.72 * target.width(),
                    0.72 * target.height(),
                )
                zone_pen = QPen(QColor(34, 211, 238, 55), 1.0, Qt.PenStyle.DashLine)
                painter.setPen(zone_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(zone, 10, 10)

            bone_col = QColor(COLORS["accent_warning"] if self.controller.gesture_paused else COLORS["accent_vision"])
            bone_col.setAlpha(220)
            painter.setPen(QPen(bone_col, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for a_idx, b_idx in HAND_CONNECTIONS:
                painter.drawLine(_map(res.landmarks[a_idx]), _map(res.landmarks[b_idx]))

            fingertip_ids = {4, 8, 12, 16, 20}
            for idx, pt in enumerate(res.landmarks):
                qp = _map(pt)
                if idx in fingertip_ids:
                    painter.setPen(QPen(QColor("#FFFFFF"), 1.6))
                    painter.setBrush(QColor(COLORS["accent_fusion"] if idx == 8 else COLORS["accent_vision"]))
                    painter.drawEllipse(qp, 6.0, 6.0)
                else:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor("#E2E8F0"))
                    painter.drawEllipse(qp, 3.2, 3.2)

            # Live pinch / drag / right-click highlight
            if res.gesture_id in ("g_pinch_click", "g_pinch_drag", "g_double_click", "g_draw_pen"):
                p4, p8 = _map(res.landmarks[4]), _map(res.landmarks[8])
                mid = QPointF((p4.x() + p8.x()) * 0.5, (p4.y() + p8.y()) * 0.5)
                pen_col = QColor("#F472B6") if res.gesture_id == "g_draw_pen" else QColor(COLORS["accent_fusion"])
                painter.setPen(QPen(pen_col, 2.6))
                painter.setBrush(QColor(pen_col.red(), pen_col.green(), pen_col.blue(), 80))
                painter.drawEllipse(mid, 14, 14)
            elif res.gesture_id == "g_right_click":
                p4, p12 = _map(res.landmarks[4]), _map(res.landmarks[12])
                mid = QPointF((p4.x() + p12.x()) * 0.5, (p4.y() + p12.y()) * 0.5)
                pen_col = QColor(COLORS["accent_voice"])
                painter.setPen(QPen(pen_col, 2.6))
                painter.setBrush(QColor(pen_col.red(), pen_col.green(), pen_col.blue(), 80))
                painter.drawEllipse(mid, 14, 14)

            # Draw Mode three-finger undo hold progress
            if res.hold_progress > 0.01:
                hold_center = _map(res.landmarks[9])
                arc_rect = QRectF(hold_center.x() - 28, hold_center.y() - 28, 56, 56)
                painter.setPen(QPen(QColor("#F472B6"), 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawArc(arc_rect, 90 * 16, int(-res.hold_progress * 360 * 16))

            # Live Open Palm hold progress arc
            if res.palm_hold_progress > 0.01:
                palm_center = _map(res.landmarks[9])
                arc_rect = QRectF(palm_center.x() - 28, palm_center.y() - 28, 56, 56)
                painter.setPen(QPen(QColor(COLORS["accent_warning"]), 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawArc(arc_rect, 90 * 16, int(-res.palm_hold_progress * 360 * 16))

            # Floating live gesture pill right above the hand
            if res.gesture_label:
                top_pt = min((_map(p) for p in res.landmarks), key=lambda q: q.y())
                pill_w = 185
                px = max(12.0, min(self.width() - pill_w - 12.0, top_pt.x() - pill_w / 2))
                py = max(56.0, top_pt.y() - 36.0)
                pill = QRectF(px, py, pill_w, 24)
                painter.setPen(QPen(bone_col, 1.1))
                painter.setBrush(QColor(10, 16, 30, 215))
                painter.drawRoundedRect(pill, 12, 12)
                painter.setPen(QColor("#F8FAFC"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, res.gesture_label)
            return

        # Case 2: OpenCV local hand contour + fingertips
        if len(res.contour_points) >= 3:
            path = QPainterPath()
            first = _map(res.contour_points[0])
            path.moveTo(first)
            for pt in res.contour_points[1:]:
                path.lineTo(_map(pt))
            path.closeSubpath()

            col = QColor(COLORS["accent_warning"] if self.controller.gesture_paused else COLORS["accent_vision"])
            painter.setPen(QPen(col, 2.0))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 34))
            painter.drawPath(path)

        for idx, tip in enumerate(res.fingertips):
            qp = _map(tip)
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QColor(COLORS["accent_fusion"] if idx == 0 else COLORS["accent_vision"]))
            painter.drawEllipse(qp, 6.0, 6.0)

    def _draw_hud_chrome(self, painter: QPainter, rect: QRectF) -> None:
        # Corner viewfinder brackets
        if not self.controller.gesture_enabled:
            accent = QColor(COLORS["text_muted"])
        elif self.controller.gesture_paused:
            accent = QColor(COLORS["accent_warning"])
        else:
            accent = QColor(COLORS["accent_vision"])

        painter.setPen(QPen(accent, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        m = 16.0
        L = 22.0
        w, h = rect.width(), rect.height()
        # Top-left
        painter.drawLine(QPointF(m, m), QPointF(m + L, m))
        painter.drawLine(QPointF(m, m), QPointF(m, m + L))
        # Top-right
        painter.drawLine(QPointF(w - m, m), QPointF(w - m - L, m))
        painter.drawLine(QPointF(w - m, m), QPointF(w - m, m + L))
        # Bottom-left
        painter.drawLine(QPointF(m, h - m), QPointF(m + L, h - m))
        painter.drawLine(QPointF(m, h - m), QPointF(m, h - m - L))
        # Bottom-right
        painter.drawLine(QPointF(w - m, h - m), QPointF(w - m - L, h - m))
        painter.drawLine(QPointF(w - m, h - m), QPointF(w - m, h - m - L))

        # Top-left LIVE / FPS pill
        pill_rect = QRectF(28, 22, 195 if self._is_live else 128, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(11, 16, 28, 200))
        painter.drawRoundedRect(pill_rect, 13, 13)

        dot_color = QColor("#34D399" if self._is_live else "#64748B")
        painter.setBrush(dot_color)
        painter.drawEllipse(QPointF(pill_rect.left() + 14, pill_rect.center().y()), 4.5, 4.5)

        painter.setPen(QColor(COLORS["text_primary"]))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        live_text = (
            f"LIVE  •  {self._fps:0.0f} FPS  •  {self._resolution}"
            if self._is_live
            else "NO SIGNAL"
        )
        painter.drawText(
            pill_rect.adjusted(24, 0, -8, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            live_text,
        )

        # Top-right gesture engine status badge (always clearly ACTIVE or PAUSED)
        if not self.controller.gesture_enabled:
            g_text = "GESTURES OFF"
            g_col = QColor(COLORS["text_muted"])
        elif self.controller.gesture_paused:
            g_text = "PAUSED"
            g_col = QColor(COLORS["accent_warning"])
        elif self.controller.draw_mode_active:
            g_text = "DRAW MODE (PAINT)"
            g_col = QColor("#F472B6")
        else:
            g_text = "ACTIVE"
            g_col = QColor(COLORS["accent_fusion"])

        badge_w = 166
        badge_rect = QRectF(w - badge_w - 28, 22, badge_w, 26)
        painter.setPen(QPen(g_col, 1.0))
        painter.setBrush(QColor(11, 16, 28, 205))
        painter.drawRoundedRect(badge_rect, 13, 13)
        painter.setPen(g_col)
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, g_text)

    def _draw_gesture_simulation(self, painter: QPainter, rect: QRectF) -> None:
        if not self._active_gesture_id:
            return

        elapsed = time.perf_counter() - self._gesture_start_ts
        progress = min(1.0, elapsed / self._gesture_duration)
        fade = 1.0 if progress < 0.75 else max(0.0, (1.0 - progress) / 0.25)
        cx, cy = rect.center().x(), rect.center().y()

        gid = self._active_gesture_id
        if gid == "g_index_move":
            # Smooth figure-8 simulated cursor trajectory
            t = elapsed * 3.2
            px = cx + math.sin(t) * min(rect.width() * 0.22, 110)
            py = cy + math.sin(t * 2.0) * min(rect.height() * 0.14, 55)
            col = QColor(34, 211, 238, int(230 * fade))
            painter.setPen(QPen(col, 2.2))
            painter.setBrush(QColor(34, 211, 238, int(45 * fade)))
            painter.drawEllipse(QPointF(px, py), 18, 18)
            painter.setBrush(col)
            painter.drawEllipse(QPointF(px, py), 5, 5)
            # Crosshair ticks
            painter.drawLine(QPointF(px - 26, py), QPointF(px - 10, py))
            painter.drawLine(QPointF(px + 10, py), QPointF(px + 26, py))
            painter.drawLine(QPointF(px, py - 26), QPointF(px, py - 10))
            painter.drawLine(QPointF(px, py + 10), QPointF(px, py + 26))

        elif gid in ("g_pinch_click", "g_double_click"):
            # Expanding click ripple rings
            ring_col = QColor(52, 211, 153) if gid == "g_double_click" else QColor(34, 211, 238)
            for i in range(4 if gid == "g_double_click" else 3):
                phase = (elapsed * 1.6 + i * 0.28) % 1.0
                r = 12 + phase * 66
                a = int((1.0 - phase) * 230 * fade)
                painter.setPen(QPen(QColor(ring_col.red(), ring_col.green(), ring_col.blue(), a), 2.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), r, r)
            painter.setBrush(QColor(52, 211, 153, int(230 * fade)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, cy), 8, 8)

        elif gid == "g_two_fingers_up":
            # Animated upward scroll chevrons
            col = QColor(34, 211, 238, int(230 * fade))
            painter.setPen(QPen(col, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            offset = (elapsed * 75) % 44
            for i in range(3):
                y = cy + 36 - i * 24 - offset * 0.6
                a = int(max(30, min(240, 240 - i * 45)) * fade)
                painter.setPen(QPen(QColor(34, 211, 238, a), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(QPointF(cx - 22, y + 12), QPointF(cx, y))
                painter.drawLine(QPointF(cx, y), QPointF(cx + 22, y + 12))

        elif gid == "g_two_fingers_side":
            # Animated sideways chevrons (left & right)
            offset = (elapsed * 75) % 44
            for side in (-1, 1):
                for i in range(3):
                    x = cx + side * (20 + i * 24 + offset * 0.6)
                    a = int(max(30, min(240, 240 - i * 45)) * fade)
                    painter.setPen(QPen(QColor(34, 211, 238, a), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    painter.drawLine(QPointF(x - side * 12, cy - 22), QPointF(x, cy))
                    painter.drawLine(QPointF(x, cy), QPointF(x - side * 12, cy + 22))

        elif gid in ("g_draw_pen", "g_draw_undo"):
            col = QColor(244, 114, 182, int(220 * fade))
            painter.setPen(QPen(col, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if gid == "g_draw_undo":
                painter.drawArc(QRectF(cx - 30, cy - 30, 60, 60), 30 * 16, 260 * 16)
                painter.drawLine(QPointF(cx + 26, cy - 15), QPointF(cx + 34, cy - 28))
                painter.drawLine(QPointF(cx + 26, cy - 15), QPointF(cx + 12, cy - 18))
            else:
                path = QPainterPath(QPointF(cx - 60, cy + 10))
                path.cubicTo(QPointF(cx - 20, cy - 40), QPointF(cx + 20, cy + 40), QPointF(cx + 60, cy - 10))
                painter.drawPath(path)

        elif gid == "g_open_palm":
            col = QColor(COLORS["accent_warning"] if self.controller.gesture_paused else COLORS["accent_fusion"])
            col.setAlpha(int(220 * fade))
            painter.setPen(QPen(col, 2.8))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), int(35 * fade)))
            painter.drawEllipse(QPointF(cx, cy), 46, 46)

        # Bottom floating detection toast pill
        toast_w = min(rect.width() - 60, 340)
        toast_rect = QRectF(cx - toast_w / 2, rect.height() - 56, toast_w, 34)
        bg_alpha = int(220 * fade)
        painter.setPen(QPen(QColor(34, 211, 238, int(190 * fade)), 1.2))
        painter.setBrush(QColor(12, 20, 36, bg_alpha))
        painter.drawRoundedRect(toast_rect, 17, 17)

        painter.setPen(QColor(241, 245, 249, int(255 * fade)))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        conf_pct = int(self._active_confidence * 100)
        painter.drawText(
            toast_rect,
            Qt.AlignmentFlag.AlignCenter,
            f"Detected: {self._active_gesture_label}  ({conf_pct}%)",
        )

    def _draw_invisibility_overlays(self, painter: QPainter, rect: QRectF) -> None:
        st = self._inv_status
        cx, cy = rect.center().x(), rect.center().y()

        # 1. Active 3-second Empty-Room Background Capture Countdown
        if st.capturing_bg:
            box = QRectF(cx - 170, cy - 64, 340, 128)
            painter.setPen(QPen(QColor(COLORS["accent_vision"]), 1.8))
            painter.setBrush(QColor(9, 14, 26, 225))
            painter.drawRoundedRect(box, 16, 16)

            if st.countdown_remaining > 0.0:
                secs = int(math.ceil(st.countdown_remaining))
                painter.setPen(QColor(COLORS["accent_vision"]))
                painter.setFont(QFont("Segoe UI", 34, QFont.Weight.Bold))
                painter.drawText(QRectF(box.left(), box.top() + 8, box.width(), 56), Qt.AlignmentFlag.AlignCenter, str(secs))
                painter.setPen(QColor("#F1F5F9"))
                painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
                painter.drawText(
                    QRectF(box.left() + 12, box.top() + 72, box.width() - 24, 44),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    "Step out of camera view to capture your empty room...",
                )
            else:
                if st.person_in_view:
                    painter.setPen(QColor(COLORS["accent_warning"]))
                    painter.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
                    painter.drawText(
                        QRectF(box.left() + 12, box.top() + 22, box.width() - 24, 38),
                        Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                        "Person detected — step out of view!",
                    )
                else:
                    painter.setPen(QColor(COLORS["accent_fusion"]))
                    painter.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
                    painter.drawText(
                        QRectF(box.left(), box.top() + 26, box.width(), 30),
                        Qt.AlignmentFlag.AlignCenter,
                        f"Capturing Empty Room ({st.valid_samples_captured}/8)...",
                    )
                bar_bg = QRectF(box.left() + 34, box.top() + 74, box.width() - 68, 12)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#1E293B"))
                painter.drawRoundedRect(bar_bg, 6, 6)
                painter.setBrush(QColor(COLORS["accent_warning"] if st.person_in_view else COLORS["accent_fusion"]))
                painter.drawRoundedRect(
                    QRectF(bar_bg.left(), bar_bg.top(), bar_bg.width() * st.bg_capture_progress, bar_bg.height()),
                    6,
                    6,
                )
            return

        # 2. Sleek top-center Invisibility Active badge
        if st.enabled or st.alpha > 0.2:
            if not st.has_background:
                badge_w = min(rect.width() - 40, 410)
                note = "No empty background captured — blur fallback (say 'Capture background')"
                border_c = QColor(COLORS["accent_warning"])
                text_c = QColor("#FDE68A")
            else:
                badge_w = 320
                note = "INVISIBLE MODE  •  Raise both hands or say 'Reappear'"
                border_c = QColor(COLORS["accent_voice"])
                text_c = QColor("#DDD6FE")
            badge = QRectF(cx - badge_w / 2, 58, badge_w, 28)
            painter.setPen(QPen(border_c, 1.2))
            painter.setBrush(QColor(24, 16, 48, 215))
            painter.drawRoundedRect(badge, 14, 14)
            painter.setPen(text_c)
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, note)

    def _draw_paused_banner(self, painter: QPainter, rect: QRectF) -> None:
        banner_w = min(rect.width() - 40, 320)
        banner_rect = QRectF(rect.center().x() - banner_w / 2, 60, banner_w, 30)
        painter.setPen(QPen(QColor(COLORS["accent_warning"]), 1.2))
        painter.setBrush(QColor(55, 38, 8, 220))
        painter.drawRoundedRect(banner_rect, 15, 15)
        painter.setPen(QColor("#FDE68A"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        painter.drawText(banner_rect, Qt.AlignmentFlag.AlignCenter, "Paused - hold open palm to resume")

    def _draw_guidance_banner(self, painter: QPainter, rect: QRectF) -> None:
        res = self._hand_result
        msg = ""
        border_c = QColor(COLORS["accent_warning"])
        text_c = QColor("#FDE68A")
        if res is not None and res.frame_too_dark:
            msg = DARK_CAMERA_MESSAGE
        elif (
            (res is None or (not res.hand_present and not res.tracking_lost_grace))
            and (self._last_hand_seen_ts == 0.0 or (time.perf_counter() - self._last_hand_seen_ts) > 0.7)
        ):
            msg = "No hand found"
            border_c = QColor(COLORS["accent_vision"])
            text_c = QColor("#E0F2FE")
        if not msg:
            return
        banner_w = min(rect.width() - 28, 460 if "lens cover" in msg else 300)
        banner_rect = QRectF(rect.center().x() - banner_w / 2, rect.height() - 44, banner_w, 28)
        painter.setPen(QPen(border_c, 1.1))
        painter.setBrush(QColor(11, 16, 28, 210))
        painter.drawRoundedRect(banner_rect, 14, 14)
        painter.setPen(text_c)
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.drawText(banner_rect, Qt.AlignmentFlag.AlignCenter, msg)


class CameraViewCard(QFrame):
    """Card container wrapping the live OpenCV webcam viewport and quick camera controls."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(12)

        # Header row
        header = QHBoxLayout()
        header.setSpacing(6)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Vision Feed")
        title.setObjectName("SectionTitle")
        self.subtitle = QLabel("Live OpenCV webcam + hand tracker")
        self.subtitle.setObjectName("MutedLabel")
        self.subtitle.setMinimumWidth(0)
        self.subtitle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title_col.addWidget(title)
        title_col.addWidget(self.subtitle)
        header.addLayout(title_col, 1)

        btn_pad = "padding: 6px 10px; font-size: 12px;"
        self.bg_btn = QPushButton("Capture BG")
        self.bg_btn.setStyleSheet(btn_pad)
        self.bg_btn.setToolTip(
            "Option A Invisibility: click and step aside for 3 seconds to capture your clean empty room.\n"
            "Then raise both hands anytime to disappear from the camera!"
        )
        self.bg_btn.clicked.connect(lambda: controller.request_background_capture(3.0))

        self.mirror_btn = QPushButton("Mirror")
        self.mirror_btn.setStyleSheet(btn_pad)
        self.mirror_btn.setCheckable(True)
        self.mirror_btn.setChecked(controller.settings.mirror_camera)
        self.mirror_btn.clicked.connect(self._on_mirror_clicked)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setStyleSheet(btn_pad)
        self.pause_btn.clicked.connect(self._on_pause_clicked)

        self.camera_btn = QPushButton("Cam: On")
        self.camera_btn.setObjectName("PrimaryButton")
        self.camera_btn.setStyleSheet(btn_pad)
        self.camera_btn.setCheckable(True)
        self.camera_btn.setChecked(controller.camera_enabled)
        self.camera_btn.clicked.connect(self._on_camera_clicked)

        header.addWidget(self.bg_btn)
        header.addWidget(self.mirror_btn)
        header.addWidget(self.pause_btn)
        header.addWidget(self.camera_btn)
        layout.addLayout(header)

        # Video canvas
        self.canvas = _VideoCanvas(controller, self)
        layout.addWidget(self.canvas, 1)

        # Discord / Zoom / Meet / Teams Virtual Camera Footer Bar
        stream_bar = QHBoxLayout()
        stream_bar.setSpacing(8)
        self.vcam_state_badge = QLabel("Virtual Cam: OFF")
        self.vcam_state_badge.setStyleSheet(
            f"color: {COLORS['text_secondary']}; font-size: 11px; font-weight: 700; "
            f"background: rgba(148,163,184,0.12); border: 1px solid {COLORS['border']}; "
            "border-radius: 6px; padding: 3px 8px;"
        )

        drv_ok = is_obs_virtualcam_installed()
        self.stream_status_lbl = QLabel(
            "OBS Virtual Camera: Ready (1280×720 @ 30 FPS)"
            if drv_ok
            else "OBS Virtual Camera: Not Installed — click Setup"
        )
        self.stream_status_lbl.setObjectName("MutedLabel")
        self.stream_status_lbl.setMinimumWidth(0)
        self.stream_status_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.popout_btn = QPushButton("Stream Pop-Out")
        self.popout_btn.setStyleSheet(btn_pad)
        self.popout_btn.setToolTip(
            "Opens a clean HUD-free video window (no skeleton/text) ready for Discord Screen Share or OBS Window Capture."
        )
        self.popout_btn.clicked.connect(controller.open_stream_popout)

        self.vcam_btn = QPushButton("Start Virtual Camera")
        self.vcam_btn.setStyleSheet(btn_pad)
        self.vcam_btn.setCheckable(True)
        self.vcam_btn.setToolTip(
            "Start/Stop streaming your clean processed feed to 'OBS Virtual Camera' for Zoom, Discord, Meet & Teams."
        )
        self.vcam_btn.clicked.connect(self._on_vcam_clicked)

        stream_bar.addWidget(self.vcam_state_badge)
        stream_bar.addWidget(self.stream_status_lbl, 1)
        stream_bar.addWidget(self.popout_btn)
        stream_bar.addWidget(self.vcam_btn)
        layout.addLayout(stream_bar)

        # Connect controller signals
        controller.hand_tracked.connect(self.canvas.set_hand_result)
        controller.invisibility_status_changed.connect(self._on_invisibility_status)
        controller.virtual_cam_status_changed.connect(self._on_virtual_cam_status)
        controller.virtual_cam_telemetry_changed.connect(self._on_virtual_cam_telemetry)
        controller.gesture_detected.connect(self.canvas.show_gesture_effect)
        controller.gesture_paused_changed.connect(self._sync_pause_button)
        controller.camera_enabled_changed.connect(self._sync_camera_button)
        controller.system_stopped.connect(self.canvas.clear_gesture_effect)
        controller.screenshot_flash.connect(self.canvas.trigger_flash)
        controller.settings_changed.connect(self._sync_settings)
        self._on_virtual_cam_telemetry(controller.virtual_cam_status)

    def on_frame_ready(self, image: QImage, fps: float, resolution: str) -> None:
        self.canvas.set_frame(image, fps, resolution)

    def _on_invisibility_status(self, status: InvisibilityStatus) -> None:
        self.canvas.set_invisibility_status(status)
        if status.capturing_bg:
            self.bg_btn.setText("Capturing...")
        elif status.has_background:
            self.bg_btn.setText("BG Ready ✓")
        else:
            self.bg_btn.setText("Capture BG")

    def on_camera_status(self, status_text: str, is_live: bool) -> None:
        if is_live:
            self.subtitle.setText(status_text)
        else:
            self.subtitle.setText(f"Standby • {self.controller.vision_engine_name}")
            self.canvas.set_offline(status_text)

    def _on_mirror_clicked(self, checked: bool) -> None:
        self.mirror_btn.setText("Mirror" if checked else "Mirror: Off")
        self.controller.update_settings(mirror_camera=checked)

    def _on_pause_clicked(self) -> None:
        self.controller.set_gesture_paused(not self.controller.gesture_paused, source="Camera Controls")

    def _on_camera_clicked(self, checked: bool) -> None:
        self.controller.set_camera_enabled(checked)

    def _on_vcam_clicked(self, checked: bool) -> None:
        if checked and not is_obs_virtualcam_installed():
            self.vcam_btn.blockSignals(True)
            self.vcam_btn.setChecked(False)
            self.vcam_btn.blockSignals(False)
            box = QMessageBox(self)
            box.setWindowTitle("OBS Virtual Camera Driver Required")
            box.setText(
                "To appear as a selectable webcam ('OBS Virtual Camera') inside Zoom, Discord, Google Meet, "
                "or Microsoft Teams, install free OBS Studio once from obsproject.com.\n\n"
                "You do NOT need to keep OBS Studio open — GestureVoice streams directly into its driver.\n\n"
                "Alternative: Open 'Stream Pop-Out' immediately for Discord Screen Share or OBS Window Capture."
            )
            btn_popout = box.addButton("Open Stream Pop-Out", QMessageBox.ButtonRole.AcceptRole)
            btn_download = box.addButton("Download OBS Studio", QMessageBox.ButtonRole.ActionRole)
            box.addButton("Close", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked == btn_popout:
                self.controller.open_stream_popout()
            elif clicked == btn_download:
                import webbrowser

                webbrowser.open("https://obsproject.com/download")
            self._on_virtual_cam_telemetry(
                VirtualCamStatus(
                    state="error",
                    active=False,
                    backend_available=False,
                    message="Virtual Cam: ERROR",
                    error="OBS Virtual Camera driver not installed (install OBS Studio from obsproject.com).",
                )
            )
            return
        self.controller.set_virtual_cam_enabled(checked)

    def _on_virtual_cam_status(self, active: bool, message: str) -> None:
        # Fallback handler if legacy (bool, str) signal arrives without telemetry
        if not active and "error" in message.lower():
            st = VirtualCamStatus(
                state="error",
                active=False,
                backend_available=is_obs_virtualcam_installed(),
                message=message,
                error=message,
            )
            self._on_virtual_cam_telemetry(st)

    def _on_virtual_cam_telemetry(self, st: VirtualCamStatus) -> None:
        self.vcam_btn.blockSignals(True)
        is_on = st.state in ("starting", "live")
        self.vcam_btn.setChecked(is_on)
        self.vcam_btn.setText("Stop Virtual Camera" if is_on else "Start Virtual Camera")
        self.vcam_btn.setObjectName("FusionButton" if st.state == "live" else "")
        self.vcam_btn.style().unpolish(self.vcam_btn)
        self.vcam_btn.style().polish(self.vcam_btn)
        self.vcam_btn.blockSignals(False)

        if st.state == "live":
            badge_text = "Virtual Cam: LIVE"
            badge_col = COLORS["accent_fusion"]
            badge_bg = "rgba(16,185,129,0.16)"
            fps_val = st.fps if st.fps > 0.5 else float(st.target_fps)
            detail = f"● {st.backend_name} • {st.resolution_text} • {fps_val:.0f} FPS"
            detail_col = COLORS["accent_fusion"]
        elif st.state == "starting":
            badge_text = "Virtual Cam: STARTING"
            badge_col = COLORS["accent_warning"]
            badge_bg = "rgba(245,158,11,0.16)"
            detail = f"Initializing {st.backend_name} ({st.resolution_text} @ {st.target_fps} FPS)..."
            detail_col = COLORS["accent_warning"]
        elif st.state == "error":
            badge_text = "Virtual Cam: ERROR"
            badge_col = COLORS["accent_danger"]
            badge_bg = "rgba(239,68,68,0.16)"
            detail = st.error or st.message
            detail_col = COLORS["accent_danger"]
        else:
            badge_text = "Virtual Cam: OFF"
            badge_col = COLORS["text_secondary"]
            badge_bg = "rgba(148,163,184,0.12)"
            detail = (
                f"{st.backend_name}: Available ({st.resolution_text} @ {st.target_fps} FPS)"
                if st.backend_available
                else f"{st.backend_name}: Driver Not Installed (install OBS Studio)"
            )
            detail_col = COLORS["text_secondary"]

        self.vcam_state_badge.setText(badge_text)
        self.vcam_state_badge.setStyleSheet(
            f"color: {badge_col}; font-size: 11px; font-weight: 700; "
            f"background: {badge_bg}; border: 1px solid {badge_col}; "
            "border-radius: 6px; padding: 3px 8px;"
        )
        self.stream_status_lbl.setText(detail)
        self.stream_status_lbl.setToolTip(detail)
        self.stream_status_lbl.setStyleSheet(f"color: {detail_col}; font-size: 12px; font-weight: 600;")

    def _sync_pause_button(self, paused: bool) -> None:
        self.pause_btn.setText("Resume" if paused else "Pause")
        self.canvas.update()

    def _sync_camera_button(self, enabled: bool) -> None:
        self.camera_btn.blockSignals(True)
        self.camera_btn.setChecked(enabled)
        self.camera_btn.setText("Cam: On" if enabled else "Cam: Off")
        self.camera_btn.blockSignals(False)
        if not enabled:
            self.canvas.set_offline("Camera turned off")

    def _sync_settings(self, settings) -> None:
        self.mirror_btn.blockSignals(True)
        self.mirror_btn.setChecked(settings.mirror_camera)
        self.mirror_btn.setText("Mirror" if settings.mirror_camera else "Mirror: Off")
        self.mirror_btn.blockSignals(False)
        self.canvas.update()
