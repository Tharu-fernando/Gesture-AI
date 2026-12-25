"""Interactive Hand-Control Practice Screen measuring target speed, missed clicks, and accidental clicks."""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.state import AppController
from gesturevoice.theme import COLORS

# Normalized target centers across the practice arena (tests corners, center & edges)
_TARGET_POSITIONS: tuple[tuple[float, float], ...] = (
    (0.50, 0.50),
    (0.18, 0.24),
    (0.82, 0.24),
    (0.82, 0.76),
    (0.18, 0.76),
    (0.50, 0.22),
    (0.50, 0.78),
)


class _PracticeArena(QWidget):
    """Canvas with a 40x40 px click target + scroll/pause drill tracking speed, misses, and accidental clicks."""

    TARGET_SIZE = 40

    def __init__(self, on_stats_changed, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 310)
        self.setMouseTracking(True)
        self._on_stats_changed = on_stats_changed
        self.reset()

    def reset(self) -> None:
        self.phase: str = "click"  # "click" -> "scroll" -> "done"
        self.target_idx: int = 0
        self.hits: int = 0
        self.missed_clicks: int = 0
        self.accidental_clicks: int = 0
        self.scroll_events: int = 0
        self.hit_times_ms: list[float] = []
        self._target_shown_ts: float = time.perf_counter()
        self._last_feedback: str = "Move cursor onto the 40×40 cyan target and quick-pinch to click."
        self.update()
        self._on_stats_changed()

    def target_rect(self) -> QRectF:
        nx, ny = _TARGET_POSITIONS[self.target_idx % len(_TARGET_POSITIONS)]
        cx = max(36.0, min(self.width() - 36.0, nx * self.width()))
        cy = max(36.0, min(self.height() - 36.0, ny * self.height()))
        half = self.TARGET_SIZE / 2.0
        return QRectF(cx - half, cy - half, self.TARGET_SIZE, self.TARGET_SIZE)

    @property
    def avg_speed_ms(self) -> float:
        return (sum(self.hit_times_ms) / len(self.hit_times_ms)) if self.hit_times_ms else 0.0

    @property
    def click_accuracy_pct(self) -> float:
        total = self.hits + self.missed_clicks
        return (self.hits / total) * 100.0 if total > 0 else 100.0

    def record_external_click(self, pos: QPointF) -> None:
        """Process a click at widget coordinates `pos` (usable by both live mouse and unit tests)."""
        if self.phase == "scroll":
            self.accidental_clicks += 1
            self._last_feedback = "Accidental click during scroll drill! Use Two Fingers only."
            self.update()
            self._on_stats_changed()
            return
        if self.phase == "done":
            self.accidental_clicks += 1
            self.update()
            self._on_stats_changed()
            return

        rect = self.target_rect()
        if rect.contains(pos):
            dt_ms = (time.perf_counter() - self._target_shown_ts) * 1000.0
            self.hit_times_ms.append(dt_ms)
            self.hits += 1
            self.target_idx += 1
            if self.hits >= len(_TARGET_POSITIONS):
                self.phase = "scroll"
                self._last_feedback = "Great clicking! Now raise Two Fingers and scroll up & down here (3 times)."
            else:
                self._target_shown_ts = time.perf_counter()
                self._last_feedback = f"Hit! ({dt_ms:.0f} ms) — move to the next target."
        else:
            self.missed_clicks += 1
            self._last_feedback = "Missed target — pause slightly as you pinch so the cursor stays centered."
        self.update()
        self._on_stats_changed()

    def record_scroll_step(self) -> None:
        if self.phase != "scroll":
            return
        self.scroll_events += 1
        if self.scroll_events >= 3:
            self.phase = "done"
            self._last_feedback = "Practice complete! Review your speed, missed clicks, and accidental clicks below."
        else:
            self._last_feedback = f"Scrolling detected ({self.scroll_events}/3) — keep scrolling smoothly without clicking."
        self.update()
        self._on_stats_changed()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.record_external_click(event.position())
        super().mousePressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y() != 0:
            self.record_scroll_step()
        event.accept()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(QPen(QColor(COLORS["border"]), 1.2))
        p.setBrush(QColor("#090F1E"))
        p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 10, 10)

        if self.phase == "click":
            tr = self.target_rect()
            p.setPen(QPen(QColor(COLORS["accent_vision"]), 2.5))
            p.setBrush(QColor(34, 211, 238, 65))
            p.drawEllipse(tr)
            p.setBrush(QColor(COLORS["accent_fusion"]))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(tr.center(), 4.5, 4.5)
            p.setPen(QColor("#E2E8F0"))
            p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            p.drawText(
                QRectF(12, 10, r.width() - 24, 22),
                Qt.AlignmentFlag.AlignLeft,
                f"Target {self.hits + 1} / {len(_TARGET_POSITIONS)}  (40×40 px)",
            )
        elif self.phase == "scroll":
            p.setPen(QColor(COLORS["accent_vision"]))
            p.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
            p.drawText(r.adjusted(20, 0, -20, -30), Qt.AlignmentFlag.AlignCenter, f"Scroll Drill ({self.scroll_events}/3)")
            p.setPen(QColor(COLORS["text_secondary"]))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(
                r.adjusted(20, 44, -20, 0),
                Qt.AlignmentFlag.AlignCenter,
                "Raise Two Fingers and scroll up & down without clicking",
            )
        else:
            p.setPen(QColor(COLORS["accent_fusion"]))
            p.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
            p.drawText(r.adjusted(20, 0, -20, -20), Qt.AlignmentFlag.AlignCenter, "Practice Complete ✓")

        p.setPen(QColor(COLORS["text_secondary"]))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(QRectF(14, r.height() - 28, r.width() - 28, 22), Qt.AlignmentFlag.AlignCenter, self._last_feedback)
        p.end()


class GesturePracticeDialog(QDialog):
    """Short guided practice screen measuring speed, missed clicks, and accidental clicks."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle("Hand Gesture Practice — Speed & Accuracy Check")
        self.setMinimumSize(580, 460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel("Quick Hand-Control Practice")
        title.setObjectName("SectionTitle")
        sub = QLabel(
            "Point to move cursor onto each 40×40 px target, quick-pinch to click, then try Two-Finger Scroll. "
            "Make a fist anytime to reposition your hand without moving the cursor."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(sub)

        self.arena = _PracticeArena(self._refresh_stats, self)
        layout.addWidget(self.arena, 1)

        # Metrics bar
        stats_card = QFrame()
        stats_card.setObjectName("SubCard")
        s_row = QHBoxLayout(stats_card)
        s_row.setContentsMargins(12, 8, 12, 8)
        s_row.setSpacing(14)

        self.speed_lbl = QLabel("Avg Speed: —")
        self.accuracy_lbl = QLabel("Accuracy: 100%")
        self.missed_lbl = QLabel("Missed Clicks: 0")
        self.accidental_lbl = QLabel("Accidental Clicks: 0")
        for lbl in (self.speed_lbl, self.accuracy_lbl, self.missed_lbl, self.accidental_lbl):
            lbl.setStyleSheet("font-size: 12px; font-weight: 600;")
            s_row.addWidget(lbl, 1)
        layout.addWidget(stats_card)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        restart_btn = QPushButton("Restart")
        restart_btn.clicked.connect(self.arena.reset)
        close_btn = QPushButton("Done")
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(restart_btn)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self._refresh_stats()

    def _refresh_stats(self) -> None:
        if not hasattr(self, "arena") or not hasattr(self, "speed_lbl"):
            return
        a = self.arena
        self.speed_lbl.setText(f"Avg Speed: {a.avg_speed_ms:.0f} ms" if a.hit_times_ms else "Avg Speed: —")
        self.accuracy_lbl.setText(f"Accuracy: {a.click_accuracy_pct:.0f}% ({a.hits}/{len(_TARGET_POSITIONS)})")
        self.missed_lbl.setText(f"Missed Clicks: {a.missed_clicks}")
        self.accidental_lbl.setText(f"Accidental Clicks: {a.accidental_clicks}")
