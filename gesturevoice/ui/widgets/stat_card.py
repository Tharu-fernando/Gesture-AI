"""Compact KPI / modality status cards for the Dashboard overview strip."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from gesturevoice.theme import COLORS


class StatusMetricCard(QFrame):
    """Displays a concise status metric with colored accent indicator."""

    def __init__(
        self,
        label: str,
        value: str,
        detail: str,
        accent_color: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self._accent = accent_color

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        self.bar = QFrame()
        self.bar.setFixedWidth(4)
        self.bar.setStyleSheet(f"background-color: {accent_color}; border-radius: 2px;")
        layout.addWidget(self.bar)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)

        self.lbl_title = QLabel(label.upper())
        self.lbl_title.setStyleSheet(
            f"color: {COLORS['text_muted']}; font-size: 10px; font-weight: 700; letter-spacing: 0.6px;"
        )
        self.lbl_value = QLabel(value)
        self.lbl_value.setWordWrap(True)
        self.lbl_value.setStyleSheet("font-size: 14px; font-weight: 700;")
        self.lbl_detail = QLabel(detail)
        self.lbl_detail.setObjectName("MutedLabel")
        self.lbl_detail.setWordWrap(True)
        self.lbl_detail.setMinimumWidth(0)
        self.lbl_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        text_col.addWidget(self.lbl_title)
        text_col.addWidget(self.lbl_value)
        text_col.addWidget(self.lbl_detail)
        layout.addLayout(text_col, 1)

    def set_state(self, value: str, detail: str, accent_color: str | None = None) -> None:
        self.lbl_value.setText(value)
        self.lbl_detail.setText(detail)
        if accent_color:
            self._accent = accent_color
            self.bar.setStyleSheet(f"background-color: {accent_color}; border-radius: 2px;")
