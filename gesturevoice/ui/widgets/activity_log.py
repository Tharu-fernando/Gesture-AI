"""Live multimodal activity feed logging detected gestures, voice commands, and actions."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.models import ActivityEvent
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class ActivityLogCard(QFrame):
    """Real-time multimodal event feed table."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Live Activity Feed")
        title.setObjectName("SectionTitle")
        subtitle = QLabel("Chronological stream of camera gestures, voice commands, and fusion events")
        subtitle.setObjectName("MutedLabel")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col, 1)

        clear_btn = QPushButton("Clear Log")
        clear_btn.clicked.connect(self._clear_log)
        header.addWidget(clear_btn)
        layout.addLayout(header)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Time", "Modality", "Input / Trigger", "System Response", "Conf."])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(170)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setColumnWidth(2, 210)
        layout.addWidget(self.table, 1)

        # Populate any existing events
        for ev in reversed(controller.events):
            self._prepend_event(ev)

        controller.activity_logged.connect(self._prepend_event)

    def _prepend_event(self, event: ActivityEvent) -> None:
        self.table.insertRow(0)

        time_item = QTableWidgetItem(event.timestamp)
        time_item.setForeground(QColor(COLORS["text_muted"]))

        badge_text = event.modality.upper()
        mod_item = QTableWidgetItem(badge_text)
        mod_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        mod_color = {
            "gesture": COLORS["accent_vision"],
            "voice": COLORS["accent_voice"],
            "fusion": COLORS["accent_fusion"],
            "system": COLORS["text_secondary"],
        }.get(event.modality, COLORS["text_secondary"])
        mod_item.setForeground(QColor(mod_color))

        trigger_item = QTableWidgetItem(event.trigger)
        trigger_item.setForeground(QColor(COLORS["text_primary"]))

        action_item = QTableWidgetItem(event.action)
        status_color = {
            "executed": COLORS["accent_fusion"],
            "paused": COLORS["accent_warning"],
            "stopped": COLORS["accent_danger"],
            "info": COLORS["text_secondary"],
        }.get(event.status, COLORS["text_primary"])
        action_item.setForeground(QColor(status_color))

        conf_item = QTableWidgetItem(f"{int(event.confidence * 100)}%")
        conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        conf_item.setForeground(QColor(COLORS["text_secondary"]))

        self.table.setItem(0, 0, time_item)
        self.table.setItem(0, 1, mod_item)
        self.table.setItem(0, 2, trigger_item)
        self.table.setItem(0, 3, action_item)
        self.table.setItem(0, 4, conf_item)
        self.table.setRowHeight(0, 32)

        # Cap visible rows
        if self.table.rowCount() > 80:
            self.table.removeRow(self.table.rowCount() - 1)

    def _clear_log(self) -> None:
        self.controller.clear_events()
        self.table.setRowCount(0)
