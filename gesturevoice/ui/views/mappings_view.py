"""Gesture & Voice Command Mappings management view."""

from __future__ import annotations

import uuid

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.models import CommandMapping
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class _AddMappingDialog(QDialog):
    """Modal dialog to create a custom hand gesture or voice command mapping."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Gesture or Voice Mapping")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(10)

        self.modality_combo = QComboBox()
        self.modality_combo.addItems(["voice", "gesture"])

        self.trigger_input = QLineEdit()
        self.trigger_input.setPlaceholderText('e.g., Say "Open VS Code" or Victory Sign')

        self.action_input = QLineEdit()
        self.action_input.setPlaceholderText("e.g., Launches Visual Studio Code")

        self.category_combo = QComboBox()
        self.category_combo.addItems(["Apps", "Cursor", "Navigation", "Web", "Drawing", "Media", "System", "Safety", "General"])

        self.desc_input = QLineEdit()
        self.desc_input.setPlaceholderText("Short description of how this command behaves")

        form.addRow("Modality:", self.modality_combo)
        form.addRow("Trigger:", self.trigger_input)
        form.addRow("System Action:", self.action_input)
        form.addRow("Category:", self.category_combo)
        form.addRow("Description:", self.desc_input)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def build_mapping(self) -> CommandMapping | None:
        trigger = self.trigger_input.text().strip()
        action = self.action_input.text().strip()
        if not trigger or not action:
            return None
        modality = self.modality_combo.currentText()
        if modality == "voice" and not trigger.lower().startswith("say "):
            trigger = f'Say "{trigger}"'
        return CommandMapping(
            id=f"custom_{uuid.uuid4().hex[:8]}",
            modality="voice" if modality == "voice" else "gesture",
            trigger=trigger,
            action=action,
            description=self.desc_input.text().strip() or "Custom user command mapping.",
            category=self.category_combo.currentText(),
            enabled=True,
        )


class MappingsView(QWidget):
    """View and customize all GestureVoice hand gesture & voice command mappings."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(14)

        # Header
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Gesture & Voice Command Mappings")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Enable, test, or add hand gestures and spoken commands mapped to computer operations")
        subtitle.setObjectName("MutedLabel")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col, 1)

        add_btn = QPushButton("+ Add Mapping")
        add_btn.setObjectName("PrimaryButton")
        add_btn.clicked.connect(self._open_add_dialog)
        header.addWidget(add_btn)
        layout.addLayout(header)

        # Filter bar card
        filter_card = QFrame()
        filter_card.setObjectName("Card")
        f_layout = QHBoxLayout(filter_card)
        f_layout.setContentsMargins(14, 10, 14, 10)
        f_layout.setSpacing(10)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search gestures, phrases, or system actions...")
        self.search_input.textChanged.connect(self.refresh_table)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["All Modalities", "Hand Gestures Only", "Voice Commands Only"])
        self.filter_combo.currentIndexChanged.connect(self.refresh_table)

        f_layout.addWidget(self.search_input, 1)
        f_layout.addWidget(self.filter_combo)
        layout.addWidget(filter_card)

        # Compact feedback bar so Quick Test results & Preview/Mute notices are immediately visible
        self.test_feedback_lbl = QLabel("")
        self.test_feedback_lbl.setWordWrap(True)
        self.test_feedback_lbl.setVisible(False)
        self.test_feedback_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_surface']}; border: 1px solid {COLORS['border']}; "
            f"border-radius: 8px; padding: 8px 12px; font-size: 12px; color: {COLORS['text_primary']};"
        )
        layout.addWidget(self.test_feedback_lbl)

        # Mappings table
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Enabled", "Modality", "Your Action", "System Response", "Category", "Quick Test"]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setColumnWidth(2, 230)
        layout.addWidget(self.table, 1)

        controller.mappings_changed.connect(self.refresh_table)
        controller.voice_command_detected.connect(self._on_voice_feedback)
        self.refresh_table()

    def refresh_table(self) -> None:
        query = self.search_input.text().strip().lower()
        mode_idx = self.filter_combo.currentIndex()

        filtered: list[CommandMapping] = []
        for m in self.controller.mappings:
            if mode_idx == 1 and m.modality != "gesture":
                continue
            if mode_idx == 2 and m.modality != "voice":
                continue
            if query and query not in f"{m.trigger} {m.action} {m.description} {m.category}".lower():
                continue
            filtered.append(m)

        self.table.setRowCount(len(filtered))
        for row, m in enumerate(filtered):
            self.table.setRowHeight(row, 44)

            # Col 0: Enabled ON/OFF pill toggle
            chk_wrap = QWidget()
            chk_layout = QHBoxLayout(chk_wrap)
            chk_layout.setContentsMargins(6, 4, 6, 4)
            chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            toggle_btn = QPushButton("ON" if m.enabled else "OFF")
            toggle_btn.setCheckable(True)
            toggle_btn.setChecked(m.enabled)
            toggle_btn.setFixedSize(48, 24)
            toggle_btn.setStyleSheet(
                f"background-color: {'#065F46' if m.enabled else '#1E293B'}; "
                f"color: {'#6EE7B7' if m.enabled else '#94A3B8'}; "
                f"border: 1px solid {'#34D399' if m.enabled else '#334155'}; "
                "border-radius: 12px; font-size: 10px; font-weight: 700; padding: 0px;"
            )
            toggle_btn.toggled.connect(lambda state, mid=m.id: self.controller.set_mapping_enabled(mid, state))
            chk_layout.addWidget(toggle_btn)
            self.table.setCellWidget(row, 0, chk_wrap)

            # Col 1: Modality
            mod_item = QTableWidgetItem("GESTURE" if m.modality == "gesture" else "VOICE")
            mod_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            mod_item.setForeground(
                QColor(COLORS["accent_vision"] if m.modality == "gesture" else COLORS["accent_voice"])
            )
            self.table.setItem(row, 1, mod_item)

            # Col 2: Trigger
            trig_item = QTableWidgetItem(m.trigger)
            trig_item.setToolTip(m.description)
            self.table.setItem(row, 2, trig_item)

            # Col 3: Action
            act_item = QTableWidgetItem(m.action)
            act_item.setToolTip(m.description)
            self.table.setItem(row, 3, act_item)

            # Col 4: Category
            cat_item = QTableWidgetItem(m.category)
            cat_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            cat_item.setForeground(QColor(COLORS["text_secondary"]))
            self.table.setItem(row, 4, cat_item)

            # Col 5: Test button
            btn_wrap = QWidget()
            btn_layout = QHBoxLayout(btn_wrap)
            btn_layout.setContentsMargins(6, 4, 6, 4)
            btn_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            test_btn = QPushButton("Test")
            test_btn.setFixedWidth(68)
            test_btn.clicked.connect(lambda _=False, mapping=m: self._test_mapping(mapping))
            btn_layout.addWidget(test_btn)
            self.table.setCellWidget(row, 5, btn_wrap)

    _INTENT_TEST_PHRASES = {
        "v_web_search": "Search for hand gesture recognition",
        "v_open_website": "Open YouTube",
        "v_browser_nav": "Scroll down",
        "v_edit_cmds": "Undo",
        "v_ask_ai": "Tell me today's weather using ChatGPT",
        "v_open_app": "Open Calculator",
        "v_youtube_smart": "Search videos on YouTube about Python tutorial",
        "v_system_smart": "Volume up",
        "v_smart_qa": "What time is it",
        "v_catch_all": "latest space exploration news",
    }

    def _show_feedback(self, message: str, accent: str) -> None:
        self.test_feedback_lbl.setText(message)
        self.test_feedback_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_surface']}; border: 1px solid {accent}; "
            f"border-radius: 8px; padding: 8px 12px; font-size: 12px; color: {COLORS['text_primary']};"
        )
        self.test_feedback_lbl.setVisible(True)

    def _on_voice_feedback(self, transcript: str, action: str, _confidence: float) -> None:
        self._feedback_updated = True
        if not self.controller.os_control_enabled and action.startswith("[Preview]"):
            self._show_feedback(
                f'Voice "{transcript}" → {action}  (OS Control is in PREVIEW mode — click "OS Control: PREVIEW" in the top bar to switch to LIVE.)',
                COLORS["accent_warning"],
            )
        else:
            self._show_feedback(f'Voice "{transcript}" → {action}', COLORS["accent_fusion"])

    def _test_mapping(self, mapping: CommandMapping) -> None:
        if not mapping.enabled:
            self._show_feedback(
                f'"{mapping.trigger}" is turned OFF — toggle it ON in the left column first.',
                COLORS["accent_warning"],
            )
            return

        if mapping.modality == "gesture":
            self.controller.trigger_gesture(mapping.id, 0.96)
            if not self.controller.os_control_enabled:
                self._show_feedback(
                    f'Tested gesture "{mapping.trigger}" in PREVIEW mode — switch top bar to "OS Control: LIVE" for real OS actions.',
                    COLORS["accent_warning"],
                )
            else:
                self._show_feedback(f'Tested gesture "{mapping.trigger}" → {mapping.action}', COLORS["accent_vision"])
            return

        if not self.controller.voice_enabled:
            self._show_feedback(
                'Voice is turned OFF (muted) — click "Voice: OFF" in the top bar to enable voice actions.',
                COLORS["accent_warning"],
            )
            return

        if mapping.id in self._INTENT_TEST_PHRASES:
            phrase = self._INTENT_TEST_PHRASES[mapping.id]
        else:
            phrase = mapping.trigger.replace("Say ", "").replace("say ", "").strip('"').strip("'")
        self._feedback_updated = False
        self.controller.trigger_voice_command(phrase, 0.95)
        if not self._feedback_updated:
            if not self.controller.os_control_enabled:
                self._show_feedback(
                    f'Tested "{phrase}" in PREVIEW mode — click "OS Control: PREVIEW" in the top bar to switch to LIVE so it executes on Windows.',
                    COLORS["accent_warning"],
                )
            else:
                self._show_feedback(f'Triggered voice "{phrase}"', COLORS["accent_fusion"])

    def _open_add_dialog(self) -> None:
        dlg = _AddMappingDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            mapping = dlg.build_mapping()
            if mapping:
                self.controller.add_mapping(mapping)
