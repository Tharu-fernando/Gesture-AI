"""Interactive mock trigger panel for testing every GestureVoice gesture and voice action."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class SimulatorCard(QFrame):
    """Provides 1-click mock gesture, voice, and multimodal fusion triggers."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(12)

        # Header
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Quick Action Triggers & Test Console")
        title.setObjectName("SectionTitle")
        subtitle = QLabel("Test any gesture or voice command manually — keyboard shortcuts 1–8 also work (Esc = Stop)")
        subtitle.setObjectName("MutedLabel")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col, 1)

        fusion_btn = QPushButton("Simulate Camera + Voice Fusion")
        fusion_btn.setObjectName("FusionButton")
        fusion_btn.setToolTip('Triggers Index Finger + "Take a screenshot" together')
        fusion_btn.clicked.connect(controller.trigger_fusion_demo)
        header.addWidget(fusion_btn)
        layout.addLayout(header)

        # Two columns: Hand Gestures (left) | Voice Commands (right)
        cols = QHBoxLayout()
        cols.setSpacing(14)

        # --- Hand Gestures group ---
        g_box = QFrame()
        g_box.setObjectName("SubCard")
        g_layout = QVBoxLayout(g_box)
        g_layout.setContentsMargins(12, 10, 12, 12)
        g_layout.setSpacing(8)

        g_hdr = QLabel("HAND GESTURES  (CAMERA)")
        g_hdr.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 11px; font-weight: 700;")
        g_layout.addWidget(g_hdr)

        g_grid = QGridLayout()
        g_grid.setSpacing(8)
        gesture_buttons = [
            ("[1] Index Finger\nMove mouse cursor", "g_index_move", 0.97),
            ("[2] Thumb + Index Pinch\nMouse click", "g_pinch_click", 0.96),
            ("[3] Two Fingers Upward\nScroll up", "g_two_fingers_up", 0.94),
            ("[4] Open Palm\nPause / Resume gestures", "g_open_palm", 0.99),
        ]
        for idx, (label, gid, conf) in enumerate(gesture_buttons):
            btn = QPushButton(label)
            btn.setObjectName("SimGestureBtn")
            btn.setMinimumWidth(0)
            btn.clicked.connect(lambda _=False, g=gid, c=conf: controller.trigger_gesture(g, c))
            g_grid.addWidget(btn, idx // 2, idx % 2)
        g_layout.addLayout(g_grid)
        cols.addWidget(g_box, 1)

        # --- Voice Commands group ---
        v_box = QFrame()
        v_box.setObjectName("SubCard")
        v_layout = QVBoxLayout(v_box)
        v_layout.setContentsMargins(12, 10, 12, 12)
        v_layout.setSpacing(8)

        v_hdr = QLabel("VOICE COMMANDS  (MICROPHONE)")
        v_hdr.setStyleSheet(f"color: {COLORS['accent_voice']}; font-size: 11px; font-weight: 700;")
        v_layout.addWidget(v_hdr)

        v_grid = QGridLayout()
        v_grid.setSpacing(8)
        voice_buttons = [
            ('[5] "Open Chrome"\nOpens Google Chrome', "Open Chrome", 0.96),
            ('[6] "Take a screenshot"\nCaptures the screen', "Take a screenshot", 0.95),
            ('[7] "Play music"\nOpens music player', "Play music", 0.93),
            ('[8] "Stop"\nStops current operation', "Stop", 0.99),
        ]
        for idx, (label, phrase, conf) in enumerate(voice_buttons):
            btn = QPushButton(label)
            btn.setObjectName("SimVoiceBtn")
            btn.setMinimumWidth(0)
            btn.clicked.connect(lambda _=False, p=phrase, c=conf: controller.trigger_voice_command(p, c))
            v_grid.addWidget(btn, idx // 2, idx % 2)
        v_layout.addLayout(v_grid)
        cols.addWidget(v_box, 1)

        layout.addLayout(cols)
