"""Hidden Developer Simulator page (moved off Dashboard; NEVER runs real OS mouse actions)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class DeveloperSimulatorView(QWidget):
    """Hidden Developer / QA simulator page (Ctrl+Shift+D).

    All gesture simulator buttons and 1-8 shortcuts run strictly with `simulate_only=True`
    so they NEVER move, click, or scroll the real Windows mouse.
    """

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        body = QWidget()
        scroll.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(14)

        title = QLabel("Developer Tools — Safe UI Simulator")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Hidden developer console (Ctrl+Shift+D). Simulator buttons and keys 1–8 test UI overlays and "
            "logs safely — they NEVER move, click, or scroll the real OS mouse."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(sub)

        card = QFrame()
        card.setObjectName("Card")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(16, 14, 16, 16)
        c_layout.setSpacing(12)

        cols = QHBoxLayout()
        cols.setSpacing(14)

        # Safe Simulated Hand Gestures (simulate_only=True!)
        g_box = QFrame()
        g_box.setObjectName("SubCard")
        g_layout = QVBoxLayout(g_box)
        g_hdr = QLabel("SIMULATED HAND GESTURES (NO REAL MOUSE)")
        g_hdr.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 11px; font-weight: 700;")
        g_layout.addWidget(g_hdr)

        g_grid = QGridLayout()
        g_grid.setSpacing(8)
        self.sim_gesture_buttons: list[QPushButton] = []
        gesture_items = [
            ("[1] Simulate Index Finger", "g_index_move", 0.97),
            ("[2] Simulate Pinch Click", "g_pinch_click", 0.96),
            ("[3] Simulate Two-Finger Scroll", "g_two_fingers_up", 0.94),
            ("[4] Simulate Open Palm Toggle", "g_open_palm", 0.99),
        ]
        for idx, (label, gid, conf) in enumerate(gesture_items):
            btn = QPushButton(label)
            btn.setObjectName("SimGestureBtn")
            btn.clicked.connect(
                lambda _=False, g=gid, c=conf: controller.trigger_gesture(g, c, simulate_only=True)
            )
            g_grid.addWidget(btn, idx // 2, idx % 2)
            self.sim_gesture_buttons.append(btn)
        g_layout.addLayout(g_grid)
        cols.addWidget(g_box, 1)

        # Voice command triggers
        v_box = QFrame()
        v_box.setObjectName("SubCard")
        v_layout = QVBoxLayout(v_box)
        v_hdr = QLabel("VOICE COMMAND TRIGGERS (TEXT)")
        v_hdr.setStyleSheet(f"color: {COLORS['accent_voice']}; font-size: 11px; font-weight: 700;")
        v_layout.addWidget(v_hdr)

        v_grid = QGridLayout()
        v_grid.setSpacing(8)
        voice_items = [
            ('[5] "Open Chrome"', "Open Chrome", 0.96),
            ('[6] "Take a screenshot"', "Take a screenshot", 0.95),
            ('[7] "Play music"', "Play music", 0.93),
            ('[8] "Stop"', "Stop", 0.99),
        ]
        for idx, (label, phrase, conf) in enumerate(voice_items):
            btn = QPushButton(label)
            btn.setObjectName("SimVoiceBtn")
            btn.clicked.connect(
                lambda _=False, p=phrase, c=conf: controller.trigger_voice_command(p, c, simulate_only=True)
            )
            v_grid.addWidget(btn, idx // 2, idx % 2)
        v_layout.addLayout(v_grid)
        cols.addWidget(v_box, 1)

        c_layout.addLayout(cols)
        layout.addWidget(card)
        layout.addStretch()

        # Keys 1-8 live ONLY on this hidden Developer page and NEVER trigger real OS actions
        shortcut_map = {
            "1": lambda: controller.trigger_gesture("g_index_move", 0.97, simulate_only=True),
            "2": lambda: controller.trigger_gesture("g_pinch_click", 0.96, simulate_only=True),
            "3": lambda: controller.trigger_gesture("g_two_fingers_up", 0.94, simulate_only=True),
            "4": lambda: controller.trigger_gesture("g_open_palm", 0.99, simulate_only=True),
            "5": lambda: controller.trigger_voice_command("Open Chrome", 0.96, simulate_only=True),
            "6": lambda: controller.trigger_voice_command("Take a screenshot", 0.95, simulate_only=True),
            "7": lambda: controller.trigger_voice_command("Play music", 0.93, simulate_only=True),
            "8": lambda: controller.trigger_voice_command("Stop", 0.99, simulate_only=True),
        }
        for key, fn in shortcut_map.items():
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda f=fn: self._run_if_not_typing(f))

    def _run_if_not_typing(self, fn) -> None:
        if isinstance(self.focusWidget(), QLineEdit):
            return
        fn()
