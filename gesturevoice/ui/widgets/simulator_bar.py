"""Live Hand Gesture Guide Cards for the Dashboard.

Each card lights up when the camera actually sees that gesture, shows 'Done ✓' ONLY after
the real OS action has executed, and clicking a card opens a helpful 'How to' tip — NEVER
running any mouse action.
"""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.gesture_engine import HandTrackingResult
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.practice_dialog import GesturePracticeDialog


_GESTURE_TIPS: dict[str, tuple[str, str, str]] = {
    "g_index_move": (
        "[1] Index Finger — Move Cursor",
        "Touchpad-style relative movement",
        "Point naturally with your index finger and move your hand like a laptop touchpad: "
        "slow movement gives fine precision, a quick flick crosses the whole screen in under 0.5s. "
        "Make a closed fist anytime to stop the cursor and reposition your hand with zero jump.",
    ),
    "g_pinch_click": (
        "[2] Thumb + Index Pinch — Click / Drag",
        "Click • Double-click • Drag • Right-click",
        "• Quick pinch & release = Left click (cursor locks on target so it won't drift).\n"
        "• Two quick pinches = Double-click.\n"
        "• Pinch, hold & move = Drag (release to drop).\n"
        "• Thumb + Middle finger pinch = Right-click.",
    ),
    "g_two_fingers_up": (
        "[3] Two Fingers — Scroll Up & Down",
        "Smooth proportional scrolling",
        "Raise your index and middle fingers together and slide them up to scroll up, or down to scroll down. "
        "Scroll speed follows your hand speed smoothly and locks out cursor movement and accidental clicks.",
    ),
    "g_open_palm": (
        "[4] Open Palm — Pause / Resume",
        "Hold steady ~0.5s to toggle",
        "Hold an open palm steady facing the camera for half a second until the progress ring fills. "
        "It toggles strictly once per hold, and waving your hand past the camera will never trigger it.",
    ),
}


class _LiveGuideCard(QFrame):
    """Single clickable live gesture guide card (clicking shows How-To tip only; never moves/clicks mouse)."""

    clicked = Signal(str)

    def __init__(self, gesture_key: str, title: str, subtitle: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.gesture_key = gesture_key
        self._lit = False
        self._done_until = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setObjectName("SubCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #F1F5F9;")
        self.badge_lbl = QLabel("Ready")
        self.badge_lbl.setStyleSheet(f"font-size: 10px; font-weight: 700; color: {COLORS['text_muted']};")
        top.addWidget(self.title_lbl, 1)
        top.addWidget(self.badge_lbl)
        layout.addLayout(top)

        self.sub_lbl = QLabel(subtitle)
        self.sub_lbl.setStyleSheet(f"font-size: 11px; color: {COLORS['text_secondary']};")
        layout.addWidget(self.sub_lbl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setVisible(gesture_key == "g_open_palm")
        layout.addWidget(self.progress_bar)

        self._apply_style()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.gesture_key)
        super().mousePressEvent(event)

    def set_seen(self, seen: bool, progress: float = 0.0) -> None:
        self._lit = seen
        if self.gesture_key == "g_open_palm":
            self.progress_bar.setValue(int(max(0.0, min(1.0, progress)) * 100))
        self.refresh_state()

    def mark_done(self, action_text: str = "") -> None:
        self._done_until = time.perf_counter() + 1.4
        if action_text:
            self.sub_lbl.setText(action_text[:46])
        self.refresh_state()

    def refresh_state(self) -> None:
        now = time.perf_counter()
        if now < self._done_until:
            self.badge_lbl.setText("Done ✓")
            self.badge_lbl.setStyleSheet(f"font-size: 10px; font-weight: 800; color: {COLORS['accent_fusion']};")
        elif self._lit:
            self.badge_lbl.setText("Detected")
            self.badge_lbl.setStyleSheet(f"font-size: 10px; font-weight: 800; color: {COLORS['accent_vision']};")
        else:
            self.badge_lbl.setText("Ready")
            self.badge_lbl.setStyleSheet(f"font-size: 10px; font-weight: 600; color: {COLORS['text_muted']};")
        self._apply_style()

    def _apply_style(self) -> None:
        now = time.perf_counter()
        if now < self._done_until:
            border = COLORS["accent_fusion"]
            bg = "rgba(52, 211, 153, 0.12)"
        elif self._lit:
            border = COLORS["accent_vision"]
            bg = "rgba(34, 211, 238, 0.14)"
        else:
            border = COLORS["border"]
            bg = "#0E1629"
        self.setStyleSheet(
            f"QFrame#SubCard {{ background-color: {bg}; border: 1.4px solid {border}; border-radius: 10px; }}"
        )


class SimulatorCard(QFrame):
    """Dashboard Live Hand Gesture Guide Panel (replaces old simulator buttons on the Dashboard)."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("Card")
        self._last_hand_seen_ts: float = 0.0
        self._too_dark: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)

        # Header with clear ACTIVE / PAUSED pill + Practice button
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Live Hand Controls — Guide Cards")
        title.setObjectName("SectionTitle")
        self.status_hint_lbl = QLabel(
            "Cards light up when your camera sees each gesture. Click any card for a quick How-To tip."
        )
        self.status_hint_lbl.setObjectName("MutedLabel")
        title_col.addWidget(title)
        title_col.addWidget(self.status_hint_lbl)
        header.addLayout(title_col, 1)

        self.active_state_pill = QLabel("ACTIVE")
        self.active_state_pill.setFixedHeight(26)
        header.addWidget(self.active_state_pill)

        self.practice_btn = QPushButton("Practice Gestures")
        self.practice_btn.setObjectName("PrimaryButton")
        self.practice_btn.setToolTip("Open short practice screen to test cursor speed, clicks & scrolling")
        self.practice_btn.clicked.connect(self._open_practice_dialog)
        header.addWidget(self.practice_btn)
        layout.addLayout(header)

        # Four live gesture guide cards
        grid = QGridLayout()
        grid.setSpacing(10)
        self.guide_cards: dict[str, _LiveGuideCard] = {}
        order = ("g_index_move", "g_pinch_click", "g_two_fingers_up", "g_open_palm")
        for idx, key in enumerate(order):
            t_txt, sub_txt, _tip = _GESTURE_TIPS[key]
            card = _LiveGuideCard(key, t_txt, sub_txt, self)
            card.clicked.connect(self._show_tip)
            grid.addWidget(card, idx // 2, idx % 2)
            self.guide_cards[key] = card
        layout.addLayout(grid)

        # Inline "How to" tip drawer (shown when user clicks any card — never triggers mouse!)
        self.tip_box = QFrame()
        self.tip_box.setObjectName("SubCard")
        tip_layout = QVBoxLayout(self.tip_box)
        tip_layout.setContentsMargins(12, 8, 12, 8)
        tip_layout.setSpacing(3)
        self.tip_title_lbl = QLabel("How to use Hand Control")
        self.tip_title_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 11px; font-weight: 700;")
        self.tip_body_lbl = QLabel(
            "Click any gesture card above for a tip. Move with Index Finger like a touchpad; make a fist to reposition."
        )
        self.tip_body_lbl.setWordWrap(True)
        self.tip_body_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        tip_layout.addWidget(self.tip_title_lbl)
        tip_layout.addWidget(self.tip_body_lbl)
        layout.addWidget(self.tip_box)

        # Decay timer so 'Done ✓' and 'No hand found' update smoothly
        self._tick = QTimer(self)
        self._tick.setInterval(250)
        self._tick.timeout.connect(self._on_tick)
        self._tick.start()

        controller.hand_tracked.connect(self._on_hand_tracked)
        controller.gesture_action_executed.connect(self._on_action_executed)
        controller.gesture_paused_changed.connect(self._sync_status_pill)
        controller.gesture_enabled_changed.connect(self._sync_status_pill)
        self._sync_status_pill()

    def _show_tip(self, gesture_key: str) -> None:
        info = _GESTURE_TIPS.get(gesture_key)
        if not info:
            return
        title, _sub, body = info
        self.tip_title_lbl.setText(f"How to: {title}")
        self.tip_body_lbl.setText(body)

    def _open_practice_dialog(self) -> None:
        dlg = GesturePracticeDialog(self.controller, self)
        dlg.exec()

    def _canonical_card_key(self, gesture_id: str) -> str:
        if gesture_id in ("g_pinch_click", "g_double_click", "g_right_click", "g_pinch_drag"):
            return "g_pinch_click"
        if gesture_id in ("g_two_fingers_up", "g_two_fingers_side"):
            return "g_two_fingers_up"
        return gesture_id

    def _on_hand_tracked(self, result: HandTrackingResult) -> None:
        self._too_dark = bool(result.frame_too_dark)
        if result.hand_present:
            self._last_hand_seen_ts = time.perf_counter()
        active_key = self._canonical_card_key(result.gesture_id) if result.hand_present else ""
        for key, card in self.guide_cards.items():
            prog = result.palm_hold_progress if key == "g_open_palm" else 0.0
            card.set_seen(key == active_key, progress=prog)
        self._update_helpful_message()

    def _on_action_executed(self, gesture_id: str, action_msg: str) -> None:
        key = self._canonical_card_key(gesture_id)
        card = self.guide_cards.get(key)
        if card is not None:
            card.mark_done(action_msg)

    def _sync_status_pill(self, *_args) -> None:
        c = self.controller
        if not c.gesture_enabled:
            self.active_state_pill.setText("OFF")
            self.active_state_pill.setStyleSheet(
                "background-color: #1E293B; color: #94A3B8; padding: 4px 12px; border-radius: 11px; font-size: 11px; font-weight: 700;"
            )
        elif c.gesture_paused:
            self.active_state_pill.setText("PAUSED — hold open palm to resume")
            self.active_state_pill.setStyleSheet(
                f"background-color: #451A03; color: {COLORS['accent_warning']}; "
                "padding: 4px 12px; border-radius: 11px; font-size: 11px; font-weight: 700;"
            )
        else:
            self.active_state_pill.setText("ACTIVE")
            self.active_state_pill.setStyleSheet(
                f"background-color: #064E3B; color: {COLORS['accent_fusion']}; "
                "padding: 4px 12px; border-radius: 11px; font-size: 11px; font-weight: 700;"
            )
        self._update_helpful_message()

    def _update_helpful_message(self) -> None:
        c = self.controller
        if not c.gesture_enabled:
            self.status_hint_lbl.setText("Hand control is OFF — enable Gestures in the top bar.")
            return
        if c.gesture_paused:
            self.status_hint_lbl.setText("Paused - hold open palm to resume")
            return
        if self._too_dark:
            self.status_hint_lbl.setText("Too dark — add more light on your hand for accurate tracking.")
            return
        if c.camera_live and (self._last_hand_seen_ts == 0.0 or (time.perf_counter() - self._last_hand_seen_ts) > 0.7):
            self.status_hint_lbl.setText("No hand found — hold one hand comfortably in front of the camera.")
            return
        self.status_hint_lbl.setText("Hand tracking ACTIVE — click any card for a How-To tip.")

    def _on_tick(self) -> None:
        for card in self.guide_cards.values():
            card.refresh_state()
        self._update_helpful_message()
