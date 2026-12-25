"""Main Live Control Center Dashboard view."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.health_monitor import DARK_CAMERA_MESSAGE, evaluate_unified_status
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.widgets.activity_log import ActivityLogCard
from gesturevoice.ui.widgets.camera_view import CameraViewCard
from gesturevoice.ui.widgets.simulator_bar import SimulatorCard
from gesturevoice.ui.widgets.stat_card import StatusMetricCard
from gesturevoice.ui.widgets.voice_panel import VoiceEngineCard


class DashboardView(QWidget):
    """Primary live workspace: KPI strip, Webcam Feed + Voice Panel, Guide Cards, and Activity Feed."""

    open_camera_settings_requested = Signal()

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self._scroll)

        container = QWidget()
        self._scroll.setWidget(container)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(18, 14, 18, 18)
        layout.setSpacing(12)

        # --- Truthful Hand Tracker Fallback / Dark Camera Warning Banner (hidden when OK) ---
        self.alert_banner = QFrame()
        self.alert_banner.setVisible(False)
        self.alert_banner.setStyleSheet(
            f"background-color: #451A03; border: 1px solid {COLORS['accent_warning']}; border-radius: 10px;"
        )
        ab_row = QHBoxLayout(self.alert_banner)
        ab_row.setContentsMargins(14, 8, 14, 8)
        ab_row.setSpacing(10)
        self.alert_banner_lbl = QLabel("")
        self.alert_banner_lbl.setWordWrap(True)
        self.alert_banner_lbl.setStyleSheet("color: #FEF3C7; font-size: 12px; font-weight: 600;")
        self.alert_retry_btn = QPushButton("Try again")
        self.alert_retry_btn.setObjectName("PrimaryButton")
        self.alert_retry_btn.clicked.connect(self._on_alert_action)
        ab_row.addWidget(self.alert_banner_lbl, 1)
        ab_row.addWidget(self.alert_retry_btn)
        self._alert_mode: str = ""
        layout.addWidget(self.alert_banner)

        # --- Top KPI Status Strip ---
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)

        self.vision_card = StatusMetricCard(
            "Vision / Gestures",
            "Starting...",
            "Starting camera...",
            COLORS["accent_vision"],
        )
        self.voice_card = StatusMetricCard(
            "Voice Assistant",
            "Starting...",
            "Starting microphone...",
            COLORS["accent_voice"],
        )
        self.fusion_card = StatusMetricCard(
            "System Status",
            "Starting...",
            "Checking camera and microphone",
            COLORS["accent_fusion"],
        )
        self.count_card = StatusMetricCard(
            "Commands Executed",
            "0",
            "Live gesture & voice actions",
            COLORS["accent_vision"],
        )

        for card in (self.vision_card, self.voice_card, self.fusion_card, self.count_card):
            kpi_row.addWidget(card, 1)
        layout.addLayout(kpi_row)

        # --- Middle Split: Live OpenCV Camera (left ~58%) + Voice Engine (right ~42%) ---
        mid_row = QHBoxLayout()
        mid_row.setSpacing(14)

        self.camera_card = CameraViewCard(controller, self)
        self.voice_panel = VoiceEngineCard(controller, self)

        mid_row.addWidget(self.camera_card, 14)
        mid_row.addWidget(self.voice_panel, 10)
        layout.addLayout(mid_row)

        # --- Live Hand Guide Cards ---
        self.simulator_card = SimulatorCard(controller, self)
        layout.addWidget(self.simulator_card)

        # --- Live Activity Log ---
        self.activity_card = ActivityLogCard(controller, self)
        layout.addWidget(self.activity_card)

        # Connect reactive KPI updates
        controller.gesture_enabled_changed.connect(self._refresh_kpis)
        controller.gesture_paused_changed.connect(self._refresh_kpis)
        controller.voice_enabled_changed.connect(self._refresh_kpis)
        controller.os_control_enabled_changed.connect(self._refresh_kpis)
        controller.gesture_detected.connect(self._refresh_kpis)
        controller.voice_command_detected.connect(self._refresh_kpis)
        controller.system_stopped.connect(self._refresh_kpis)
        controller.camera_status_changed.connect(self._on_camera_status)
        controller.voice_status_changed.connect(self._refresh_kpis)
        controller.voice_listening_state_changed.connect(self._refresh_kpis)
        controller.unified_status_changed.connect(self._refresh_kpis)
        controller.settings_changed.connect(self._refresh_kpis)
        self._refresh_kpis()

    def scroll_to_top(self) -> None:
        self._scroll.verticalScrollBar().setValue(0)

    def _on_alert_action(self) -> None:
        if self._alert_mode == "fallback":
            self.controller.request_hand_tracker_retry()
        elif self._alert_mode == "dark":
            self.open_camera_settings_requested.emit()

    def _on_camera_status(self, status_text: str, is_live: bool) -> None:
        self.camera_card.on_camera_status(status_text, is_live)
        self._refresh_kpis()

    def _refresh_kpis(self, *_args) -> None:
        c = self.controller
        unified = evaluate_unified_status(c)
        cam_c = unified.component("Camera")
        hand_c = unified.component("Hand Tracking")
        voice_c = unified.component("Voice")

        # Actionable warning banner for Hand Tracker Fallback (never silent!) or Dark Camera
        if c.hand_tracker_fallback and c.camera_enabled and c.gesture_enabled:
            reason = c.hand_tracker_error or "MediaPipe hand model failed to load."
            self._alert_mode = "fallback"
            self.alert_banner_lbl.setText(
                f"Hand Tracking Warning — Running {c.vision_engine_name}: {reason}"
            )
            self.alert_retry_btn.setText("Try again")
            self.alert_banner.setVisible(True)
        elif c.camera_too_dark and c.camera_live:
            self._alert_mode = "dark"
            self.alert_banner_lbl.setText(DARK_CAMERA_MESSAGE)
            self.alert_retry_btn.setText("Camera Settings")
            self.alert_banner.setVisible(True)
        else:
            self._alert_mode = ""
            self.alert_banner.setVisible(False)

        # Vision KPI (strictly matches unified status)
        level_col = {
            "Starting": "#60A5FA",
            "OK": COLORS["accent_vision"],
            "Off": COLORS["text_muted"],
            "Warning": COLORS["accent_warning"],
            "Error": COLORS["accent_danger"],
        }
        if hand_c is not None and cam_c is not None:
            if not c.camera_enabled:
                self.vision_card.set_state("Off", "Camera turned off", COLORS["text_muted"])
            elif cam_c.level == "Error":
                self.vision_card.set_state("Error", cam_c.detail, COLORS["accent_danger"])
            elif cam_c.level == "Starting":
                self.vision_card.set_state("Starting...", "Starting camera...", "#60A5FA")
            elif not c.gesture_enabled:
                self.vision_card.set_state("Off", "Turn on in top bar", COLORS["text_muted"])
            elif c.gesture_paused:
                self.vision_card.set_state("Paused", "Hold Open Palm to resume", COLORS["accent_warning"])
            elif cam_c.level == "Warning":
                self.vision_card.set_state("Too Dark", DARK_CAMERA_MESSAGE, COLORS["accent_warning"])
            elif hand_c.level == "Warning":
                self.vision_card.set_state("Fallback", c.vision_engine_name, COLORS["accent_warning"])
            else:
                self.vision_card.set_state("OK", f"{c.vision_engine_name} • {c.last_gesture}", COLORS["accent_vision"])

        # Voice KPI (strictly matches unified status — never OK if Mic is Error/Starting)
        if voice_c is not None:
            if voice_c.level == "Off":
                self.voice_card.set_state("Muted", "Voice is off", COLORS["text_muted"])
            elif voice_c.level == "Starting":
                self.voice_card.set_state("Starting...", "Starting microphone...", "#60A5FA")
            elif voice_c.level == "Error":
                self.voice_card.set_state("Error", voice_c.detail, COLORS["accent_danger"])
            elif voice_c.level == "Warning":
                self.voice_card.set_state("Warning", voice_c.detail, COLORS["accent_warning"])
            elif c.voice_state_key == "listening":
                self.voice_card.set_state("Listening", c.last_voice, COLORS["accent_fusion"])
            elif c.voice_state_key == "processing":
                self.voice_card.set_state("Processing", c.last_voice, COLORS["accent_vision"])
            else:
                self.voice_card.set_state(c.voice_state_label, c.last_voice, COLORS["accent_voice"])

        # System / Fusion KPI (matches top bar unified pill)
        self.fusion_card.set_state(
            unified.top_bar_text.replace("● ", ""),
            unified.problem_summary or "All active components healthy",
            level_col.get(unified.top_bar_level, COLORS["accent_fusion"]),
        )

        # Counter KPI
        mode_tag = "OS Control LIVE" if c.os_control_enabled else "Safe Preview mode"
        self.count_card.set_state(
            str(c.command_count),
            mode_tag,
            COLORS["accent_fusion"] if c.os_control_enabled else COLORS["accent_warning"],
        )
