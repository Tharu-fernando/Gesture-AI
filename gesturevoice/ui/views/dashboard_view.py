"""Main Live Control Center Dashboard view."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.widgets.activity_log import ActivityLogCard
from gesturevoice.ui.widgets.camera_view import CameraViewCard
from gesturevoice.ui.widgets.simulator_bar import SimulatorCard
from gesturevoice.ui.widgets.stat_card import StatusMetricCard
from gesturevoice.ui.widgets.voice_panel import VoiceEngineCard


class DashboardView(QWidget):
    """Primary live workspace: KPI strip, Webcam Feed + Voice Panel, Simulator, and Activity Feed."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        container = QWidget()
        scroll.setWidget(container)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(14)

        # --- Top KPI Status Strip ---
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)

        self.vision_card = StatusMetricCard(
            "Vision / Gestures",
            "Active",
            "Waiting for hand gesture",
            COLORS["accent_vision"],
        )
        self.voice_card = StatusMetricCard(
            "Voice Assistant",
            "Listening",
            "Microphone ready",
            COLORS["accent_voice"],
        )
        self.fusion_card = StatusMetricCard(
            "Multimodal Fusion",
            "Camera + Voice",
            "Both engines working together",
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

        # --- Interactive Mock Simulator ---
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

    def _on_camera_status(self, status_text: str, is_live: bool) -> None:
        self.camera_card.on_camera_status(status_text, is_live)
        self._refresh_kpis()

    def _refresh_kpis(self, *_args) -> None:
        c = self.controller

        # Vision KPI
        if not c.gesture_enabled:
            self.vision_card.set_state("Disabled", "Turn on in top bar", COLORS["text_muted"])
        elif c.gesture_paused:
            self.vision_card.set_state("Paused", "Open Palm pause active", COLORS["accent_warning"])
        else:
            cam_note = "Webcam live" if c.camera_live else "Standby / Demo mode"
            self.vision_card.set_state("Active", f"{cam_note} • {c.last_gesture}", COLORS["accent_vision"])

        # Voice KPI
        if not c.voice_enabled:
            self.voice_card.set_state("Muted", "Click Mic to resume", COLORS["accent_warning"])
        else:
            self.voice_card.set_state("Listening", c.last_voice, COLORS["accent_voice"])

        # Fusion KPI
        if c.gesture_enabled and not c.gesture_paused and c.voice_enabled:
            self.fusion_card.set_state("Synchronized", "Camera + Voice active together", COLORS["accent_fusion"])
        elif c.voice_enabled and (c.gesture_paused or not c.gesture_enabled):
            self.fusion_card.set_state("Voice-Only", "Gestures paused or off", COLORS["accent_voice"])
        elif c.gesture_enabled and not c.gesture_paused:
            self.fusion_card.set_state("Vision-Only", "Voice muted", COLORS["accent_vision"])
        else:
            self.fusion_card.set_state("Standby", "All input engines paused", COLORS["text_muted"])

        # Counter KPI
        mode_tag = "OS Control LIVE" if c.os_control_enabled else "Safe Preview mode"
        self.count_card.set_state(
            str(c.command_count),
            mode_tag,
            COLORS["accent_fusion"] if c.os_control_enabled else COLORS["accent_warning"],
        )
