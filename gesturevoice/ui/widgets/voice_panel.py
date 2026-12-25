"""Voice command engine panel with live animated waveform visualizer and transcript display."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.state import AppController
from gesturevoice.theme import COLORS


class _WaveformVisualizer(QWidget):
    """Smooth animated audio bar visualizer that bursts when a voice command is triggered."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(76)
        self.setMaximumHeight(92)
        self._active = True
        self._energy = 0.22
        self._live_mic_level = 0.0
        self._burst_until = 0.0
        self._bar_count = 32

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)
        self._timer.start()

    def set_listening(self, listening: bool) -> None:
        self._active = listening
        if not listening:
            self._live_mic_level = 0.0
        self.update()

    def set_audio_level(self, level: float) -> None:
        self._live_mic_level = max(0.0, min(1.0, float(level)))

    def pulse_speech(self, duration: float = 1.6) -> None:
        self._burst_until = time.perf_counter() + duration
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0B1120"))
        painter.drawRoundedRect(rect, 10, 10)

        now = time.perf_counter()
        in_burst = self._active and now < self._burst_until
        mic_boost = 0.20 + self._live_mic_level * 0.80 if self._active else 0.06
        target_energy = max(mic_boost, 0.92 if in_burst else 0.0)
        self._energy += (target_energy - self._energy) * 0.24

        pad_x = 16.0
        usable_w = rect.width() - pad_x * 2
        slot_w = usable_w / self._bar_count
        bar_w = max(3.0, slot_w * 0.56)
        mid_y = rect.center().y()
        max_h = rect.height() * 0.72

        grad = QLinearGradient(0, 0, rect.width(), 0)
        if self._active:
            grad.setColorAt(0.0, QColor("#22D3EE"))
            grad.setColorAt(0.5, QColor("#A78BFA"))
            grad.setColorAt(1.0, QColor("#34D399"))
        else:
            grad.setColorAt(0.0, QColor("#334155"))
            grad.setColorAt(1.0, QColor("#475569"))

        painter.setBrush(grad)

        for i in range(self._bar_count):
            norm = (i / (self._bar_count - 1)) * 2.0 - 1.0  # -1..1
            envelope = math.exp(-(norm * norm) * 2.2)
            wave = (
                0.55 * math.sin(now * (9.5 if in_burst else 3.8) + i * 0.55)
                + 0.45 * math.cos(now * 6.2 - i * 0.35)
            )
            amp = max(0.08, (0.38 + 0.62 * abs(wave)) * envelope * self._energy)
            h = max(4.0, amp * max_h)
            x = pad_x + i * slot_w + (slot_w - bar_w) / 2.0
            bar_rect = QRectF(x, mid_y - h / 2.0, bar_w, h)
            painter.drawRoundedRect(bar_rect, bar_w / 2.0, bar_w / 2.0)

        painter.end()


class VoiceEngineCard(QFrame):
    """Voice recognition status card with waveform, transcript bubble, push-to-talk, and text tester."""

    ptt_pressed = Signal()
    ptt_released = Signal()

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
        title = QLabel("Voice Engine")
        title.setObjectName("SectionTitle")
        self.subtitle = QLabel(controller.voice_state_label)
        self.subtitle.setObjectName("MutedLabel")
        self.subtitle.setMinimumWidth(0)
        self.subtitle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.engine_indicator_lbl = QLabel(controller.voice_engine_indicator)
        self.engine_indicator_lbl.setMinimumWidth(0)
        self.engine_indicator_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title_col.addWidget(title)
        title_col.addWidget(self.subtitle)
        title_col.addWidget(self.engine_indicator_lbl)
        header.addLayout(title_col, 1)

        btn_pad = "padding: 6px 10px; font-size: 12px;"
        self.ptt_btn = QPushButton("Hold to Speak")
        self.ptt_btn.setStyleSheet(btn_pad)
        self.ptt_btn.setToolTip(
            f"Hold this button (or press {controller.settings.ptt_hotkey} from any app) while speaking, then release."
        )
        self.ptt_btn.pressed.connect(self._on_ptt_pressed)
        self.ptt_btn.released.connect(self._on_ptt_released)

        self.mic_btn = QPushButton("Mic: On")
        self.mic_btn.setObjectName("VoiceButton")
        self.mic_btn.setStyleSheet(btn_pad)
        self.mic_btn.setCheckable(True)
        self.mic_btn.setChecked(controller.voice_enabled)
        self.mic_btn.clicked.connect(self._on_mic_toggled)
        header.addWidget(self.ptt_btn)
        header.addWidget(self.mic_btn)
        layout.addLayout(header)

        # Animated waveform
        self.waveform = _WaveformVisualizer(self)
        layout.addWidget(self.waveform)

        # Live transcript & matched action card
        transcript_box = QFrame()
        transcript_box.setObjectName("SubCard")
        t_layout = QVBoxLayout(transcript_box)
        t_layout.setContentsMargins(12, 10, 12, 10)
        t_layout.setSpacing(4)

        top_row = QHBoxLayout()
        heard_lbl = QLabel("LAST TRANSCRIPT")
        heard_lbl.setStyleSheet(f"color: {COLORS['accent_voice']}; font-size: 10px; font-weight: 700;")
        self.confidence_lbl = QLabel("Confidence: —")
        self.confidence_lbl.setObjectName("MutedLabel")
        top_row.addWidget(heard_lbl)
        top_row.addStretch()
        top_row.addWidget(self.confidence_lbl)
        t_layout.addLayout(top_row)

        self.transcript_lbl = QLabel('Waiting for voice command… try "Open Chrome"')
        self.transcript_lbl.setStyleSheet("font-size: 15px; font-weight: 600;")
        self.transcript_lbl.setWordWrap(True)
        t_layout.addWidget(self.transcript_lbl)

        self.action_lbl = QLabel("Matched Action: Ready")
        self.action_lbl.setStyleSheet(f"color: {COLORS['accent_fusion']}; font-size: 12px;")
        t_layout.addWidget(self.action_lbl)

        self.confidence_bar = QProgressBar()
        self.confidence_bar.setRange(0, 100)
        self.confidence_bar.setValue(0)
        self.confidence_bar.setTextVisible(False)
        self.confidence_bar.setFixedHeight(5)
        self.confidence_bar.setStyleSheet(
            f"""
            QProgressBar {{ background-color: #0B1120; border: none; border-radius: 2px; }}
            QProgressBar::chunk {{ background-color: {COLORS['accent_voice']}; border-radius: 2px; }}
            """
        )
        t_layout.addWidget(self.confidence_bar)
        layout.addWidget(transcript_box)

        # Custom voice phrase simulator input
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.voice_input = QLineEdit()
        self.voice_input.setMinimumWidth(0)
        self.voice_input.setPlaceholderText('Test command (e.g. "Open Chrome")...')
        self.voice_input.returnPressed.connect(self._send_custom_phrase)
        send_btn = QPushButton("Speak")
        send_btn.clicked.connect(self._send_custom_phrase)
        input_row.addWidget(self.voice_input, 1)
        input_row.addWidget(send_btn)
        layout.addLayout(input_row)

        # Wire controller signals
        controller.voice_enabled_changed.connect(self._sync_voice_state)
        controller.voice_command_detected.connect(self._on_voice_detected)
        controller.voice_status_changed.connect(self.on_voice_status)
        controller.voice_listening_state_changed.connect(self._on_listening_state_changed)
        controller.voice_engine_indicator_changed.connect(self._on_engine_indicator_changed)
        controller.ptt_hotkey_status_changed.connect(self._on_hotkey_status)
        controller.system_stopped.connect(self._on_system_stopped)
        controller.settings_changed.connect(self._sync_settings)
        self._on_listening_state_changed(controller.voice_state_key, controller.voice_state_label)
        self._on_engine_indicator_changed(controller.voice_engine_indicator, controller.voice_online_armed)

    def set_audio_level(self, level: float) -> None:
        self.waveform.set_audio_level(level)

    def set_ptt_active(self, active: bool) -> None:
        self.ptt_btn.setText("Listening..." if active else "Hold to Speak")

    def _on_ptt_pressed(self) -> None:
        self.ptt_btn.setText("Listening...")
        self.ptt_pressed.emit()

    def _on_ptt_released(self) -> None:
        self.ptt_btn.setText("Hold to Speak")
        self.ptt_released.emit()

    def on_hypothesis(self, text: str) -> None:
        self.waveform.pulse_speech(0.55)
        self.action_lbl.setText(text)
        self.action_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 12px;")

    def on_voice_status(self, status_text: str, is_live: bool) -> None:
        if not is_live:
            self.subtitle.setText(status_text)
        else:
            self._on_listening_state_changed(self.controller.voice_state_key, self.controller.voice_state_label)

    def _on_hotkey_status(self, ok: bool, message: str) -> None:
        if not ok and message:
            self.action_lbl.setText(message)
            self.action_lbl.setStyleSheet(f"color: {COLORS['accent_warning']}; font-size: 12px;")

    def _on_listening_state_changed(self, state_key: str, label: str) -> None:
        self.subtitle.setText(f"{label}  •  {self.controller.settings.voice_language}")
        is_actively_listening = state_key in ("listening", "processing")
        self.waveform.set_listening(is_actively_listening)
        if state_key == "muted":
            self.action_lbl.setText("Muted — voice processing stopped")
            self.action_lbl.setStyleSheet(f"color: {COLORS['accent_warning']}; font-size: 12px;")
        elif state_key == "loading":
            self.action_lbl.setText(label or "Loading voice model")
            self.action_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 12px;")
        elif state_key == "unavailable":
            self.action_lbl.setText(label)
            self.action_lbl.setStyleSheet(f"color: {COLORS['accent_danger']}; font-size: 12px;")
        elif state_key == "listening":
            self.action_lbl.setText("Listening...")
            self.action_lbl.setStyleSheet(f"color: {COLORS['accent_fusion']}; font-size: 12px;")
        elif state_key == "processing":
            self.action_lbl.setText("Processing...")
            self.action_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 12px;")

    def _on_engine_indicator_changed(self, text: str, is_online: bool) -> None:
        self.engine_indicator_lbl.setText(text)
        col = COLORS["accent_warning"] if is_online else COLORS["accent_fusion"]
        self.engine_indicator_lbl.setStyleSheet(f"color: {col}; font-size: 11px; font-weight: 600;")

    def _on_mic_toggled(self, checked: bool) -> None:
        self.controller.set_voice_enabled(checked)

    def _send_custom_phrase(self) -> None:
        phrase = self.voice_input.text().strip()
        if phrase:
            self.controller.trigger_voice_command(phrase, confidence=0.95)
            self.voice_input.clear()

    def _sync_voice_state(self, enabled: bool) -> None:
        self.mic_btn.blockSignals(True)
        self.mic_btn.setChecked(enabled)
        self.mic_btn.setText("Mic: On" if enabled else "Mic: Muted")
        self.mic_btn.blockSignals(False)
        self._on_listening_state_changed(self.controller.voice_state_key, self.controller.voice_state_label)

    def _on_voice_detected(self, transcript: str, action: str, confidence: float) -> None:
        pct = int(confidence * 100)
        self.waveform.pulse_speech(1.8)
        self.transcript_lbl.setText(f'“{transcript}”')
        self.confidence_lbl.setText(f"Confidence: {pct}%")
        self.confidence_bar.setValue(pct)
        self.action_lbl.setText(f"Matched Action: {action}")
        color = COLORS["accent_danger"] if "stop" in action.lower() else COLORS["accent_fusion"]
        self.action_lbl.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")

    def _on_system_stopped(self) -> None:
        self.action_lbl.setText("Matched Action: Current operation stopped")
        self.action_lbl.setStyleSheet(f"color: {COLORS['accent_danger']}; font-size: 12px; font-weight: 600;")

    def _sync_settings(self, settings) -> None:
        self.ptt_btn.setToolTip(
            f"Hold this button (or press {settings.ptt_hotkey} from any app) while speaking, then release."
        )
        self._on_listening_state_changed(self.controller.voice_state_key, self.controller.voice_state_label)
