"""Settings & calibration view for Vision, Voice, Fusion, and Floating HUD preferences."""

from __future__ import annotations

import threading
from typing import Callable

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.ptt_hotkey import PTT_HOTKEY_PRESETS
from gesturevoice.services.speech_engines import (
    OFFLINE_MODEL_CATALOG,
    ONLINE_BACKUP_PROVIDER,
    download_language_model,
    is_language_available_offline,
)
from gesturevoice.services.virtual_microphone import (
    VirtualMicStatus,
    list_physical_microphones,
    list_virtual_audio_outputs,
)
from gesturevoice.services.voice_intents import AI_ASSISTANTS, SEARCH_ENGINES
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.views.health_view import SystemHealthView


class _OfflineModelDownloadThread(QThread):
    """Downloads and SHA-256 verifies an optional Vosk language model off the UI thread."""

    progress = Signal(int, int)            # (downloaded_bytes, total_bytes)
    completed = Signal(bool, str, str)     # (ok, language, message)

    def __init__(self, language: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = language
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        ok, msg, _path = download_language_model(
            self._language,
            progress_cb=lambda done, total: self.progress.emit(done, total),
            cancel_event=self._cancel_event,
        )
        self.completed.emit(ok, self._language, msg)


class SettingsView(QWidget):
    """Settings & Calibration + Help & Diagnostics tabbed view."""

    def __init__(
        self,
        controller: AppController,
        get_workers_fn: Callable[[], tuple[object | None, object | None]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        s = controller.settings

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            f"QTabWidget::pane {{ border: 1px solid {COLORS['border']}; border-radius: 10px; background: {COLORS['bg_root']}; top: -1px; }}"
            f"QTabBar::tab {{ background: {COLORS['bg_surface']}; color: {COLORS['text_secondary']}; "
            f"border: 1px solid {COLORS['border_subtle']}; border-bottom: none; "
            f"padding: 7px 16px; margin-right: 4px; border-top-left-radius: 8px; border-top-right-radius: 8px; font-weight: 600; }}"
            f"QTabBar::tab:selected {{ background: {COLORS['bg_card']}; color: {COLORS['accent_vision']}; border-color: {COLORS['border']}; border-bottom: 2px solid {COLORS['accent_vision']}; }}"
        )
        outer.addWidget(self.tabs, 1)

        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        body = QWidget()
        self._scroll.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 14, 16, 18)
        layout.setSpacing(12)

        title = QLabel("System Settings & Calibration")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Tune webcam source, gesture smoothing, voice listener options, and Mini HUD appearance")
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # --- Vision & Camera Card ---
        self.cam_card = QFrame()
        cam_card = self.cam_card
        cam_card.setObjectName("Card")
        cam_layout = QVBoxLayout(cam_card)
        cam_layout.setContentsMargins(16, 14, 16, 16)
        cam_layout.setSpacing(10)

        cam_title = QLabel("Vision & Webcam Configuration")
        cam_title.setObjectName("SectionTitle")
        cam_layout.addWidget(cam_title)

        cam_form = QFormLayout()
        cam_form.setSpacing(12)

        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 5)
        self.camera_index_spin.setValue(s.camera_index)
        self.camera_index_spin.valueChanged.connect(lambda v: controller.update_settings(camera_index=v))

        self.mirror_chk = QCheckBox("Mirror webcam feed horizontally (natural selfie view)")
        self.mirror_chk.setChecked(s.mirror_camera)
        self.mirror_chk.toggled.connect(lambda v: controller.update_settings(mirror_camera=v))

        self.overlay_chk = QCheckBox("Show HUD reticle, FPS badge, and gesture overlay on camera")
        self.overlay_chk.setChecked(s.show_overlay_hud)
        self.overlay_chk.toggled.connect(lambda v: controller.update_settings(show_overlay_hud=v))

        self.cursor_speed_slider, cursor_speed_row = self._make_slider(s.cursor_speed, "%")
        self.cursor_speed_slider.valueChanged.connect(lambda v: controller.update_settings(cursor_speed=v))

        self.cursor_precision_slider, cursor_prec_row = self._make_slider(s.cursor_precision, "%")
        self.cursor_precision_slider.valueChanged.connect(lambda v: controller.update_settings(cursor_precision=v))

        self.pinch_sens_slider, pinch_sens_row = self._make_slider(s.pinch_sensitivity, "%")
        self.pinch_sens_slider.valueChanged.connect(lambda v: controller.update_settings(pinch_sensitivity=v))

        self.scroll_speed_slider, scroll_speed_row = self._make_slider(s.scroll_speed, "%")
        self.scroll_speed_slider.valueChanged.connect(lambda v: controller.update_settings(scroll_speed=v))

        self.sens_slider, sens_row = self._make_slider(s.gesture_sensitivity, "%")
        self.sens_slider.valueChanged.connect(lambda v: controller.update_settings(gesture_sensitivity=v))

        self.smooth_slider, smooth_row = self._make_slider(s.cursor_smoothing, "%")
        self.smooth_slider.valueChanged.connect(lambda v: controller.update_settings(cursor_smoothing=v))

        # Optional MediaPipe .task model picker (upgrades OpenCV fallback -> MediaPipe 21-pt AI)
        model_wrap = QWidget()
        model_row = QHBoxLayout(model_wrap)
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(8)
        self.model_input = QLineEdit(s.mediapipe_model_path)
        self.model_input.setPlaceholderText("Optional: path to MediaPipe hand_landmarker.task (else OpenCV Tracker)")
        self.model_input.setReadOnly(True)
        browse_btn = QPushButton("Browse .task...")
        browse_btn.clicked.connect(self._browse_model)
        model_row.addWidget(self.model_input, 1)
        model_row.addWidget(browse_btn)

        self.small_hand_chk = QCheckBox("Small-Hand Boost — zoom in to detect small or far-away hands")
        self.small_hand_chk.setToolTip(
            "When no hand is found in the full frame, re-check a zoomed crop around where the hand was last "
            "seen (or the left/right halves). Helps children's hands and users sitting far from the webcam."
        )
        self.small_hand_chk.setChecked(s.small_hand_boost)
        self.small_hand_chk.toggled.connect(lambda v: controller.update_settings(small_hand_boost=v))

        self.natural_swipe_chk = QCheckBox("Natural swipe — page content follows your hand (touchscreen style)")
        self.natural_swipe_chk.setToolTip(
            "Off: sliding two fingers right scrolls right. On: sliding right drags the content right (scrolls left)."
        )
        self.natural_swipe_chk.setChecked(s.natural_swipe)
        self.natural_swipe_chk.toggled.connect(lambda v: controller.update_settings(natural_swipe=v))

        self.draw_mode_combo = QComboBox()
        self.draw_mode_combo.addItems(["Auto (when Paint is active)", "Always on", "Off"])
        self.draw_mode_combo.setCurrentText(s.draw_mode)
        self.draw_mode_combo.setToolTip(
            "Draw Mode gestures: point = move pen, pinch & hold = draw, three fingers held = undo, "
            "two fingers = scroll, open palm = pause."
        )
        self.draw_mode_combo.currentTextChanged.connect(lambda v: controller.update_settings(draw_mode=v))

        cam_form.addRow("Camera Device Index:", self.camera_index_spin)
        cam_form.addRow("Preview Orientation:", self.mirror_chk)
        cam_form.addRow("Vision HUD Overlay:", self.overlay_chk)
        cam_form.addRow("Cursor Speed:", cursor_speed_row)
        cam_form.addRow("Precision:", cursor_prec_row)
        cam_form.addRow("Pinch Sensitivity:", pinch_sens_row)
        cam_form.addRow("Scroll Speed:", scroll_speed_row)
        cam_form.addRow("Detection Sensitivity:", sens_row)
        cam_form.addRow("Draw Smoothing:", smooth_row)
        cam_form.addRow("Small Hands:", self.small_hand_chk)
        cam_form.addRow("Sideways Swipe:", self.natural_swipe_chk)
        cam_form.addRow("Paint Draw Mode:", self.draw_mode_combo)
        cam_form.addRow("MediaPipe Model:", model_wrap)
        cam_layout.addLayout(cam_form)
        layout.addWidget(cam_card)

        # --- Voice Engine Card ---
        self.voice_card = QFrame()
        voice_card = self.voice_card
        voice_card.setObjectName("Card")
        voice_layout = QVBoxLayout(voice_card)
        voice_layout.setContentsMargins(16, 14, 16, 16)
        voice_layout.setSpacing(10)

        voice_title = QLabel("Voice Command Engine")
        voice_title.setObjectName("SectionTitle")
        voice_layout.addWidget(voice_title)

        voice_form = QFormLayout()
        voice_form.setSpacing(12)

        self._download_thread: _OfflineModelDownloadThread | None = None

        self.lang_combo = QComboBox()
        self._populate_language_combo(s.voice_language)
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)

        # Optional offline language model downloader (HTTPS + SHA-256 verified)
        dl_wrap = QWidget()
        dl_col = QVBoxLayout(dl_wrap)
        dl_col.setContentsMargins(0, 0, 0, 0)
        dl_col.setSpacing(6)
        dl_row = QHBoxLayout()
        dl_row.setContentsMargins(0, 0, 0, 0)
        dl_row.setSpacing(8)
        self.model_status_lbl = QLabel("")
        self.model_status_lbl.setWordWrap(True)
        self.download_model_btn = QPushButton("Download Offline Model")
        self.download_model_btn.clicked.connect(self._start_model_download)
        self.cancel_download_btn = QPushButton("Cancel")
        self.cancel_download_btn.setVisible(False)
        self.cancel_download_btn.clicked.connect(self._cancel_model_download)
        dl_row.addWidget(self.model_status_lbl, 1)
        dl_row.addWidget(self.download_model_btn)
        dl_row.addWidget(self.cancel_download_btn)
        self.download_progress = QProgressBar()
        self.download_progress.setRange(0, 100)
        self.download_progress.setVisible(False)
        self.download_progress.setFixedHeight(8)
        dl_col.addLayout(dl_row)
        dl_col.addWidget(self.download_progress)

        self.voice_engine_combo = QComboBox()
        self.voice_engine_combo.addItem("Offline (private)", "offline_private")
        self.voice_engine_combo.addItem(
            f"Offline first, online backup ({ONLINE_BACKUP_PROVIDER})",
            "offline_then_online_backup",
        )
        idx_eng = self.voice_engine_combo.findData(s.voice_engine_mode)
        self.voice_engine_combo.setCurrentIndex(idx_eng if idx_eng >= 0 else 0)
        self.voice_engine_combo.currentIndexChanged.connect(self._on_voice_engine_changed)

        self.engine_status_lbl = QLabel(controller.voice_engine_indicator)
        self.engine_status_lbl.setWordWrap(True)
        controller.voice_engine_indicator_changed.connect(self._on_engine_indicator_changed)

        # Online Backup API Key (Windows Credential Manager — never stored in plain text)
        online_key_wrap = QWidget()
        online_key_row = QHBoxLayout(online_key_wrap)
        online_key_row.setContentsMargins(0, 0, 0, 0)
        online_key_row.setSpacing(8)
        self.online_speech_key_input = QLineEdit()
        self.online_speech_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.online_speech_key_input.setPlaceholderText(
            "Saved in Windows Credential Manager ✓ (enter a new key to replace)"
            if controller.online_speech_key_saved
            else "Optional: OpenAI API key (stored securely in Windows Credential Manager)"
        )
        save_online_key_btn = QPushButton("Save Key")
        save_online_key_btn.clicked.connect(self._save_online_speech_key)
        clear_online_key_btn = QPushButton("Remove")
        clear_online_key_btn.clicked.connect(self._clear_online_speech_key)
        online_key_row.addWidget(self.online_speech_key_input, 1)
        online_key_row.addWidget(save_online_key_btn)
        online_key_row.addWidget(clear_online_key_btn)

        self.online_backup_note_lbl = QLabel("")
        self.online_backup_note_lbl.setWordWrap(True)

        self.activation_combo = QComboBox()
        self.activation_combo.addItem("Push-to-Talk (Default — Hold to Speak)", "push_to_talk")
        self.activation_combo.addItem("Wake Word (Local Offline Detection)", "wake_word")
        self.activation_combo.addItem("Always Listening (Continuous Mic)", "always_listening")
        idx_act = self.activation_combo.findData(s.voice_activation_mode)
        self.activation_combo.setCurrentIndex(idx_act if idx_act >= 0 else 0)
        self.activation_combo.currentIndexChanged.connect(self._on_activation_mode_changed)

        self.activation_warning_lbl = QLabel(
            "⚠ Privacy notice: Always Listening continuously monitors your microphone locally. "
            'Voice audio stays on this PC in "Offline (private)" mode, or is sent to '
            f"{ONLINE_BACKUP_PROVIDER} only as a fallback if you explicitly opt into online backup."
        )
        self.activation_warning_lbl.setWordWrap(True)
        self.activation_warning_lbl.setStyleSheet(
            f"color: {COLORS['accent_warning']}; font-size: 11px; font-weight: 600;"
        )

        self.ptt_hotkey_combo = QComboBox()
        self.ptt_hotkey_combo.setEditable(True)
        self.ptt_hotkey_combo.addItems(PTT_HOTKEY_PRESETS)
        self.ptt_hotkey_combo.setCurrentText(s.ptt_hotkey)
        self.ptt_hotkey_combo.setToolTip(
            "Global Push-to-Talk hotkey (works while PowerPoint, Zoom, Discord, or any app is focused). "
            "Press Enter or select a preset to apply."
        )
        self.ptt_hotkey_combo.activated.connect(self._on_ptt_hotkey_changed)
        if self.ptt_hotkey_combo.lineEdit() is not None:
            self.ptt_hotkey_combo.lineEdit().editingFinished.connect(self._on_ptt_hotkey_changed)

        self.ptt_hotkey_status_lbl = QLabel("")
        self.ptt_hotkey_status_lbl.setWordWrap(True)
        controller.ptt_hotkey_status_changed.connect(self._on_ptt_hotkey_status)

        self.wake_input = QLineEdit(s.wake_word)
        self.wake_input.textChanged.connect(lambda v: controller.update_settings(wake_word=v))

        self.voice_conf_slider, voice_conf_row = self._make_slider(s.voice_confidence_threshold, "%")
        self.voice_conf_slider.valueChanged.connect(
            lambda v: controller.update_settings(voice_confidence_threshold=v)
        )

        self.mic_combo = QComboBox()
        self.mic_combo.addItem("Auto (Best WASAPI Microphone)", "")
        for dev in list_physical_microphones():
            self.mic_combo.addItem(f"{dev.name} ({dev.host_api})", dev.name)
        idx_mic = self.mic_combo.findData(s.mic_device_name)
        if idx_mic >= 0:
            self.mic_combo.setCurrentIndex(idx_mic)
        self.mic_combo.currentIndexChanged.connect(
            lambda _i: controller.update_settings(mic_device_name=str(self.mic_combo.currentData() or ""))
        )

        self.audio_enh_chk = QCheckBox("Enable Internal Audio Enhancement (Voice Commands & Speech Recognition)")
        self.audio_enh_chk.setChecked(s.audio_enhancement_enabled)
        self.audio_enh_chk.toggled.connect(lambda v: controller.update_settings(audio_enhancement_enabled=v))

        self.noise_sup_chk = QCheckBox("Background Noise Removal & Mic Noise Suppression")
        self.noise_sup_chk.setChecked(s.audio_noise_suppression)
        self.noise_sup_chk.toggled.connect(lambda v: controller.update_settings(audio_noise_suppression=v))

        self.kbd_red_chk = QCheckBox("Keyboard Sound Reduction (suppress mechanical clicks & false VAD)")
        self.kbd_red_chk.setChecked(s.audio_keyboard_reduction)
        self.kbd_red_chk.toggled.connect(lambda v: controller.update_settings(audio_keyboard_reduction=v))

        self.voice_clarity_chk = QCheckBox("Voice Clarity Enhancement (85 Hz high-pass, speech EQ & limiter)")
        self.voice_clarity_chk.setChecked(s.audio_voice_clarity)
        self.voice_clarity_chk.toggled.connect(lambda v: controller.update_settings(audio_voice_clarity=v))

        self.virtual_mic_chk = QCheckBox("Enable External Virtual Microphone Output (Discord / Zoom / Meet / Teams)")
        self.virtual_mic_chk.setChecked(s.virtual_mic_enabled)
        self.virtual_mic_chk.toggled.connect(lambda v: controller.update_settings(virtual_mic_enabled=v))

        self.virtual_audio_combo = QComboBox()
        virtual_devs = list_virtual_audio_outputs()
        if virtual_devs:
            for vdev in virtual_devs:
                self.virtual_audio_combo.addItem(f"{vdev.name}  →  Mic: {vdev.paired_mic_name}", vdev.name)
            idx_v = self.virtual_audio_combo.findData(s.virtual_audio_output_device)
            if idx_v >= 0:
                self.virtual_audio_combo.setCurrentIndex(idx_v)
        else:
            self.virtual_audio_combo.addItem("No virtual audio driver installed (install VB-CABLE)", "")
        self.virtual_audio_combo.currentIndexChanged.connect(
            lambda _i: controller.update_settings(
                virtual_audio_output_device=str(self.virtual_audio_combo.currentData() or "")
            )
        )

        self.virtual_mic_status_lbl = QLabel("")
        self.virtual_mic_status_lbl.setWordWrap(True)
        controller.virtual_mic_status_changed.connect(self._on_virtual_mic_status)
        self._on_virtual_mic_status(controller.virtual_mic_status)

        voice_form.addRow("Voice Activation:", self.activation_combo)
        voice_form.addRow("", self.activation_warning_lbl)
        voice_form.addRow("Push-to-Talk Hotkey:", self.ptt_hotkey_combo)
        voice_form.addRow("Hotkey Status:", self.ptt_hotkey_status_lbl)
        voice_form.addRow("Wake Word Phrase:", self.wake_input)
        voice_form.addRow("Physical Microphone:", self.mic_combo)
        voice_form.addRow("Speech Engine:", self.voice_engine_combo)
        voice_form.addRow("Active Privacy Mode:", self.engine_status_lbl)
        voice_form.addRow("Online Backup Key:", online_key_wrap)
        voice_form.addRow("", self.online_backup_note_lbl)
        voice_form.addRow("Recognition Language:", self.lang_combo)
        voice_form.addRow("Offline Model:", dl_wrap)
        voice_form.addRow("Min Voice Confidence:", voice_conf_row)
        voice_form.addRow("Internal Audio DSP:", self.audio_enh_chk)
        voice_form.addRow("Noise Suppression:", self.noise_sup_chk)
        voice_form.addRow("Keyboard Reduction:", self.kbd_red_chk)
        voice_form.addRow("Voice Clarity:", self.voice_clarity_chk)
        voice_form.addRow("Virtual Microphone:", self.virtual_mic_chk)
        voice_form.addRow("Virtual Audio Output:", self.virtual_audio_combo)
        voice_form.addRow("Virtual Mic Status:", self.virtual_mic_status_lbl)
        voice_layout.addLayout(voice_form)
        self._sync_activation_ui(s.voice_activation_mode)
        self._sync_online_backup_ui()
        self._sync_language_model_ui(s.voice_language)
        self._on_engine_indicator_changed(controller.voice_engine_indicator, controller.voice_online_armed)
        if controller.ptt_hotkey_message:
            self._on_ptt_hotkey_status(True, controller.ptt_hotkey_message)
        layout.addWidget(voice_card)

        # --- Web Search & Browsing Card ---
        web_card = QFrame()
        web_card.setObjectName("Card")
        web_layout = QVBoxLayout(web_card)
        web_layout.setContentsMargins(16, 14, 16, 16)
        web_layout.setSpacing(10)

        web_title = QLabel("Web Search & Browsing (Voice)")
        web_title.setObjectName("SectionTitle")
        web_layout.addWidget(web_title)

        web_form = QFormLayout()
        web_form.setSpacing(12)

        self.search_engine_combo = QComboBox()
        self.search_engine_combo.addItems(list(SEARCH_ENGINES.keys()))
        self.search_engine_combo.setCurrentText(s.web_search_engine)
        self.search_engine_combo.currentTextChanged.connect(
            lambda v: controller.update_settings(web_search_engine=v)
        )

        self.browser_combo = QComboBox()
        self.browser_combo.addItems(["System default", "Google Chrome", "Microsoft Edge", "Mozilla Firefox", "Brave"])
        self.browser_combo.setCurrentText(s.web_browser)
        self.browser_combo.currentTextChanged.connect(lambda v: controller.update_settings(web_browser=v))

        self.ai_provider_combo = QComboBox()
        self.ai_provider_combo.addItems(
            [
                "Auto (DeepSeek / Anthropic)",
                "DeepSeek (deepseek-chat)",
                "Anthropic (Claude)",
            ]
        )
        self.ai_provider_combo.setCurrentText(s.ai_provider)
        self.ai_provider_combo.currentTextChanged.connect(lambda v: controller.update_settings(ai_provider=v))

        self.ai_combo = QComboBox()
        self.ai_combo.addItems([name for name, _ in AI_ASSISTANTS.values()])
        self.ai_combo.setCurrentText(s.ai_assistant)
        self.ai_combo.currentTextChanged.connect(lambda v: controller.update_settings(ai_assistant=v))

        self.ai_mode_combo = QComboBox()
        self.ai_mode_combo.addItems(["Speak answer only", "Open chat + speak answer", "Open chat only"])
        self.ai_mode_combo.setCurrentText(s.ai_answer_mode)
        self.ai_mode_combo.currentTextChanged.connect(lambda v: controller.update_settings(ai_answer_mode=v))

        # DeepSeek API Key row
        ds_wrap = QWidget()
        ds_row = QHBoxLayout(ds_wrap)
        ds_row.setContentsMargins(0, 0, 0, 0)
        ds_row.setSpacing(8)
        self.deepseek_key_input = QLineEdit()
        self.deepseek_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.deepseek_key_input.setPlaceholderText(
            "Saved ✓ (enter a new key to replace)"
            if controller.deepseek_key_saved
            else "sk-... (from platform.deepseek.com)"
        )
        save_ds_btn = QPushButton("Save Key")
        save_ds_btn.clicked.connect(self._save_deepseek_key)
        clear_ds_btn = QPushButton("Remove")
        clear_ds_btn.clicked.connect(self._clear_deepseek_key)
        ds_row.addWidget(self.deepseek_key_input, 1)
        ds_row.addWidget(save_ds_btn)
        ds_row.addWidget(clear_ds_btn)

        # Anthropic API Key row
        key_wrap = QWidget()
        key_row = QHBoxLayout(key_wrap)
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(8)
        self.ai_key_input = QLineEdit()
        self.ai_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.ai_key_input.setPlaceholderText(
            "Saved ✓ (enter a new key to replace)" if controller.ai_key_saved else "sk-ant-... (from console.anthropic.com)"
        )
        save_key_btn = QPushButton("Save Key")
        save_key_btn.clicked.connect(self._save_ai_key)
        clear_key_btn = QPushButton("Remove")
        clear_key_btn.clicked.connect(self._clear_ai_key)
        key_row.addWidget(self.ai_key_input, 1)
        key_row.addWidget(save_key_btn)
        key_row.addWidget(clear_key_btn)

        self.city_input = QLineEdit(s.ai_city)
        self.city_input.setPlaceholderText("Optional, e.g. Colombo — used for weather & local questions")
        self.city_input.textChanged.connect(lambda v: controller.update_settings(ai_city=v))

        self.speech_rate_slider, rate_row = self._make_slider(s.speech_rate, "", minimum=-5, maximum=5)
        self.speech_rate_slider.valueChanged.connect(lambda v: controller.update_settings(speech_rate=v))

        self.confirm_chk = QCheckBox("Speak aloud what I did after voice commands (e.g. \"Opening the Bro Code YouTube channel\")")
        self.confirm_chk.setChecked(s.speak_confirmations)
        self.confirm_chk.toggled.connect(lambda v: controller.update_settings(speak_confirmations=v))

        catch_map = controller.find_mapping("v_catch_all")
        self.catch_all_chk = QCheckBox("Fallback web search for unrecognized speech (off by default — uses Smart Q&A instead)")
        self.catch_all_chk.setChecked(bool(catch_map and catch_map.enabled))
        self.catch_all_chk.setToolTip(
            "Off by default so the assistant answers questions intelligently instead of opening random Google tabs."
        )
        self.catch_all_chk.toggled.connect(lambda v: controller.set_mapping_enabled("v_catch_all", v))

        web_form.addRow("Action Feedback:", self.confirm_chk)
        web_form.addRow("Unrecognized Speech:", self.catch_all_chk)
        web_form.addRow("AI Brain Provider:", self.ai_provider_combo)
        web_form.addRow("DeepSeek API Key:", ds_wrap)
        web_form.addRow("Anthropic API Key:", key_wrap)
        web_form.addRow("Default Search Engine:", self.search_engine_combo)
        web_form.addRow("AI Questions:", self.ai_mode_combo)
        web_form.addRow("Your City:", self.city_input)
        web_form.addRow("Voice Speed:", rate_row)
        web_form.addRow('"Ask AI" Assistant:', self.ai_combo)
        web_form.addRow("Open Pages In:", self.browser_combo)
        web_layout.addLayout(web_form)

        web_help = QLabel(
            'Just say it: "Today\'s weather" · "Cricket score" · "Who won the World Cup" · "Open Spotify" · '
            '"Open Word" — no key mapping needed\n'
            'Search: "Search for pizza near me" · "Search YouTube for lo-fi music" · "Google weather tomorrow" · '
            '"Play cooking videos on YouTube"\n'
            'Ask AI: "Tell me today\'s weather using ChatGPT" · "Ask ChatGPT for a pasta recipe" · '
            '"Ask Claude to explain black holes" · "Ask AI …"\n'
            'Open sites: "Open YouTube" · "Go to GitHub" · "Open Gmail" · "Go to bbc.co.uk"\n'
            'Browse: "Go back" · "Go forward" · "Refresh" · "New tab" · "Close tab" · "Next tab" · '
            '"Scroll down" · "Zoom in" · "Full screen"\n'
            "Spoken answers: questions to ChatGPT / Claude / AI are also answered by Claude (with live web "
            "search) and read aloud. Say \"Stop\" to interrupt. Needs an Anthropic API key (saved only in your "
            "AppData folder) or the ANTHROPIC_API_KEY environment variable; API usage is billed to that key.\n"
            "Free-form searches, dictation, and commands run offline on your PC with the bundled Vosk speech model."
        )
        web_help.setObjectName("MutedLabel")
        web_help.setWordWrap(True)
        web_layout.addWidget(web_help)
        layout.addWidget(web_card)

        # --- Fusion & Mini HUD Card ---
        hud_card = QFrame()
        hud_card.setObjectName("Card")
        hud_layout = QVBoxLayout(hud_card)
        hud_layout.setContentsMargins(16, 14, 16, 16)
        hud_layout.setSpacing(10)

        hud_title = QLabel("Multimodal Fusion & Mini Floating HUD")
        hud_title.setObjectName("SectionTitle")
        hud_layout.addWidget(hud_title)

        hud_form = QFormLayout()
        hud_form.setSpacing(12)

        self.fusion_combo = QComboBox()
        self.fusion_combo.addItems(
            [
                "Simultaneous (Camera + Voice)",
                "Voice Priority (Pause gestures while speaking)",
                "Gesture Priority (Ignore voice during drag/scroll)",
            ]
        )
        self.fusion_combo.setCurrentText(s.fusion_mode)
        self.fusion_combo.currentTextChanged.connect(lambda v: controller.update_settings(fusion_mode=v))

        self.opacity_slider, opacity_row = self._make_slider(s.hud_opacity, "%", minimum=55, maximum=100)
        self.opacity_slider.valueChanged.connect(lambda v: controller.update_settings(hud_opacity=v))

        self.stop_hotkey_combo = QComboBox()
        self.stop_hotkey_combo.setEditable(True)
        self.stop_hotkey_combo.addItems(["Ctrl+Alt+X", "Ctrl+Alt+Z", "Ctrl+Alt+End", "Ctrl+Alt+Pause"])
        self.stop_hotkey_combo.setCurrentText(s.stop_hotkey)
        self.stop_hotkey_combo.setToolTip(
            "Global Emergency Stop hotkey (works while any app is focused). Releases all mouse buttons & keys and pauses gestures + voice."
        )
        self.stop_hotkey_combo.activated.connect(self._on_stop_hotkey_changed)
        if self.stop_hotkey_combo.lineEdit() is not None:
            self.stop_hotkey_combo.lineEdit().editingFinished.connect(self._on_stop_hotkey_changed)

        hud_form.addRow("Fusion Coordination:", self.fusion_combo)
        hud_form.addRow("Floating HUD Opacity:", opacity_row)
        hud_form.addRow("Emergency Stop Hotkey:", self.stop_hotkey_combo)
        hud_layout.addLayout(hud_form)
        layout.addWidget(hud_card)

        layout.addStretch()

        self.health_view = SystemHealthView(
            controller,
            get_workers_fn=get_workers_fn,
            parent=self,
        )
        self.tabs.addTab(self._scroll, "Settings && Calibration")
        self.tabs.addTab(self.health_view, "Help && Diagnostics")
        self.tabs.currentChanged.connect(self._on_tab_changed)

    def _on_tab_changed(self, idx: int) -> None:
        if idx == 1:
            self.health_view.refresh_metrics()
            self.health_view.scroll_to_top()
        else:
            self._scroll.verticalScrollBar().setValue(0)

    def open_tab(self, idx: int) -> None:
        if 0 <= idx < self.tabs.count():
            self.tabs.setCurrentIndex(idx)
            self._on_tab_changed(idx)

    def scroll_to_top(self) -> None:
        self._scroll.verticalScrollBar().setValue(0)
        self.health_view.scroll_to_top()

    def focus_section(self, section: str) -> None:
        """Jump straight to the relevant Settings card from a Help & Diagnostics fix button."""
        self.tabs.setCurrentIndex(0)
        target_map = {
            "camera": (self.cam_card, self.camera_index_spin),
            "mic": (self.voice_card, self.mic_combo),
            "voice": (self.voice_card, self.voice_engine_combo),
        }
        pair = target_map.get(section)
        if pair is not None:
            card, widget = pair
            self._scroll.ensureWidgetVisible(card, 0, 24)
            self._scroll.ensureWidgetVisible(widget, 0, 24)
            widget.setFocus()

    def _on_activation_mode_changed(self, _idx: int) -> None:
        mode = str(self.activation_combo.currentData() or "push_to_talk")
        self._sync_activation_ui(mode)
        self.controller.update_settings(voice_activation_mode=mode)

    def _populate_language_combo(self, selected_lang: str) -> None:
        self.lang_combo.blockSignals(True)
        self.lang_combo.clear()
        for lang, spec in OFFLINE_MODEL_CATALOG.items():
            if is_language_available_offline(lang):
                label = f"{lang} — Offline ready"
            else:
                label = f"{lang} — Unavailable offline (Download ~{spec.approx_mb} MB)"
            self.lang_combo.addItem(label, lang)
        idx = self.lang_combo.findData(selected_lang)
        self.lang_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.lang_combo.blockSignals(False)

    def _on_language_changed(self, _idx: int) -> None:
        lang = str(self.lang_combo.currentData() or "English (US)")
        self._sync_language_model_ui(lang)
        self.controller.update_settings(voice_language=lang)

    def _sync_language_model_ui(self, lang: str) -> None:
        spec = OFFLINE_MODEL_CATALOG.get(lang)
        downloading = self._download_thread is not None and self._download_thread.isRunning()
        if is_language_available_offline(lang):
            self.model_status_lbl.setText(f"Offline model ready on this PC ({lang}).")
            self.model_status_lbl.setStyleSheet(f"color: {COLORS['accent_fusion']}; font-size: 11px; font-weight: 600;")
            self.download_model_btn.setVisible(False)
        elif spec is not None:
            self.model_status_lbl.setText(
                f"Unavailable offline — download the {spec.approx_mb} MB Vosk model ({spec.licence}) "
                "over HTTPS to use this language offline. GestureVoice will never switch to online silently."
            )
            self.model_status_lbl.setStyleSheet(f"color: {COLORS['accent_warning']}; font-size: 11px; font-weight: 600;")
            self.download_model_btn.setVisible(not downloading)
            self.download_model_btn.setEnabled(not downloading)
        else:
            self.model_status_lbl.setText("Unavailable offline.")
            self.download_model_btn.setVisible(False)

    def _start_model_download(self) -> None:
        if self._download_thread is not None and self._download_thread.isRunning():
            return
        lang = str(self.lang_combo.currentData() or "English (US)")
        self.download_model_btn.setVisible(False)
        self.cancel_download_btn.setVisible(True)
        self.download_progress.setValue(0)
        self.download_progress.setVisible(True)
        self.model_status_lbl.setText(f"Downloading offline model for {lang} over HTTPS...")
        self.model_status_lbl.setStyleSheet(f"color: {COLORS['accent_vision']}; font-size: 11px; font-weight: 600;")

        t = _OfflineModelDownloadThread(lang, parent=self)
        t.progress.connect(self._on_model_download_progress)
        t.completed.connect(self._on_model_download_completed)
        self._download_thread = t
        t.start()

    def _cancel_model_download(self) -> None:
        if self._download_thread is not None and self._download_thread.isRunning():
            self._download_thread.cancel()
            self.model_status_lbl.setText("Cancelling download...")

    def _on_model_download_progress(self, downloaded: int, total: int) -> None:
        if total > 0:
            pct = min(100, int(downloaded * 100 / total))
            self.download_progress.setValue(pct)
            mb_done = downloaded / (1024 * 1024)
            mb_tot = total / (1024 * 1024)
            self.model_status_lbl.setText(f"Downloading offline model... {mb_done:.1f} / {mb_tot:.1f} MB ({pct}%)")
        else:
            mb_done = downloaded / (1024 * 1024)
            self.model_status_lbl.setText(f"Downloading offline model... {mb_done:.1f} MB")

    def _on_model_download_completed(self, ok: bool, language: str, message: str) -> None:
        self.cancel_download_btn.setVisible(False)
        self.download_progress.setVisible(False)
        self._download_thread = None
        current_lang = str(self.lang_combo.currentData() or self.controller.settings.voice_language)
        self._populate_language_combo(current_lang)
        self._sync_language_model_ui(current_lang)
        if ok:
            self.controller.notify_offline_model_downloaded(language)
        else:
            self.model_status_lbl.setText(message)
            self.model_status_lbl.setStyleSheet(f"color: {COLORS['accent_danger']}; font-size: 11px; font-weight: 600;")

    def _sync_online_backup_ui(self) -> None:
        has_key = self.controller.online_speech_key_saved
        model = self.voice_engine_combo.model()
        if model is not None and hasattr(model, "item"):
            item = model.item(1)
            if item is not None:
                item.setEnabled(has_key)
        if has_key:
            self.online_backup_note_lbl.setText(
                f"API key stored in Windows Credential Manager. Online backup ({ONLINE_BACKUP_PROVIDER}) "
                "only runs if you select it above and only when offline recognition is unsure."
            )
            self.online_backup_note_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        else:
            self.online_backup_note_lbl.setText(
                f'Online backup is disabled because no {ONLINE_BACKUP_PROVIDER} key is saved. '
                'Save your own key above (stored in Windows Credential Manager) to unlock it.'
            )
            self.online_backup_note_lbl.setStyleSheet(f"color: {COLORS['accent_warning']}; font-size: 11px;")
            if self.voice_engine_combo.currentData() == "offline_then_online_backup":
                self.voice_engine_combo.blockSignals(True)
                self.voice_engine_combo.setCurrentIndex(0)
                self.voice_engine_combo.blockSignals(False)

    def _on_voice_engine_changed(self, _idx: int) -> None:
        mode = str(self.voice_engine_combo.currentData() or "offline_private")
        if mode == "offline_then_online_backup":
            if not self.controller.online_speech_key_saved:
                self.voice_engine_combo.blockSignals(True)
                self.voice_engine_combo.setCurrentIndex(0)
                self.voice_engine_combo.blockSignals(False)
                self._sync_online_backup_ui()
                return
            if not self.controller.settings.online_backup_consented:
                reply = QMessageBox.question(
                    self,
                    "Enable Online Speech Backup?",
                    (
                        f"When online backup is enabled, voice audio will be sent to {ONLINE_BACKUP_PROVIDER} "
                        "ONLY when offline speech recognition on this PC is unsure.\n\n"
                        "Your API key is kept in Windows Credential Manager and usage is billed to your account.\n\n"
                        "Do you want to enable online speech backup?"
                    ),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    self.voice_engine_combo.blockSignals(True)
                    self.voice_engine_combo.setCurrentIndex(0)
                    self.voice_engine_combo.blockSignals(False)
                    return
                self.controller.update_settings(
                    online_backup_consented=True,
                    voice_engine_mode="offline_then_online_backup",
                )
                return
        self.controller.update_settings(voice_engine_mode=mode)

    def _on_engine_indicator_changed(self, text: str, is_online: bool) -> None:
        self.engine_status_lbl.setText(text)
        col = COLORS["accent_warning"] if is_online else COLORS["accent_fusion"]
        self.engine_status_lbl.setStyleSheet(f"color: {col}; font-size: 12px; font-weight: 700;")

    def _save_online_speech_key(self) -> None:
        key = self.online_speech_key_input.text().strip()
        if not key:
            return
        ok = self.controller.set_online_speech_key(key)
        self.online_speech_key_input.clear()
        if ok:
            self.online_speech_key_input.setPlaceholderText(
                "Saved in Windows Credential Manager ✓ (enter a new key to replace)"
            )
        else:
            self.online_backup_note_lbl.setText(
                "Could not save key to Windows Credential Manager. Online backup remains disabled."
            )
            self.online_backup_note_lbl.setStyleSheet(f"color: {COLORS['accent_danger']}; font-size: 11px;")
        self._sync_online_backup_ui()

    def _clear_online_speech_key(self) -> None:
        self.controller.set_online_speech_key("")
        self.online_speech_key_input.clear()
        self.online_speech_key_input.setPlaceholderText(
            "Optional: OpenAI API key (stored securely in Windows Credential Manager)"
        )
        self._sync_online_backup_ui()

    def _sync_activation_ui(self, mode: str) -> None:
        self.activation_warning_lbl.setVisible(mode == "always_listening")
        self.ptt_hotkey_combo.setEnabled(mode == "push_to_talk")
        self.wake_input.setEnabled(mode == "wake_word")

    def _on_ptt_hotkey_changed(self, *_args) -> None:
        spec = self.ptt_hotkey_combo.currentText().strip()
        if spec and spec != self.controller.settings.ptt_hotkey:
            self.controller.update_settings(ptt_hotkey=spec)

    def _on_stop_hotkey_changed(self, *_args) -> None:
        spec = self.stop_hotkey_combo.currentText().strip()
        if spec and spec != self.controller.settings.stop_hotkey:
            self.controller.update_settings(stop_hotkey=spec)

    def _on_ptt_hotkey_status(self, ok: bool, message: str) -> None:
        col = COLORS["accent_fusion"] if ok else COLORS["accent_danger"]
        self.ptt_hotkey_status_lbl.setText(message)
        self.ptt_hotkey_status_lbl.setStyleSheet(f"color: {col}; font-size: 11px; font-weight: 600;")

    def _on_virtual_mic_status(self, st: VirtualMicStatus) -> None:
        if st.state == "live":
            col = COLORS["accent_fusion"]
            txt = st.message
        elif st.state == "starting":
            col = COLORS["accent_warning"]
            txt = "Virtual Mic: STARTING — opening virtual audio playback endpoint..."
        elif st.state == "error":
            col = COLORS["accent_danger"]
            raw_err = st.error or st.message
            txt = raw_err if raw_err.lower().startswith("virtual mic: error") else f"Virtual Mic: ERROR — {raw_err}"
        else:
            col = COLORS["text_secondary"]
            txt = (
                "Virtual Mic: OFF — Virtual audio driver ready (enable above to route enhanced audio to Discord/Zoom/Meet/Teams)."
                if st.driver_available
                else "Virtual Mic: OFF — Install free VB-CABLE (vb-audio.com/Cable) once to expose enhanced audio to Discord, Zoom, Meet & Teams."
            )
        self.virtual_mic_status_lbl.setText(txt)
        self.virtual_mic_status_lbl.setStyleSheet(f"color: {col}; font-size: 12px; font-weight: 600;")

    def _save_deepseek_key(self) -> None:
        key = self.deepseek_key_input.text().strip()
        if not key:
            return
        self.controller.set_deepseek_key(key)
        self.deepseek_key_input.clear()
        self.deepseek_key_input.setPlaceholderText("Saved ✓ (enter a new key to replace)")

    def _clear_deepseek_key(self) -> None:
        self.controller.set_deepseek_key("")
        self.deepseek_key_input.clear()
        self.deepseek_key_input.setPlaceholderText("sk-... (from platform.deepseek.com)")

    def _save_ai_key(self) -> None:
        key = self.ai_key_input.text().strip()
        if not key:
            return
        self.controller.set_ai_key(key)
        self.ai_key_input.clear()
        self.ai_key_input.setPlaceholderText("Saved ✓ (enter a new key to replace)")

    def _clear_ai_key(self) -> None:
        self.controller.set_ai_key("")
        self.ai_key_input.clear()
        self.ai_key_input.setPlaceholderText("sk-ant-... (from console.anthropic.com)")

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select MediaPipe HandLandmarker Model",
            "",
            "MediaPipe Task Model (*.task);;All Files (*.*)",
        )
        if path:
            self.model_input.setText(path)
            self.controller.update_settings(mediapipe_model_path=path)

    def _make_slider(
        self, initial: int, suffix: str, minimum: int = 10, maximum: int = 100
    ) -> tuple[QSlider, QWidget]:
        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(initial)
        val_lbl = QLabel(f"{initial}{suffix}")
        val_lbl.setFixedWidth(44)
        slider.valueChanged.connect(lambda v: val_lbl.setText(f"{v}{suffix}"))
        row.addWidget(slider, 1)
        row.addWidget(val_lbl)
        return slider, wrap
