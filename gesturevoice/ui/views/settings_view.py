"""Settings & calibration view for Vision, Voice, Fusion, and Floating HUD preferences."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gesturevoice.services.voice_intents import AI_ASSISTANTS, SEARCH_ENGINES
from gesturevoice.state import AppController


class SettingsView(QWidget):
    """Frontend configuration panel (automatically syncs to camera, HUD, and voice UI)."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        s = controller.settings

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

        title = QLabel("System Settings & Calibration")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Tune webcam source, gesture smoothing, voice listener options, and Mini HUD appearance")
        subtitle.setObjectName("MutedLabel")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # --- Vision & Camera Card ---
        cam_card = QFrame()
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
        cam_form.addRow("Gesture Sensitivity:", sens_row)
        cam_form.addRow("Cursor Smoothing:", smooth_row)
        cam_form.addRow("Small Hands:", self.small_hand_chk)
        cam_form.addRow("Sideways Swipe:", self.natural_swipe_chk)
        cam_form.addRow("Paint Draw Mode:", self.draw_mode_combo)
        cam_form.addRow("MediaPipe Model:", model_wrap)
        cam_layout.addLayout(cam_form)
        layout.addWidget(cam_card)

        # --- Voice Engine Card ---
        voice_card = QFrame()
        voice_card.setObjectName("Card")
        voice_layout = QVBoxLayout(voice_card)
        voice_layout.setContentsMargins(16, 14, 16, 16)
        voice_layout.setSpacing(10)

        voice_title = QLabel("Voice Command Engine")
        voice_title.setObjectName("SectionTitle")
        voice_layout.addWidget(voice_title)

        voice_form = QFormLayout()
        voice_form.setSpacing(12)

        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["English (US)", "English (UK)", "English (India)", "Spanish", "German", "French"])
        self.lang_combo.setCurrentText(s.voice_language)
        self.lang_combo.currentTextChanged.connect(lambda v: controller.update_settings(voice_language=v))

        self.voice_engine_combo = QComboBox()
        self.voice_engine_combo.addItems(
            [
                "Auto (Google + Offline SAPI)",
                "Google Speech (Online Only)",
                "Windows SAPI (Offline Only)",
            ]
        )
        self.voice_engine_combo.setCurrentText(s.voice_engine_mode)
        self.voice_engine_combo.currentTextChanged.connect(lambda v: controller.update_settings(voice_engine_mode=v))

        self.wake_chk = QCheckBox("Require wake word before executing voice commands")
        self.wake_chk.setChecked(s.wake_word_enabled)
        self.wake_chk.toggled.connect(lambda v: controller.update_settings(wake_word_enabled=v))

        self.wake_input = QLineEdit(s.wake_word)
        self.wake_input.textChanged.connect(lambda v: controller.update_settings(wake_word=v))

        self.voice_conf_slider, voice_conf_row = self._make_slider(s.voice_confidence_threshold, "%")
        self.voice_conf_slider.valueChanged.connect(
            lambda v: controller.update_settings(voice_confidence_threshold=v)
        )

        voice_form.addRow("Speech Backend:", self.voice_engine_combo)
        voice_form.addRow("Recognition Language:", self.lang_combo)
        voice_form.addRow("Wake Word Guard:", self.wake_chk)
        voice_form.addRow("Wake Word Phrase:", self.wake_input)
        voice_form.addRow("Min Voice Confidence:", voice_conf_row)
        voice_layout.addLayout(voice_form)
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
            "Free-form searches need the Google Speech backend (online); site names and browsing phrases "
            "also work offline with Windows SAPI."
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

        hud_form.addRow("Fusion Coordination:", self.fusion_combo)
        hud_form.addRow("Floating HUD Opacity:", opacity_row)
        hud_layout.addLayout(hud_form)
        layout.addWidget(hud_card)

        layout.addStretch()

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
