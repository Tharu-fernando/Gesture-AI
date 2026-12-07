"""Main Control Dashboard window wiring live Vision AI, Voice AI, OS Control, and Mini HUD."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gesturevoice import __app_name__, __version__
from gesturevoice.models import ActivityEvent
from gesturevoice.services.camera_worker import CameraWorker
from gesturevoice.services.voice_worker import VoiceWorker
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.floating_hud import FloatingHUD
from gesturevoice.ui.stream_window import StreamPopoutWindow
from gesturevoice.ui.views.dashboard_view import DashboardView
from gesturevoice.ui.views.mappings_view import MappingsView
from gesturevoice.ui.views.settings_view import SettingsView


class MainWindow(QMainWindow):
    """Primary desktop window hosting the GestureVoice Control Dashboard."""

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.setWindowTitle(f"{__app_name__} — AI Hands-Free Computer Control")
        self.resize(1280, 820)
        self.setMinimumSize(1020, 680)

        # Floating HUD & Clean Stream Pop-Out window instances
        self.floating_hud = FloatingHUD(controller)
        self.stream_popout = StreamPopoutWindow(controller)

        # Background AI workers
        self.camera_worker: CameraWorker | None = None
        self.voice_worker: VoiceWorker | None = None
        self._ptt_connected: bool = False
        self._active_camera_index = controller.settings.camera_index
        self._active_model_path = controller.settings.mediapipe_model_path
        self._active_voice_mode = controller.settings.voice_engine_mode
        self._active_wake_cfg = (controller.settings.wake_word_enabled, controller.settings.wake_word)

        # Build UI layout
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left Sidebar
        root_layout.addWidget(self._build_sidebar())

        # Right Main Content Column (TopBar + Stacked Pages)
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)
        right_col.addWidget(self._build_topbar())

        self.stack = QStackedWidget()
        self.dashboard_view = DashboardView(controller, self)
        self.mappings_view = MappingsView(controller, self)
        self.settings_view = SettingsView(controller, self)

        self.stack.addWidget(self.dashboard_view)
        self.stack.addWidget(self.mappings_view)
        self.stack.addWidget(self.settings_view)
        right_col.addWidget(self.stack, 1)

        root_layout.addLayout(right_col, 1)

        # Connect controller signals
        controller.camera_enabled_changed.connect(self._on_camera_enabled_changed)
        controller.gesture_enabled_changed.connect(self._on_gesture_enabled_changed)
        controller.gesture_paused_changed.connect(self._sync_topbar_toggles)
        controller.voice_enabled_changed.connect(self._on_voice_enabled_changed)
        controller.os_control_enabled_changed.connect(self._sync_topbar_toggles)
        controller.camera_status_changed.connect(self._sync_sidebar_status)
        controller.voice_status_changed.connect(self._sync_sidebar_status)
        controller.settings_changed.connect(self._on_settings_changed)
        controller.mappings_changed.connect(self._restart_voice_worker_if_running)
        controller.hud_mode_requested.connect(self._switch_hud_mode)
        controller.draw_mode_changed.connect(self._on_draw_mode_changed)
        controller.invisibility_changed.connect(self._on_invisibility_changed)
        controller.background_capture_requested.connect(self._on_bg_capture_requested)
        controller.virtual_cam_requested.connect(self._on_virtual_cam_requested)
        controller.stream_popout_requested.connect(self._open_stream_popout)

        self._setup_demo_shortcuts()
        self._select_page(0)
        self._sync_topbar_toggles()

        # Log startup event & start live Vision + Voice AI workers
        controller.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="GestureVoice Live",
                action="Vision hand tracker, microphone voice listener, and OS executor initialized",
                confidence=1.0,
                status="info",
            )
        )
        self._start_camera()
        self._start_voice()

    # --- Sidebar & TopBar builders ---

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(228)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(8)

        # Brand Header
        brand_title = QLabel("GestureVoice")
        brand_title.setStyleSheet(
            f"font-size: 20px; font-weight: 800; color: {COLORS['accent_vision']}; letter-spacing: 0.4px;"
        )
        brand_sub = QLabel("Hands-Free AI Control")
        brand_sub.setObjectName("MutedLabel")
        layout.addWidget(brand_title)
        layout.addWidget(brand_sub)
        layout.addSpacing(14)

        # Navigation buttons
        self.nav_buttons: list[QPushButton] = []
        nav_items = [
            ("Live Dashboard", 0),
            ("Commands && Mappings", 1),
            ("Settings && Calibration", 2),
        ]
        for label, idx in nav_items:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self._select_page(i))
            layout.addWidget(btn)
            self.nav_buttons.append(btn)

        layout.addStretch()

        # Live AI Engine Status Card
        info_card = QFrame()
        info_card.setObjectName("SubCard")
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(12, 10, 12, 10)
        info_layout.setSpacing(4)

        self.sidebar_mode_lbl = QLabel("AI ENGINE LIVE")
        self.sidebar_mode_lbl.setStyleSheet(f"color: {COLORS['accent_fusion']}; font-size: 10px; font-weight: 700;")
        self.sidebar_detail_lbl = QLabel("Vision: Initializing...\nVoice: Initializing...")
        self.sidebar_detail_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        ver_lbl = QLabel(f"v{__version__}  •  Esc = Stop")
        ver_lbl.setObjectName("MutedLabel")
        info_layout.addWidget(self.sidebar_mode_lbl)
        info_layout.addWidget(self.sidebar_detail_lbl)
        info_layout.addWidget(ver_lbl)
        layout.addWidget(info_card)

        # Switch to Mini Floating HUD button
        hud_btn = QPushButton("Switch to Mini HUD")
        hud_btn.setObjectName("PrimaryButton")
        hud_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        hud_btn.clicked.connect(lambda: self.controller.hud_mode_requested.emit(True))
        layout.addWidget(hud_btn)

        return sidebar

    def _build_topbar(self) -> QFrame:
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(60)

        layout = QHBoxLayout(topbar)
        layout.setContentsMargins(20, 0, 20, 0)
        layout.setSpacing(8)

        self.page_heading = QLabel("Live Control Dashboard")
        self.page_heading.setStyleSheet("font-size: 15px; font-weight: 700;")
        layout.addWidget(self.page_heading)

        self.fusion_pill = QLabel("● Camera + Voice Active")
        self.fusion_pill.setObjectName("StatusPill")
        self.fusion_pill.setFixedHeight(26)
        layout.addWidget(self.fusion_pill)
        layout.addStretch()

        # Live OS Execution Safety Toggle
        self.os_control_btn = QPushButton("OS Control: LIVE")
        self.os_control_btn.setObjectName("FusionButton")
        self.os_control_btn.setCheckable(True)
        self.os_control_btn.setChecked(self.controller.os_control_enabled)
        self.os_control_btn.setToolTip(
            "When LIVE, gestures and voice perform real mouse, scroll, app launch, and screenshot actions.\n"
            "Click to switch to Safe Preview mode."
        )
        self.os_control_btn.clicked.connect(self.controller.set_os_control_enabled)

        # Quick Global Toggles
        self.toggle_gesture_btn = QPushButton("Gestures: ON")
        self.toggle_gesture_btn.setCheckable(True)
        self.toggle_gesture_btn.setChecked(self.controller.gesture_enabled)
        self.toggle_gesture_btn.clicked.connect(self.controller.set_gesture_enabled)

        self.toggle_voice_btn = QPushButton("Voice: ON")
        self.toggle_voice_btn.setCheckable(True)
        self.toggle_voice_btn.setChecked(self.controller.voice_enabled)
        self.toggle_voice_btn.clicked.connect(self.controller.set_voice_enabled)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.setToolTip("Immediately halt active operations (Esc)")
        self.stop_btn.clicked.connect(self.controller.stop_all_operations)

        self.mini_hud_btn = QPushButton("Mini HUD")
        self.mini_hud_btn.clicked.connect(lambda: self.controller.hud_mode_requested.emit(True))

        layout.addWidget(self.os_control_btn)
        layout.addWidget(self.toggle_gesture_btn)
        layout.addWidget(self.toggle_voice_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.mini_hud_btn)
        return topbar

    # --- Navigation & UI sync ---

    def _select_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        titles = ["Live Control Dashboard", "Commands & Mappings", "Settings & Calibration"]
        self.page_heading.setText(titles[index])
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _sync_sidebar_status(self, *_args) -> None:
        c = self.controller
        v_text = c.vision_engine_name if c.camera_live else "Standby"
        a_text = "Mic Live (SAPI/Google)" if c.voice_live else "Standby / Text"
        self.sidebar_detail_lbl.setText(f"Vision: {v_text}\nVoice: {a_text}")

    def _sync_topbar_toggles(self, *_args) -> None:
        c = self.controller

        self.os_control_btn.blockSignals(True)
        self.os_control_btn.setChecked(c.os_control_enabled)
        self.os_control_btn.setText("OS Control: LIVE" if c.os_control_enabled else "OS Control: PREVIEW")
        self.os_control_btn.setObjectName("FusionButton" if c.os_control_enabled else "")
        self.os_control_btn.style().unpolish(self.os_control_btn)
        self.os_control_btn.style().polish(self.os_control_btn)
        self.os_control_btn.blockSignals(False)

        self.toggle_gesture_btn.blockSignals(True)
        self.toggle_gesture_btn.setChecked(c.gesture_enabled)
        if not c.gesture_enabled:
            self.toggle_gesture_btn.setText("Gestures: OFF")
        elif c.gesture_paused:
            self.toggle_gesture_btn.setText("Gestures: PAUSED")
        else:
            self.toggle_gesture_btn.setText("Gestures: ON")
        self.toggle_gesture_btn.blockSignals(False)

        self.toggle_voice_btn.blockSignals(True)
        self.toggle_voice_btn.setChecked(c.voice_enabled)
        self.toggle_voice_btn.setText("Voice: ON" if c.voice_enabled else "Voice: MUTED")
        self.toggle_voice_btn.blockSignals(False)

        if c.gesture_enabled and not c.gesture_paused and c.voice_enabled:
            self.fusion_pill.setText("● Camera + Voice Active")
            self.fusion_pill.setStyleSheet(
                f"background-color: #064E3B; color: {COLORS['accent_fusion']}; "
                "padding: 4px 11px; border-radius: 11px; font-size: 11px; font-weight: 600;"
            )
        elif c.gesture_paused and c.voice_enabled:
            self.fusion_pill.setText("● Gestures Paused • Voice Active")
            self.fusion_pill.setStyleSheet(
                f"background-color: #451A03; color: {COLORS['accent_warning']}; "
                "padding: 4px 11px; border-radius: 11px; font-size: 11px; font-weight: 600;"
            )
        elif c.voice_enabled:
            self.fusion_pill.setText("● Voice Only")
            self.fusion_pill.setStyleSheet(
                f"background-color: #2E1065; color: {COLORS['accent_voice']}; "
                "padding: 4px 11px; border-radius: 11px; font-size: 11px; font-weight: 600;"
            )
        elif c.gesture_enabled and not c.gesture_paused:
            self.fusion_pill.setText("● Vision Only")
            self.fusion_pill.setStyleSheet(
                f"background-color: #083344; color: {COLORS['accent_vision']}; "
                "padding: 4px 11px; border-radius: 11px; font-size: 11px; font-weight: 600;"
            )
        else:
            self.fusion_pill.setText("● Standby")
            self.fusion_pill.setStyleSheet(
                "background-color: #1E293B; color: #94A3B8; "
                "padding: 4px 11px; border-radius: 11px; font-size: 11px; font-weight: 600;"
            )

        self._sync_sidebar_status()

    def _switch_hud_mode(self, show_hud: bool) -> None:
        if show_hud:
            screen = self.screen().availableGeometry()
            self.floating_hud.move(screen.right() - self.floating_hud.width() - 28, screen.top() + 28)
            self.hide()
            self.floating_hud.show()
            self.floating_hud.raise_()
        else:
            self.floating_hud.hide()
            self.show()
            self.raise_()
            self.activateWindow()

    # --- Keyboard Shortcuts (1-8 for quick test triggers + Esc emergency stop) ---

    def _setup_demo_shortcuts(self) -> None:
        shortcut_map = {
            "1": lambda: self.controller.trigger_gesture("g_index_move", 0.97),
            "2": lambda: self.controller.trigger_gesture("g_pinch_click", 0.96),
            "3": lambda: self.controller.trigger_gesture("g_two_fingers_up", 0.94),
            "4": lambda: self.controller.trigger_gesture("g_open_palm", 0.99),
            "5": lambda: self.controller.trigger_voice_command("Open Chrome", 0.96),
            "6": lambda: self.controller.trigger_voice_command("Take a screenshot", 0.95),
            "7": lambda: self.controller.trigger_voice_command("Play music", 0.93),
            "8": lambda: self.controller.trigger_voice_command("Stop", 0.99),
            "Escape": self.controller.stop_all_operations,
        }
        for key, fn in shortcut_map.items():
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda f=fn: self._run_if_not_typing(f))

    def _run_if_not_typing(self, fn) -> None:
        if isinstance(self.focusWidget(), QLineEdit):
            return
        fn()

    # --- OpenCV Camera + Gesture AI Lifecycle ---

    def _start_camera(self) -> None:
        self._stop_camera()
        if not self.controller.camera_enabled:
            return
        s = self.controller.settings
        self._active_camera_index = s.camera_index
        self._active_model_path = s.mediapipe_model_path
        self.camera_worker = CameraWorker(
            camera_index=s.camera_index,
            mirror=s.mirror_camera,
            gesture_enabled=self.controller.gesture_enabled,
            sensitivity=s.gesture_sensitivity,
            smoothing=s.cursor_smoothing,
            model_path=s.mediapipe_model_path or None,
            small_hand_boost=s.small_hand_boost,
            draw_mode=self.controller.draw_mode_active,
            parent=self,
        )
        self.camera_worker.frame_ready.connect(self.dashboard_view.camera_card.on_frame_ready)
        self.camera_worker.frame_ready.connect(lambda img, _fps, _res: self.stream_popout.set_frame(img))
        self.camera_worker.hand_updated.connect(self.controller.handle_hand_tracking)
        self.camera_worker.invisibility_updated.connect(self.controller.handle_invisibility_status)
        self.camera_worker.virtual_cam_status.connect(self.controller.handle_virtual_cam_status)
        self.camera_worker.status_changed.connect(self.controller.update_camera_status)
        self.camera_worker.set_invisible(self.controller.invisible)
        self.camera_worker.start()

    def _stop_camera(self) -> None:
        if self.camera_worker is not None:
            self.camera_worker.stop_capture()
            self.camera_worker.deleteLater()
            self.camera_worker = None

    def _on_camera_enabled_changed(self, enabled: bool) -> None:
        if enabled:
            self._start_camera()
        else:
            self._stop_camera()
            self.controller.update_camera_status("Camera Off", False)

    def _on_draw_mode_changed(self, active: bool) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_draw_mode(active)

    def _on_invisibility_changed(self, enabled: bool) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_invisible(enabled)

    def _on_bg_capture_requested(self, countdown_s: float) -> None:
        if self.camera_worker is not None:
            self.camera_worker.request_background_capture(countdown_s)

    def _on_virtual_cam_requested(self, enabled: bool) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_virtual_cam_enabled(enabled)

    def _open_stream_popout(self) -> None:
        self.stream_popout.show()
        self.stream_popout.raise_()
        self.stream_popout.activateWindow()

    def _on_gesture_enabled_changed(self, enabled: bool) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_gesture_enabled(enabled)
        self._sync_topbar_toggles()

    # --- Microphone + Voice AI Lifecycle ---

    def _start_voice(self) -> None:
        self._stop_voice()
        s = self.controller.settings
        self.voice_worker = VoiceWorker(
            command_phrases=self.controller.voice_command_phrases(),
            language=s.voice_language,
            engine_mode=s.voice_engine_mode,
            wake_word_enabled=s.wake_word_enabled,
            wake_word=s.wake_word,
            min_confidence=s.voice_confidence_threshold,
            parent=self,
        )
        self.voice_worker.set_muted(not self.controller.voice_enabled)
        self.voice_worker.audio_level.connect(self.dashboard_view.voice_panel.set_audio_level)
        self.voice_worker.hypothesis_ready.connect(self.dashboard_view.voice_panel.on_hypothesis)
        self.voice_worker.speech_active_changed.connect(self.controller.set_speech_active)
        self.voice_worker.transcript_ready.connect(
            lambda txt, conf, backend: self.controller.trigger_voice_command(txt, conf, backend)
        )
        self.voice_worker.status_changed.connect(self.controller.update_voice_status)
        if self._ptt_connected:
            self.dashboard_view.voice_panel.ptt_pressed.disconnect()
            self.dashboard_view.voice_panel.ptt_released.disconnect()
            self._ptt_connected = False
        self.dashboard_view.voice_panel.ptt_pressed.connect(self.voice_worker.start_push_to_talk)
        self.dashboard_view.voice_panel.ptt_released.connect(self.voice_worker.stop_push_to_talk)
        self._ptt_connected = True
        self.voice_worker.start()

    def _stop_voice(self) -> None:
        if self.voice_worker is not None:
            self.voice_worker.stop_listening()
            self.voice_worker.deleteLater()
            self.voice_worker = None

    def _restart_voice_worker_if_running(self) -> None:
        if self.voice_worker is not None and self.voice_worker.isRunning():
            self._start_voice()

    def _on_voice_enabled_changed(self, enabled: bool) -> None:
        if self.voice_worker is not None:
            self.voice_worker.set_muted(not enabled)
        self._sync_topbar_toggles()

    # --- Settings Propagation ---

    def _on_settings_changed(self, settings) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_mirror(settings.mirror_camera)
            self.camera_worker.set_tuning(settings.gesture_sensitivity, settings.cursor_smoothing)
            self.camera_worker.set_small_hand_boost(settings.small_hand_boost)
            if settings.mediapipe_model_path != self._active_model_path and settings.mediapipe_model_path:
                self._active_model_path = settings.mediapipe_model_path
                self.camera_worker.request_model_reload(settings.mediapipe_model_path)
            if settings.camera_index != self._active_camera_index and self.controller.camera_enabled:
                self._start_camera()

        if self.voice_worker is not None:
            self.voice_worker.update_config(
                language=settings.voice_language,
                engine_mode=settings.voice_engine_mode,
                wake_word_enabled=settings.wake_word_enabled,
                wake_word=settings.wake_word,
                min_confidence=settings.voice_confidence_threshold,
            )
            wake_cfg = (settings.wake_word_enabled, settings.wake_word)
            if settings.voice_engine_mode != self._active_voice_mode or wake_cfg != self._active_wake_cfg:
                self._active_voice_mode = settings.voice_engine_mode
                self._active_wake_cfg = wake_cfg
                self._start_voice()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_camera()
        self._stop_voice()
        self.controller.shutdown()
        self.floating_hud.close()
        self.stream_popout.close()
        event.accept()
