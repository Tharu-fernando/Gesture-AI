"""Main Control Dashboard window wiring live Vision AI, Voice AI, OS Control, and Mini HUD."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QColor, QHideEvent, QIcon, QKeySequence, QPainter, QPixmap, QShortcut, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from gesturevoice import __app_name__, __version__
from gesturevoice.models import ActivityEvent
from gesturevoice.services.audio_enhancement import AudioEnhancementConfig
from gesturevoice.services.camera_worker import CameraWorker
from gesturevoice.services.health_monitor import evaluate_unified_status
from gesturevoice.services.ptt_hotkey import GlobalEmergencyStopHotkey, GlobalPTTHotkeyManager
from gesturevoice.services.virtual_camera import is_obs_virtualcam_installed
from gesturevoice.services.voice_worker import VoiceWorker
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.floating_hud import FloatingHUD
from gesturevoice.ui.stream_window import StreamPopoutWindow
from gesturevoice.ui.views.camera_studio_view import CameraStudioView
from gesturevoice.ui.views.dashboard_view import DashboardView
from gesturevoice.ui.views.developer_view import DeveloperSimulatorView
from gesturevoice.ui.views.mappings_view import MappingsView
from gesturevoice.ui.views.settings_view import SettingsView


class MainWindow(QMainWindow):
    """Primary desktop window hosting the GestureVoice Control Dashboard."""

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.setWindowTitle(f"{__app_name__} — AI Hands-Free Computer Control")
        self.setMinimumSize(860, 560)
        self._fit_to_screen()

        # Debounce VoiceWorker restarts so typing wake word never freezes the UI
        self._voice_restart_timer = QTimer(self)
        self._voice_restart_timer.setSingleShot(True)
        self._voice_restart_timer.setInterval(650)
        self._voice_restart_timer.timeout.connect(self._restart_voice_worker_if_running)

        # Floating HUD & Clean Stream Pop-Out window instances
        self.floating_hud = FloatingHUD(controller)
        self.floating_hud.hud_closed.connect(lambda: self._switch_hud_mode(False))
        self.stream_popout = StreamPopoutWindow(controller)

        # Background AI workers & global hotkeys
        self.camera_worker: CameraWorker | None = None
        self.voice_worker: VoiceWorker | None = None
        self.ptt_hotkey = GlobalPTTHotkeyManager(parent=self)
        self.ptt_hotkey.ptt_pressed.connect(self._on_global_ptt_pressed)
        self.ptt_hotkey.ptt_released.connect(self._on_global_ptt_released)
        self.ptt_hotkey.registration_changed.connect(controller.handle_ptt_hotkey_status)
        self.stop_hotkey = GlobalEmergencyStopHotkey(parent=self)
        self.stop_hotkey.stop_triggered.connect(controller.stop_all_operations)
        self._active_stop_hotkey: str = ""
        self._saved_bg = None
        self._saved_bg_cam_idx: int = controller.settings.camera_index
        self._ptt_connected: bool = False
        self._active_camera_index = controller.settings.camera_index
        self._active_model_path = controller.settings.mediapipe_model_path
        self._active_ptt_cfg: tuple[str, str] = ("", "")
        self.tray_icon: QSystemTrayIcon | None = None
        self._tray_pause_action: QAction | None = None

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

        self._migration_banner: QFrame | None = None
        if controller.needs_offline_migration_notice:
            self._migration_banner = self._build_offline_migration_banner()
            right_col.addWidget(self._migration_banner)
            controller.mark_offline_migration_notice_shown()
            controller.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger="Offline Privacy Migration",
                    action=(
                        "Moved speech recognition from legacy Google-first setting to "
                        "Offline (private) — voice audio now stays on this PC."
                    ),
                    confidence=1.0,
                    status="info",
                )
            )

        self.stack = QStackedWidget()
        self.dashboard_view = DashboardView(controller, self)
        self.mappings_view = MappingsView(controller, self)
        self.settings_view = SettingsView(
            controller,
            get_workers_fn=lambda: (self.camera_worker, self.voice_worker),
            parent=self,
        )
        self.camera_studio_view = CameraStudioView(controller, self)
        self.developer_view = DeveloperSimulatorView(controller, self)

        # Compatibility aliases for embedded tabs (keeps all internal signals & tests working)
        self.background_studio_view = self.camera_studio_view.background_studio_view
        self.auto_framing_view = self.camera_studio_view.auto_framing_view
        self.health_view = self.settings_view.health_view

        self.stack.addWidget(self.dashboard_view)      # Page 0: Live Dashboard
        self.stack.addWidget(self.mappings_view)       # Page 1: Commands & Mappings
        self.stack.addWidget(self.settings_view)       # Page 2: Settings & Help (Settings + Help & Diagnostics)
        self.stack.addWidget(self.camera_studio_view)  # Page 3: Camera Studio (Background Studio + Auto Framing)
        self.stack.addWidget(self.developer_view)      # Page 4: Hidden Developer page (Ctrl+Shift+D)
        right_col.addWidget(self.stack, 1)

        root_layout.addLayout(right_col, 1)

        # Connect controller signals
        controller.camera_enabled_changed.connect(self._on_camera_enabled_changed)
        controller.gesture_enabled_changed.connect(self._on_gesture_enabled_changed)
        controller.gesture_paused_changed.connect(self._sync_topbar_toggles)
        controller.voice_enabled_changed.connect(self._on_voice_enabled_changed)
        controller.os_control_enabled_changed.connect(self._sync_topbar_toggles)
        controller.camera_status_changed.connect(self._sync_topbar_toggles)
        controller.voice_status_changed.connect(self._sync_topbar_toggles)
        controller.voice_engine_indicator_changed.connect(self._sync_topbar_toggles)
        controller.unified_status_changed.connect(self._sync_topbar_toggles)
        controller.hand_tracker_retry_requested.connect(self._on_retry_hand_tracker)
        controller.offline_model_reload_requested.connect(self._on_offline_model_reload_requested)
        controller.settings_changed.connect(self._on_settings_changed)
        controller.mappings_changed.connect(self._voice_restart_timer.start)
        controller.hud_mode_requested.connect(self._switch_hud_mode)
        controller.draw_mode_changed.connect(self._on_draw_mode_changed)
        controller.invisibility_changed.connect(self._on_invisibility_changed)
        controller.background_capture_requested.connect(self._on_bg_capture_requested)
        controller.background_config_requested.connect(self._on_bg_config_requested)
        controller.auto_framing_config_requested.connect(self._on_af_config_requested)
        controller.virtual_cam_requested.connect(self._on_virtual_cam_requested)
        controller.stream_popout_requested.connect(self._open_stream_popout)
        self.health_view.action_requested.connect(self._handle_health_action)
        self.dashboard_view.open_camera_settings_requested.connect(lambda: self._handle_health_action("settings_camera"))
        self.stream_popout.closed.connect(self._sync_preview_active)
        controller.camera_status_changed.connect(
            lambda msg, is_live: None if is_live else self.stream_popout.set_offline(msg)
        )

        # Periodic status tick so "Starting..." cleanly transitions to "Error" at 10s if hardware stalls
        self._status_refresh_timer = QTimer(self)
        self._status_refresh_timer.setInterval(2000)
        self._status_refresh_timer.timeout.connect(self._sync_topbar_toggles)
        self._status_refresh_timer.start()

        self._setup_tray_icon()
        self._setup_demo_shortcuts()
        self._sync_stop_hotkey()
        self.sidebar_ver_lbl.setText(f"v{__version__}  •  Stop: {self.controller.settings.stop_hotkey}")
        self.stop_btn.setToolTip(
            f"Emergency Stop ({self.controller.settings.stop_hotkey} works from any app; Esc inside this window)"
        )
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

    def _fit_to_screen(self) -> None:
        """Fit cleanly inside the available logical screen area (e.g. 1280x672 at 150% DPI scaling)."""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1160, 720)
            return
        avail = screen.availableGeometry()
        w = max(self.minimumWidth(), min(1240, avail.width() - 24))
        h = max(self.minimumHeight(), min(780, avail.height() - 24))
        self.resize(w, h)
        self.move(
            avail.left() + max(0, (avail.width() - w) // 2),
            avail.top() + max(0, (avail.height() - h) // 2),
        )

    def _make_app_icon(self) -> QIcon:
        pm = QPixmap(64, 64)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor("#0F172A"))
        p.setPen(QColor(COLORS["accent_vision"]))
        p.drawRoundedRect(4, 4, 56, 56, 14, 14)
        p.setBrush(QColor(COLORS["accent_vision"]))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(20, 20, 24, 24)
        p.end()
        return QIcon(pm)

    def _setup_tray_icon(self) -> None:
        """Always provide a Windows system tray icon so GestureVoice can never run without controls."""
        icon = self._make_app_icon()
        self.setWindowIcon(icon)
        tray = QSystemTrayIcon(icon, self)
        tray.setToolTip(f"{__app_name__} — Hands-Free Control")
        menu = QMenu(self)

        act_dash = QAction("Show Dashboard", self)
        act_dash.triggered.connect(lambda: self._switch_hud_mode(False))
        act_hud = QAction("Show HUD", self)
        act_hud.triggered.connect(lambda: self._switch_hud_mode(True))
        self._tray_pause_action = QAction("Pause Hand Control", self)
        self._tray_pause_action.triggered.connect(
            lambda: self.controller.set_gesture_paused(not self.controller.gesture_paused, source="System Tray")
        )
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self._exit_application)

        menu.addAction(act_dash)
        menu.addAction(act_hud)
        menu.addSeparator()
        menu.addAction(self._tray_pause_action)
        menu.addSeparator()
        menu.addAction(act_exit)
        tray.setContextMenu(menu)
        tray.activated.connect(
            lambda reason: self._switch_hud_mode(False)
            if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick)
            else None
        )
        if QSystemTrayIcon.isSystemTrayAvailable():
            tray.show()
        self.tray_icon = tray

    def _sync_stop_hotkey(self) -> None:
        spec = (self.controller.settings.stop_hotkey or "Ctrl+Alt+X").strip()
        if spec == self._active_stop_hotkey:
            return
        self._active_stop_hotkey = spec
        self.stop_hotkey.register(spec)

    def _exit_application(self) -> None:
        self.floating_hud.set_allow_real_close(True)
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def show_and_raise(self) -> None:
        """Bring the active GestureVoice window to front (used by single-instance second launch)."""
        if self.floating_hud.isVisible() and not self.isVisible():
            self.floating_hud.show()
            self.floating_hud.raise_()
        else:
            self.showNormal()
            self.raise_()
            self.activateWindow()

    def _sync_preview_active(self) -> None:
        if self.camera_worker is None:
            return
        # Stop local preview QImage copies whenever Dashboard / Camera Studio are hidden;
        # keep Clean Stream Pop-Out and Virtual Camera completely independent and live!
        cam_tab_vis = self.isVisible() and not self.isMinimized() and self.stack.currentIndex() in (0, 3)
        pop_vis = self.stream_popout.isVisible() and not self.stream_popout.isMinimized()
        self.camera_worker.set_preview_active(cam_tab_vis, clean_popout_active=pop_vis)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._sync_preview_active()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self._sync_preview_active()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._sync_preview_active()

    # --- Sidebar & TopBar builders ---

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(206)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(6)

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

        # Navigation buttons (simplified 4-item menu)
        self.nav_buttons: list[QPushButton] = []
        nav_items = [
            ("Live Dashboard", 0),
            ("Camera Studio", 3),
            ("Commands && Mappings", 1),
            ("Settings && Help", 2),
        ]
        for label, idx in nav_items:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self._select_page(i))
            layout.addWidget(btn)
            self.nav_buttons.append(btn)

        layout.addStretch()

        # Live AI Engine Status Card (strictly driven by unified status)
        info_card = QFrame()
        info_card.setObjectName("SubCard")
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(12, 10, 12, 10)
        info_layout.setSpacing(4)

        self.sidebar_mode_lbl = QLabel("STARTING...")
        self.sidebar_mode_lbl.setStyleSheet("color: #60A5FA; font-size: 10px; font-weight: 700;")
        self.sidebar_detail_lbl = QLabel("Vision: Starting...\nVoice: Starting...")
        self.sidebar_detail_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        self.sidebar_ver_lbl = QLabel(f"v{__version__}  •  Stop: {self.controller.settings.stop_hotkey}")
        self.sidebar_ver_lbl.setObjectName("MutedLabel")
        info_layout.addWidget(self.sidebar_mode_lbl)
        info_layout.addWidget(self.sidebar_detail_lbl)
        info_layout.addWidget(self.sidebar_ver_lbl)
        layout.addWidget(info_card)

        return sidebar

    def _build_topbar(self) -> QFrame:
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(56)

        layout = QHBoxLayout(topbar)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(5)

        self.page_heading = QLabel("Live Control Dashboard")
        self.page_heading.setStyleSheet("font-size: 14px; font-weight: 700;")
        layout.addWidget(self.page_heading)

        self.fusion_pill = QLabel("● Starting...")
        self.fusion_pill.setObjectName("StatusPill")
        self.fusion_pill.setFixedHeight(25)
        layout.addWidget(self.fusion_pill)

        # Small warning icon visible ONLY when there is a real problem; opens Help & Diagnostics
        self.health_warning_btn = QPushButton("⚠")
        self.health_warning_btn.setFixedSize(26, 25)
        self.health_warning_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.health_warning_btn.setToolTip("Open Help & Diagnostics")
        self.health_warning_btn.setVisible(False)
        self.health_warning_btn.clicked.connect(self.open_diagnostics)
        layout.addWidget(self.health_warning_btn)
        layout.addStretch()

        compact_btn = "padding: 5px 8px; font-size: 11px;"
        # Live OS Execution Safety Toggle
        self.os_control_btn = QPushButton("OS Control: LIVE")
        self.os_control_btn.setObjectName("FusionButton")
        self.os_control_btn.setStyleSheet(compact_btn)
        self.os_control_btn.setCheckable(True)
        self.os_control_btn.setChecked(self.controller.os_control_enabled)
        self.os_control_btn.setToolTip(
            "When LIVE, gestures and voice perform real mouse, scroll, app launch, and screenshot actions.\n"
            "Click to switch to Safe Preview mode."
        )
        self.os_control_btn.clicked.connect(self.controller.set_os_control_enabled)

        # Quick Global Toggles
        self.toggle_gesture_btn = QPushButton("Gestures: ON")
        self.toggle_gesture_btn.setStyleSheet(compact_btn)
        self.toggle_gesture_btn.setCheckable(True)
        self.toggle_gesture_btn.setChecked(self.controller.gesture_enabled)
        self.toggle_gesture_btn.clicked.connect(self.controller.set_gesture_enabled)

        self.toggle_voice_btn = QPushButton("Voice: ON")
        self.toggle_voice_btn.setStyleSheet(compact_btn)
        self.toggle_voice_btn.setCheckable(True)
        self.toggle_voice_btn.setChecked(self.controller.voice_enabled)
        self.toggle_voice_btn.clicked.connect(self.controller.set_voice_enabled)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.setStyleSheet(compact_btn)
        self.stop_btn.setToolTip(
            f"Emergency Stop ({self.controller.settings.stop_hotkey} works from any app; Esc inside this window)"
        )
        self.stop_btn.clicked.connect(self.controller.stop_all_operations)

        # Single Mini HUD button (duplicate removed from sidebar)
        self.mini_hud_btn = QPushButton("Mini HUD")
        self.mini_hud_btn.setStyleSheet(compact_btn)
        self.mini_hud_btn.clicked.connect(lambda: self.controller.hud_mode_requested.emit(True))

        layout.addWidget(self.os_control_btn)
        layout.addWidget(self.toggle_gesture_btn)
        layout.addWidget(self.toggle_voice_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.mini_hud_btn)
        return topbar

    def _build_offline_migration_banner(self) -> QFrame:
        banner = QFrame()
        banner.setStyleSheet(
            f"background-color: #064E3B; border-bottom: 1px solid {COLORS['accent_fusion']};"
        )
        row = QHBoxLayout(banner)
        row.setContentsMargins(16, 8, 16, 8)
        row.setSpacing(12)
        msg = QLabel(
            "Privacy Update: Your speech recognition was moved from the old Google-first setting to "
            '"Offline (private)". Your voice audio now stays on this PC. '
            "You can optionally configure your own API key for online backup in Settings."
        )
        msg.setWordWrap(True)
        msg.setStyleSheet(f"color: #ECFDF5; font-size: 12px; font-weight: 600;")
        dismiss = QPushButton("Got it")
        dismiss.setFixedWidth(74)
        dismiss.clicked.connect(banner.hide)
        row.addWidget(msg, 1)
        row.addWidget(dismiss)
        return banner

    # --- Navigation & UI sync ---

    def open_diagnostics(self) -> None:
        """Navigate directly to Settings → Help & Diagnostics."""
        self._select_page(2)
        self.settings_view.open_tab(1)

    def open_camera_studio(self, tab_index: int = 0) -> None:
        """Navigate to Camera Studio (tab 0 = Background Studio, tab 1 = Auto Framing)."""
        self._select_page(3)
        self.camera_studio_view.select_tab(tab_index)

    def _handle_health_action(self, target: str) -> None:
        if target == "settings_camera":
            self._select_page(2)
            self.settings_view.focus_section("camera")
        elif target == "settings_mic":
            self._select_page(2)
            self.settings_view.focus_section("mic")
        elif target == "settings_voice":
            self._select_page(2)
            self.settings_view.focus_section("voice")
        elif target == "dashboard":
            self._select_page(0)
        elif target == "camera_studio":
            self.open_camera_studio(0)
        elif target == "retry_hand_tracker":
            self._on_retry_hand_tracker()

    def _on_retry_hand_tracker(self) -> None:
        if self.camera_worker is not None:
            self.camera_worker.request_retry_hand_tracker()
        elif self.controller.camera_enabled:
            self._start_camera()

    def _select_page(self, index: int) -> None:
        if not (0 <= index < self.stack.count()):
            index = 0
        self.stack.setCurrentIndex(index)
        titles = [
            "Live Control Dashboard",
            "Commands & Mappings",
            "Settings & Help",
            "Camera Studio",
            "Developer Simulator (Hidden)",
        ]
        self.page_heading.setText(titles[index])
        btn_page_indices = [0, 3, 1, 2]
        for btn, page_idx in zip(self.nav_buttons, btn_page_indices):
            btn.setProperty("active", page_idx == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        cur = self.stack.currentWidget()
        if cur is not None and hasattr(cur, "scroll_to_top"):
            cur.scroll_to_top()
        if index == 2 and self.settings_view.tabs.currentIndex() == 1:
            self.health_view.refresh_metrics()
        self._sync_preview_active()

    def _sync_sidebar_status(self, *_args) -> None:
        unified = evaluate_unified_status(
            self.controller,
            camera_worker=self.camera_worker,
            voice_worker=self.voice_worker,
        )
        level_title = {
            "Starting": ("STARTING...", "#60A5FA"),
            "OK": ("SYSTEM READY", COLORS["accent_fusion"]),
            "Off": ("STANDBY (OFF)", "#94A3B8"),
            "Warning": ("CHECK WARNING", COLORS["accent_warning"]),
            "Error": ("ATTENTION NEEDED", COLORS["accent_danger"]),
        }
        lbl_txt, lbl_col = level_title.get(unified.top_bar_level, ("STATUS", COLORS["accent_vision"]))
        self.sidebar_mode_lbl.setText(lbl_txt)
        self.sidebar_mode_lbl.setStyleSheet(f"color: {lbl_col}; font-size: 10px; font-weight: 700;")
        self.sidebar_detail_lbl.setText(
            f"Vision: {unified.sidebar_vision_text}\nVoice: {unified.sidebar_voice_text}"
        )

    def _sync_topbar_toggles(self, *_args) -> None:
        c = self.controller
        unified = evaluate_unified_status(c, camera_worker=self.camera_worker, voice_worker=self.voice_worker)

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

        pill_styles = {
            "Starting": ("#172554", "#93C5FD"),
            "OK": ("#064E3B", COLORS["accent_fusion"]),
            "Off": ("#1E293B", "#94A3B8"),
            "Warning": ("#451A03", COLORS["accent_warning"]),
            "Error": ("#450A0A", COLORS["accent_danger"]),
        }
        p_bg, p_fg = pill_styles.get(unified.top_bar_level, ("#1E293B", "#94A3B8"))
        self.fusion_pill.setText(unified.top_bar_text)
        self.fusion_pill.setStyleSheet(
            f"background-color: {p_bg}; color: {p_fg}; "
            "padding: 4px 11px; border-radius: 11px; font-size: 11px; font-weight: 600;"
        )

        # Show small warning icon ONLY when there is a real Warning/Error problem
        self.health_warning_btn.setVisible(unified.has_real_problem)
        if unified.has_real_problem:
            is_err = unified.top_bar_level == "Error"
            w_bg = "#450A0A" if is_err else "#451A03"
            w_fg = COLORS["accent_danger"] if is_err else COLORS["accent_warning"]
            self.health_warning_btn.setStyleSheet(
                f"background-color: {w_bg}; color: {w_fg}; border: 1px solid {w_fg}; "
                "border-radius: 8px; padding: 0px; font-size: 13px; font-weight: 700;"
            )
            self.health_warning_btn.setToolTip(f"{unified.problem_summary}\nClick to open Help & Diagnostics")

        self._sync_sidebar_status()
        if self._tray_pause_action is not None:
            self._tray_pause_action.setText("Resume Hand Control" if c.gesture_paused else "Pause Hand Control")

    def _switch_hud_mode(self, show_hud: bool) -> None:
        if show_hud:
            self.floating_hud.place_on_visible_screen()
            self.hide()
            self.floating_hud.show()
            self.floating_hud.raise_()
        else:
            self.floating_hud.hide()
            self.showNormal()
            self.raise_()
            self.activateWindow()
        self._sync_preview_active()

    # --- Global Shortcuts (Esc = emergency stop; Ctrl+Shift+D = hidden Developer Simulator page) ---

    def _setup_demo_shortcuts(self) -> None:
        esc = QShortcut(QKeySequence("Escape"), self)
        esc.activated.connect(lambda: self._run_if_not_typing(self.controller.stop_all_operations))
        dev_sc = QShortcut(QKeySequence("Ctrl+Shift+D"), self)
        dev_sc.activated.connect(self._toggle_developer_page)

    def _toggle_developer_page(self) -> None:
        self._select_page(0 if self.stack.currentIndex() == 4 else 4)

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
            cursor_speed=s.cursor_speed,
            cursor_precision=s.cursor_precision,
            pinch_sensitivity=s.pinch_sensitivity,
            scroll_speed=s.scroll_speed,
            screen_size=self.controller.executor.primary_screen_size,
            model_path=s.mediapipe_model_path or None,
            small_hand_boost=s.small_hand_boost,
            draw_mode=self.controller.draw_mode_active,
            initial_background=self._saved_bg if self._saved_bg_cam_idx == s.camera_index else None,
            fast_hand_action_cb=self.controller.execute_fast_hand_action,
            parent=self,
        )
        self.camera_worker.frame_ready.connect(self.dashboard_view.camera_card.on_frame_ready)
        self.camera_worker.frame_ready.connect(self.camera_studio_view.on_live_frame)
        self.camera_worker.clean_frame_ready.connect(self.stream_popout.set_frame)
        self.camera_worker.hand_updated.connect(self.controller.handle_hand_tracking)
        self.camera_worker.hand_tracker_status.connect(self.controller.update_hand_tracker_status)
        self.camera_worker.invisibility_updated.connect(self.controller.handle_invisibility_status)
        self.camera_worker.background_updated.connect(self.controller.handle_background_status)
        self.camera_worker.auto_framing_updated.connect(self.controller.handle_auto_framing_status)
        self.camera_worker.virtual_cam_status.connect(self.controller.handle_virtual_cam_status)
        self.camera_worker.virtual_cam_telemetry.connect(self.controller.handle_virtual_cam_telemetry)
        self.camera_worker.status_changed.connect(self.controller.update_camera_status)
        self.camera_worker.set_invisible(self.controller.invisible)
        for bg_cfg in self.controller.saved_background_configs():
            self.camera_worker.configure_background(bg_cfg)
        self.camera_worker.configure_auto_framing(self.controller.saved_auto_framing_config())
        if is_obs_virtualcam_installed():
            self.camera_worker.set_virtual_cam_enabled(True)
        self._sync_preview_active()
        self.camera_worker.start()

    def _stop_camera(self) -> None:
        if self.camera_worker is not None:
            old = self.camera_worker
            self.camera_worker = None
            bg = old.invisibility.get_background()
            if bg is not None:
                self._saved_bg = bg
                self._saved_bg_cam_idx = self._active_camera_index
            for sig in (
                old.frame_ready,
                old.clean_frame_ready,
                old.hand_updated,
                old.hand_tracker_status,
                old.invisibility_updated,
                old.background_updated,
                old.auto_framing_updated,
                old.virtual_cam_status,
                old.virtual_cam_telemetry,
                old.status_changed,
            ):
                try:
                    sig.disconnect()
                except Exception:
                    pass
            old.stop_capture()
            old.deleteLater()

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
        if not self.controller.camera_enabled:
            self.controller.set_camera_enabled(True)
        if self.camera_worker is not None:
            self.camera_worker.request_background_capture(countdown_s)

    def _on_bg_config_requested(self, config: dict) -> None:
        if config.get("mode", "none") != "none" and not self.controller.camera_enabled:
            self.controller.set_camera_enabled(True)
        if self.camera_worker is not None:
            self.camera_worker.configure_background(config)

    def _on_af_config_requested(self, config: dict) -> None:
        if config.get("enabled") and not self.controller.camera_enabled:
            self.controller.set_camera_enabled(True)
        if self.camera_worker is not None:
            self.camera_worker.configure_auto_framing(config)

    def _on_virtual_cam_requested(self, enabled: bool) -> None:
        if enabled and not self.controller.camera_enabled:
            self.controller.set_camera_enabled(True)
        if self.camera_worker is not None:
            self.camera_worker.set_virtual_cam_enabled(enabled)

    def _open_stream_popout(self) -> None:
        if not self.controller.camera_enabled:
            self.controller.set_camera_enabled(True)
        self.stream_popout.show()
        self.stream_popout.raise_()
        self.stream_popout.activateWindow()
        self._sync_preview_active()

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
            online_backup_consented=s.online_backup_consented,
            voice_activation_mode=s.voice_activation_mode,
            ptt_hotkey=s.ptt_hotkey,
            wake_word_enabled=s.wake_word_enabled,
            wake_word=s.wake_word,
            min_confidence=s.voice_confidence_threshold,
            audio_config=AudioEnhancementConfig(
                enabled=s.audio_enhancement_enabled,
                noise_suppression=s.audio_noise_suppression,
                keyboard_reduction=s.audio_keyboard_reduction,
                voice_clarity=s.audio_voice_clarity,
            ),
            mic_device_name=s.mic_device_name,
            virtual_mic_enabled=s.virtual_mic_enabled,
            virtual_audio_output_device=s.virtual_audio_output_device,
            is_speaking_fn=self.controller.speech.is_speaking,
            parent=self,
        )
        self._active_mic_name = s.mic_device_name
        self._active_vmic_cfg = (s.virtual_mic_enabled, s.virtual_audio_output_device)
        self.voice_worker.set_muted(not self.controller.voice_enabled)
        self.voice_worker.audio_level.connect(self.dashboard_view.voice_panel.set_audio_level)
        self.voice_worker.hypothesis_ready.connect(self.dashboard_view.voice_panel.on_hypothesis)
        self.voice_worker.speech_active_changed.connect(self.controller.set_speech_active)
        self.voice_worker.transcript_ready.connect(
            lambda txt, conf, backend: self.controller.trigger_voice_command(txt, conf, backend)
        )
        self.voice_worker.status_changed.connect(self.controller.update_voice_status)
        self.voice_worker.listening_state_changed.connect(self.controller.update_voice_listening_state)
        self.voice_worker.engine_indicator_changed.connect(self.controller.update_voice_engine_indicator)
        self.voice_worker.virtual_mic_status_changed.connect(self.controller.handle_virtual_mic_status)
        if self._ptt_connected:
            self.dashboard_view.voice_panel.ptt_pressed.disconnect()
            self.dashboard_view.voice_panel.ptt_released.disconnect()
            self._ptt_connected = False
        self.dashboard_view.voice_panel.ptt_pressed.connect(self.voice_worker.start_push_to_talk)
        self.dashboard_view.voice_panel.ptt_released.connect(self.voice_worker.stop_push_to_talk)
        self._ptt_connected = True
        self._sync_ptt_hotkey()
        self.voice_worker.start()

    def _sync_ptt_hotkey(self) -> None:
        s = self.controller.settings
        cfg = (s.voice_activation_mode, s.ptt_hotkey)
        if cfg == self._active_ptt_cfg:
            return
        self._active_ptt_cfg = cfg
        if s.voice_activation_mode == "push_to_talk":
            self.ptt_hotkey.register(s.ptt_hotkey)
        else:
            self.ptt_hotkey.unregister()
            self.controller.handle_ptt_hotkey_status(True, "Global Push-to-Talk hotkey inactive in current mode")

    def _on_global_ptt_pressed(self) -> None:
        if self.voice_worker is not None and self.controller.voice_enabled:
            self.dashboard_view.voice_panel.set_ptt_active(True)
            self.voice_worker.start_push_to_talk()

    def _on_global_ptt_released(self) -> None:
        self.dashboard_view.voice_panel.set_ptt_active(False)
        if self.voice_worker is not None:
            self.voice_worker.stop_push_to_talk()

    def _stop_voice(self) -> None:
        if self.voice_worker is not None:
            old = self.voice_worker
            self.voice_worker = None
            for sig in (
                old.audio_level,
                old.hypothesis_ready,
                old.speech_active_changed,
                old.transcript_ready,
                old.status_changed,
                old.listening_state_changed,
                old.engine_indicator_changed,
                old.virtual_mic_status_changed,
            ):
                try:
                    sig.disconnect()
                except Exception:
                    pass
            old.stop_listening()
            old.deleteLater()

    def _restart_voice_worker_if_running(self) -> None:
        if self.voice_worker is not None and self.voice_worker.isRunning():
            self._start_voice()

    def _on_voice_enabled_changed(self, enabled: bool) -> None:
        if self.voice_worker is not None:
            self.voice_worker.set_muted(not enabled)
        self._sync_topbar_toggles()

    def _on_offline_model_reload_requested(self, language: str) -> None:
        if self.voice_worker is not None:
            self.voice_worker.request_model_reload(language)

    # --- Settings Propagation ---

    def _on_settings_changed(self, settings) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_mirror(settings.mirror_camera)
            self.camera_worker.set_hand_tuning(
                cursor_speed=settings.cursor_speed,
                cursor_precision=settings.cursor_precision,
                pinch_sensitivity=settings.pinch_sensitivity,
                scroll_speed=settings.scroll_speed,
                sensitivity=settings.gesture_sensitivity,
                smoothing=settings.cursor_smoothing,
            )
            self.camera_worker.set_small_hand_boost(settings.small_hand_boost)
            if settings.mediapipe_model_path != self._active_model_path and settings.mediapipe_model_path:
                self._active_model_path = settings.mediapipe_model_path
                self.camera_worker.request_model_reload(settings.mediapipe_model_path)
            if settings.camera_index != self._active_camera_index and self.controller.camera_enabled:
                self._start_camera()

        if self.voice_worker is not None:
            # All voice activation mode, hotkey, wake word, and engine changes apply IMMEDIATELY without restart!
            self.voice_worker.update_config(
                language=settings.voice_language,
                engine_mode=settings.voice_engine_mode,
                wake_word_enabled=settings.wake_word_enabled,
                wake_word=settings.wake_word,
                min_confidence=settings.voice_confidence_threshold,
                voice_activation_mode=settings.voice_activation_mode,
                ptt_hotkey=settings.ptt_hotkey,
                online_backup_consented=settings.online_backup_consented,
            )
            self._sync_ptt_hotkey()
            self.voice_worker.update_audio_config(
                AudioEnhancementConfig(
                    enabled=settings.audio_enhancement_enabled,
                    noise_suppression=settings.audio_noise_suppression,
                    keyboard_reduction=settings.audio_keyboard_reduction,
                    voice_clarity=settings.audio_voice_clarity,
                )
            )
            vmic_cfg = (settings.virtual_mic_enabled, settings.virtual_audio_output_device)
            if vmic_cfg != getattr(self, "_active_vmic_cfg", None):
                self._active_vmic_cfg = vmic_cfg
                self.voice_worker.set_virtual_mic_config(*vmic_cfg)
            if settings.mic_device_name != getattr(self, "_active_mic_name", ""):
                self._active_mic_name = settings.mic_device_name
                self._voice_restart_timer.start()

        self._sync_stop_hotkey()
        self.sidebar_ver_lbl.setText(f"v{__version__}  •  Stop: {self.controller.settings.stop_hotkey}")
        self.stop_btn.setToolTip(
            f"Emergency Stop ({self.controller.settings.stop_hotkey} works from any app; Esc inside this window)"
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop all workers, hotkeys, camera, mic, and helpers in parallel within < 3 seconds."""
        self._voice_restart_timer.stop()
        self._status_refresh_timer.stop()

        # Phase 1: signal EVERY background loop & helper to stop simultaneously (non-blocking)
        self.ptt_hotkey._stop_event.set()
        self.stop_hotkey._stop_event.set()
        if self.camera_worker is not None:
            self.camera_worker.begin_stop()
        if self.voice_worker is not None:
            self.voice_worker.begin_stop()

        # Phase 2: join & release cleanly within a shared < 2.5s budget
        self.ptt_hotkey.unregister()
        self.stop_hotkey.unregister()
        self._stop_camera()
        self._stop_voice()
        self.controller.shutdown()
        self.floating_hud.set_allow_real_close(True)
        self.floating_hud.close()
        self.stream_popout.close()
        if self.tray_icon is not None:
            tray = self.tray_icon
            self.tray_icon = None
            menu = tray.contextMenu()
            tray.hide()
            tray.setContextMenu(None)
            if menu is not None:
                menu.deleteLater()
            tray.deleteLater()
        event.accept()
