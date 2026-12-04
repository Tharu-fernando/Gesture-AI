"""Main Control Dashboard window with sidebar navigation, live camera worker, and Mini HUD switcher."""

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
from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.floating_hud import FloatingHUD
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

        # Floating HUD instance
        self.floating_hud = FloatingHUD(controller)

        # Camera thread lifecycle
        self.camera_worker: CameraWorker | None = None
        self._active_camera_index = controller.settings.camera_index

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

        # Connect signals
        controller.camera_enabled_changed.connect(self._on_camera_enabled_changed)
        controller.gesture_enabled_changed.connect(self._sync_topbar_toggles)
        controller.gesture_paused_changed.connect(self._sync_topbar_toggles)
        controller.voice_enabled_changed.connect(self._sync_topbar_toggles)
        controller.settings_changed.connect(self._on_settings_changed)
        controller.hud_mode_requested.connect(self._switch_hud_mode)

        self._setup_demo_shortcuts()
        self._select_page(0)
        self._sync_topbar_toggles()

        # Log startup event & start OpenCV webcam
        controller.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="GestureVoice Ready",
                action="Frontend initialized — live webcam & mock AI triggers active",
                confidence=1.0,
                status="info",
            )
        )
        self._start_camera()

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

        # Quick Architecture Status Card
        info_card = QFrame()
        info_card.setObjectName("SubCard")
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(12, 10, 12, 10)
        info_layout.setSpacing(4)

        mode_lbl = QLabel("FRONTEND MODE")
        mode_lbl.setStyleSheet(f"color: {COLORS['accent_fusion']}; font-size: 10px; font-weight: 700;")
        desc_lbl = QLabel("OpenCV Webcam Live\nAI Backend: Mocked")
        desc_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        ver_lbl = QLabel(f"v{__version__}")
        ver_lbl.setObjectName("MutedLabel")
        info_layout.addWidget(mode_lbl)
        info_layout.addWidget(desc_lbl)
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
        layout.setSpacing(10)

        self.page_heading = QLabel("Live Control Dashboard")
        self.page_heading.setStyleSheet("font-size: 15px; font-weight: 700;")
        layout.addWidget(self.page_heading)

        self.fusion_pill = QLabel("● Camera + Voice Active")
        self.fusion_pill.setObjectName("StatusPill")
        self.fusion_pill.setFixedHeight(26)
        layout.addWidget(self.fusion_pill)
        layout.addStretch()

        # Quick Global Toggles
        self.toggle_gesture_btn = QPushButton("Gestures: ON")
        self.toggle_gesture_btn.setCheckable(True)
        self.toggle_gesture_btn.setChecked(self.controller.gesture_enabled)
        self.toggle_gesture_btn.clicked.connect(self.controller.set_gesture_enabled)

        self.toggle_voice_btn = QPushButton("Voice: ON")
        self.toggle_voice_btn.setCheckable(True)
        self.toggle_voice_btn.setChecked(self.controller.voice_enabled)
        self.toggle_voice_btn.clicked.connect(self.controller.set_voice_enabled)

        self.stop_btn = QPushButton("Stop Operation")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.clicked.connect(self.controller.stop_all_operations)

        self.mini_hud_btn = QPushButton("Mini HUD")
        self.mini_hud_btn.clicked.connect(lambda: self.controller.hud_mode_requested.emit(True))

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

    def _sync_topbar_toggles(self, *_args) -> None:
        c = self.controller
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

    def _switch_hud_mode(self, show_hud: bool) -> None:
        if show_hud:
            # Position HUD cleanly near top-right of screen if not yet placed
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

    # --- Keyboard Shortcuts (1-8 for quick simulation when not typing in an input) ---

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
        }
        for key, fn in shortcut_map.items():
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda f=fn: self._run_if_not_typing(f))

    def _run_if_not_typing(self, fn) -> None:
        if isinstance(self.focusWidget(), QLineEdit):
            return
        fn()

    # --- OpenCV Camera Lifecycle ---

    def _start_camera(self) -> None:
        self._stop_camera()
        if not self.controller.camera_enabled:
            return
        s = self.controller.settings
        self._active_camera_index = s.camera_index
        self.camera_worker = CameraWorker(camera_index=s.camera_index, mirror=s.mirror_camera, parent=self)
        self.camera_worker.frame_ready.connect(self.dashboard_view.camera_card.on_frame_ready)
        self.camera_worker.status_changed.connect(self.controller.update_camera_status)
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

    def _on_settings_changed(self, settings) -> None:
        if self.camera_worker is not None:
            self.camera_worker.set_mirror(settings.mirror_camera)
            if settings.camera_index != self._active_camera_index and self.controller.camera_enabled:
                self._start_camera()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_camera()
        self.floating_hud.close()
        event.accept()
