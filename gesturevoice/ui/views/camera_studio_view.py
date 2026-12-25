"""Unified Camera Studio page combining AI Background Studio and AI Auto Framing."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QTabWidget, QVBoxLayout, QWidget

from gesturevoice.state import AppController
from gesturevoice.theme import COLORS
from gesturevoice.ui.views.auto_framing_view import AutoFramingView
from gesturevoice.ui.views.background_studio_view import BackgroundStudioView


class CameraStudioView(QWidget):
    """Single Camera Studio workspace with two tabs: Background Studio and Auto Framing."""

    def __init__(self, controller: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            f"QTabWidget::pane {{ border: 1px solid {COLORS['border']}; border-radius: 10px; background: {COLORS['bg_root']}; top: -1px; }}"
            f"QTabBar::tab {{ background: {COLORS['bg_surface']}; color: {COLORS['text_secondary']}; "
            f"border: 1px solid {COLORS['border_subtle']}; border-bottom: none; "
            f"padding: 7px 16px; margin-right: 4px; border-top-left-radius: 8px; border-top-right-radius: 8px; font-weight: 600; }}"
            f"QTabBar::tab:selected {{ background: {COLORS['bg_card']}; color: {COLORS['accent_vision']}; border-color: {COLORS['border']}; border-bottom: 2px solid {COLORS['accent_vision']}; }}"
        )

        self.background_studio_view = BackgroundStudioView(controller, self)
        self.auto_framing_view = AutoFramingView(controller, self)

        self.tabs.addTab(self.background_studio_view, "Background Studio")
        self.tabs.addTab(self.auto_framing_view, "Auto Framing")
        self.tabs.currentChanged.connect(lambda _idx: self.scroll_to_top())
        layout.addWidget(self.tabs, 1)

    def select_tab(self, index: int) -> None:
        if 0 <= index < self.tabs.count():
            self.tabs.setCurrentIndex(index)
            self.scroll_to_top()

    def scroll_to_top(self) -> None:
        self.background_studio_view.scroll_to_top()
        self.auto_framing_view.scroll_to_top()

    def on_live_frame(self, image, fps: float, resolution: str) -> None:
        if not self.isVisible():
            return
        if self.tabs.currentIndex() == 0:
            self.background_studio_view.on_live_frame(image, fps, resolution)
        else:
            self.auto_framing_view.on_live_frame(image, fps, resolution)
