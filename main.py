"""Entry point for GestureVoice — AI-Based Hands-Free Computer Control System (Frontend)."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from gesturevoice import __app_name__
from gesturevoice.state import AppController
from gesturevoice.theme import build_stylesheet
from gesturevoice.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setStyleSheet(build_stylesheet())

    controller = AppController()
    window = MainWindow(controller)
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
