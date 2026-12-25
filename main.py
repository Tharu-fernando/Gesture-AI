"""Entry point for GestureVoice — AI-Based Hands-Free Computer Control System."""

from __future__ import annotations

import ctypes
import logging
import platform
import sys
import traceback
from pathlib import Path

logger = logging.getLogger(__name__)


def _enable_per_monitor_v2_dpi() -> bool:
    """Enable Windows Per-Monitor V2 DPI awareness BEFORE Qt or PyAutoGUI initializes."""
    if platform.system() != "Windows":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_int
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        ok = bool(user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)))
        if not ok:
            err = ctypes.get_last_error() or ctypes.windll.kernel32.GetLastError()
            # ERROR_ACCESS_DENIED (5) means DPI awareness was already configured by host/manifest
            if err != 5:
                logger.warning("SetProcessDpiAwarenessContext(PerMonitorV2) returned 0 (Win32 error %s)", err)
        return ok
    except Exception as exc:
        logger.warning("Could not configure Per-Monitor V2 DPI awareness: %s", exc)
        return False


def _enable_windows_truststore() -> None:
    """Use the OS certificate store so optional HTTPS services work reliably on Windows."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception as exc:
        logger.warning("Windows truststore initialization skipped: %s", exc)


def _disable_windows_background_throttling() -> bool:
    """Prevent Windows 11 EcoQoS from throttling camera, voice, and Virtual Cam in the background."""
    if platform.system() != "Windows":
        return False
    try:
        class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
            _fields_ = [
                ("Version", ctypes.c_ulong),
                ("ControlMask", ctypes.c_ulong),
                ("StateMask", ctypes.c_ulong),
            ]

        state = _PROCESS_POWER_THROTTLING_STATE(Version=1, ControlMask=0x1, StateMask=0)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        kernel32.SetProcessInformation.restype = ctypes.c_int

        proc_handle = kernel32.GetCurrentProcess()
        ok = bool(
            kernel32.SetProcessInformation(
                proc_handle,
                4,  # ProcessPowerThrottling
                ctypes.byref(state),
                ctypes.sizeof(state),
            )
        )
        if not ok:
            err = ctypes.get_last_error()
            logger.warning("SetProcessInformation(ProcessPowerThrottling) failed (Win32 error %s)", err)
        return ok
    except Exception as exc:
        logger.warning("Failed to disable Windows background throttling: %s", exc)
        return False


def main() -> int:
    # 1. Configure Per-Monitor V2 DPI BEFORE QApplication & before any lazy pyautogui import
    _enable_per_monitor_v2_dpi()

    log_path: Path | None = None
    try:
        from gesturevoice.services.app_runtime import (
            SingleInstanceGuard,
            format_readiness_issues,
            run_first_run_checks,
            setup_rotating_logging,
            show_startup_error_dialog,
        )

        log_path = setup_rotating_logging()
        logger.info("GestureVoice starting up (Python %s on %s)", platform.python_version(), platform.platform())

        _enable_windows_truststore()
        _disable_windows_background_throttling()

        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication, QMessageBox

        from gesturevoice import __app_name__
        from gesturevoice.theme import build_stylesheet

        app = QApplication(sys.argv)
        app.setApplicationName(__app_name__)
        app.setStyleSheet(build_stylesheet())

        # 2. Enforce single running instance (a second launch raises the existing window)
        guard = SingleInstanceGuard()
        if not guard.acquire_or_notify_existing():
            logger.info("Another GestureVoice instance is already running; notified existing window to show.")
            return 0

        # 3. Import AppController & MainWindow AFTER QApplication so Qt owns DPI awareness
        from gesturevoice.state import AppController
        from gesturevoice.ui.main_window import MainWindow

        controller = AppController()

        # 4. Run first-run hardware & AI model readiness checks BEFORE opening the webcam
        readiness_items = run_first_run_checks(camera_index=controller.settings.camera_index)
        readiness_msg = format_readiness_issues(readiness_items)
        if readiness_msg:
            logger.warning("Startup readiness check found issues:\n%s", readiness_msg)

        window = MainWindow(controller)
        guard.second_instance_requested.connect(window.show_and_raise)
        window.show()

        if readiness_msg:
            QTimer.singleShot(
                350,
                lambda: QMessageBox.information(window, f"{__app_name__} — Setup Check", readiness_msg),
            )

        try:
            rc = app.exec()
        finally:
            guard.release()
        logger.info("GestureVoice exited cleanly with code %s", rc)
        return rc
    except Exception as exc:
        tb = traceback.format_exc()
        logger.critical("Fatal startup error: %s\n%s", exc, tb)
        try:
            from gesturevoice.services.app_runtime import show_startup_error_dialog

            show_startup_error_dialog(
                "GestureVoice — Startup Error",
                f"GestureVoice could not start:\n\n{exc}\n\n"
                "Try running run_gesturevoice.bat to repair dependencies.",
                log_path=log_path,
            )
        except Exception:
            print(f"Fatal startup error: {exc}\n{tb}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
