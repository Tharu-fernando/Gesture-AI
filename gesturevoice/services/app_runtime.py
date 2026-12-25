r"""Startup reliability utilities for GestureVoice:
- Privacy-safe rotating logs in %APPDATA%\GestureVoice\logs (never logs speech, typed text, or API keys)
- Readable startup crash dialog (works even if PySide6 failed to initialize)
- Single-instance application guard (second launch raises existing window)
- First-run hardware & AI model readiness checker with actionable fix guidance
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import re
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

logger = logging.getLogger(__name__)

_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(authorization|api[_\-]?key)\s*[:=]\s*\S+"),
    re.compile(r'(?i)(transcript|typed|speech|dictated)\s*[:=]\s*"[^"]*"'),
    re.compile(r"(?i)(transcript|typed|speech|dictated)\s*[:=]\s*'[^']*'"),
    re.compile(r"(?i)(transcript|typed|speech|dictated)\s*[:=]\s*\S+"),
    re.compile(r"(?i)([A-Z]:\\Users\\)[^\\/\s]+"),
]


class _PrivacyRedactFilter(logging.Filter):
    """Scrubs API keys, speech/typed text, and Windows usernames from all log records before writing."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            redacted = msg
            for pat in _SECRET_PATTERNS:
                if "Users" in pat.pattern:
                    redacted = pat.sub(r"\1<USER>", redacted)
                else:
                    redacted = pat.sub("[REDACTED]", redacted)
            if redacted != msg:
                record.msg = redacted
                record.args = ()
        except Exception:
            pass
        return True


def default_log_dir() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home())
    return Path(appdata) / "GestureVoice" / "logs"


def setup_rotating_logging(log_dir: Path | None = None) -> Path:
    """Configure rotating log file in %APPDATA%\\GestureVoice\\logs\\gesturevoice.log."""
    target_dir = log_dir or default_log_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / "gesturevoice.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Avoid duplicating handlers if called multiple times
    resolved = str(log_path.resolve())
    for h in root_logger.handlers:
        if isinstance(h, RotatingFileHandler) and getattr(h, "baseFilename", "") == resolved:
            return log_path

    handler = RotatingFileHandler(
        log_path,
        maxBytes=1_048_576,  # 1 MB per log file
        backupCount=4,       # up to 5 MB total history
        encoding="utf-8",
    )
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    handler.addFilter(_PrivacyRedactFilter())
    root_logger.addHandler(handler)
    return log_path


def show_startup_error_dialog(title: str, message: str, log_path: Path | None = None) -> None:
    """Show a readable native error window if GestureVoice cannot start."""
    full_msg = message
    if log_path is not None:
        full_msg += f"\n\nDetails were saved to:\n{log_path}"
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance()
        if app is not None:
            QMessageBox.critical(None, title, full_msg)
            return
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            MB_OK = 0x0
            MB_ICONERROR = 0x10
            ctypes.windll.user32.MessageBoxW(None, full_msg, title, MB_OK | MB_ICONERROR)
            return
        except Exception:
            pass
    print(f"{title}: {full_msg}")


class SingleInstanceGuard(QObject):
    """Ensures only one copy of GestureVoice runs at a time; a second launch raises the first."""

    second_instance_requested = Signal()

    def __init__(self, server_name: str = "GestureVoice-SingleInstance-v1", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._server_name = server_name
        self._server: QLocalServer | None = None

    def acquire_or_notify_existing(self) -> bool:
        """Return True if this process is the primary instance, False if an existing instance was notified."""
        probe = QLocalSocket()
        probe.connectToServer(self._server_name)
        if probe.waitForConnected(250):
            try:
                probe.write(b"RAISE\n")
                probe.flush()
                probe.waitForBytesWritten(250)
            finally:
                probe.disconnectFromServer()
            return False

        # No live instance responded — clear any stale pipe/socket from a prior crash and listen
        QLocalServer.removeServer(self._server_name)
        server = QLocalServer(self)
        if not server.listen(self._server_name):
            logger.warning("SingleInstanceGuard listen failed (%s); continuing.", server.errorString())
            return True
        server.newConnection.connect(self._on_new_connection)
        self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            sock.waitForReadyRead(150)
            _ = bytes(sock.readAll())
            sock.disconnectFromServer()
            sock.deleteLater()
            self.second_instance_requested.emit()

    def release(self) -> None:
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            self._server = None


@dataclass
class ReadinessItem:
    name: str
    ok: bool
    detail: str
    fix_hint: str = ""


def run_first_run_checks(
    *,
    assets_dir: Path | None = None,
    camera_index: int = 0,
    probe_camera_fn: Callable[[int], bool] | None = None,
    probe_mic_fn: Callable[[], bool] | None = None,
) -> list[ReadinessItem]:
    """Check camera, microphone, hand model, and offline Vosk voice model with clear fix hints."""
    assets = assets_dir or (Path(__file__).resolve().parent.parent / "assets")
    results: list[ReadinessItem] = []

    # 1. Hand model
    hand_model = assets / "hand_landmarker.task"
    if hand_model.is_file() and hand_model.stat().st_size > 100_000:
        results.append(ReadinessItem("Hand Model", True, "MediaPipe HandLandmarker ready"))
    else:
        results.append(
            ReadinessItem(
                "Hand Model",
                False,
                f"Missing {hand_model.name}",
                "Download hand_landmarker.task into gesturevoice/assets/ or select it in Settings → MediaPipe Model.",
            )
        )

    # 2. Offline Vosk voice model
    vosk_dir = assets / "vosk-model-small-en-us-0.15"
    if vosk_dir.is_dir() and any(vosk_dir.iterdir()):
        results.append(ReadinessItem("Offline Voice Model", True, "Vosk English offline model ready"))
    else:
        results.append(
            ReadinessItem(
                "Offline Voice Model",
                False,
                "Offline English voice model (vosk-model-small-en-us-0.15) not found",
                "Open Settings → Speech Recognition → Download Offline Model, or extract vosk-model-small-en-us-0.15 into gesturevoice/assets/.",
            )
        )

    # 3. Camera probe
    if probe_camera_fn is not None:
        cam_ok = bool(probe_camera_fn(camera_index))
    else:
        cam_ok = _default_probe_camera(camera_index)
    if cam_ok:
        results.append(ReadinessItem("Camera", True, f"Webcam #{camera_index} detected"))
    else:
        results.append(
            ReadinessItem(
                "Camera",
                False,
                f"Webcam #{camera_index} could not be opened",
                "Plug in your webcam, close other apps using it (or switch them to 'OBS Virtual Camera'), and check Windows Settings → Privacy → Camera.",
            )
        )

    # 4. Microphone probe
    if probe_mic_fn is not None:
        mic_ok = bool(probe_mic_fn())
    else:
        mic_ok = _default_probe_mic()
    if mic_ok:
        results.append(ReadinessItem("Microphone", True, "Microphone input detected"))
    else:
        results.append(
            ReadinessItem(
                "Microphone",
                False,
                "No working microphone input device found",
                "Connect a microphone and check Windows Settings → Privacy → Microphone (allow desktop apps).",
            )
        )

    return results


def _default_probe_camera(camera_index: int) -> bool:
    try:
        import cv2

        backend = cv2.CAP_MSMF if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(camera_index, backend)
        try:
            return bool(cap is not None and cap.isOpened())
        finally:
            if cap is not None:
                cap.release()
    except Exception:
        return False


def _default_probe_mic() -> bool:
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        return any(int(d.get("max_input_channels", 0)) > 0 for d in devs)
    except Exception:
        return False


def format_readiness_issues(items: list[ReadinessItem]) -> str:
    failed = [it for it in items if not it.ok]
    if not failed:
        return ""
    lines = ["Some GestureVoice components need attention:\n"]
    for it in failed:
        lines.append(f"• {it.name}: {it.detail}\n  How to fix: {it.fix_hint}")
    return "\n".join(lines)
