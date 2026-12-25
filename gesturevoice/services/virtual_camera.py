"""Pure-Python Windows OBS Virtual Camera shared-memory output (zero C++ build dependencies).

Implements the exact `OBSVirtualCamVideo` shared-memory ring buffer protocol from
OBS Studio (`plugins/win-dshow/shared-memory-queue.c`), allowing GestureVoice to stream
its clean processed video directly into Discord, Zoom, Google Meet, Microsoft Teams,
OBS Studio, and any application supporting `OBS Virtual Camera`.

Key commercial-grade guarantees:
- Never reports `LIVE` when the OBS Virtual Camera DirectShow driver is not installed.
- Aspect-ratio-preserving cover-crop to stable 1280×720 NV12 output (zero stretching).
- Pre-allocated NV12 buffer written via `memoryview` (eliminates per-frame heap copies).
- Optional bounded 1-slot latest-frame writer thread (`submit_rgb`) so slow consumers
  or spikes never freeze the main camera/AI pipeline or accumulate frame-buffer latency.
- Full 4-state status telemetry (`off` | `starting` | `live` | `error`) with live FPS,
  dropped-frame counter, and conversion/write latency in milliseconds.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import platform
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_VIDEO_NAME = "OBSVirtualCamVideo"
_FRAME_HEADER_SIZE = 32

_STATE_INVALID = 0
_STATE_STARTING = 1
_STATE_READY = 2
_STATE_STOPPING = 3

# Official OBS Virtual Camera DirectShow filter CLSID on Windows
_OBS_VCAM_CLSID = r"CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"

VirtualCamState = Literal["off", "starting", "live", "error"]


@dataclass
class VirtualCamStatus:
    """Structured real-time status snapshot for UI badges, telemetry, and error recovery."""

    state: VirtualCamState = "off"
    active: bool = False
    backend_available: bool = False
    backend_name: str = "OBS Virtual Camera"
    width: int = 1280
    height: int = 720
    fps: float = 0.0
    target_fps: int = 30
    frames_sent: int = 0
    frames_dropped: int = 0
    latency_ms: float = 0.0
    message: str = "Virtual Cam: OFF"
    error: str = ""

    @property
    def resolution_text(self) -> str:
        return f"{self.width}×{self.height}"


class _QueueHeader(ctypes.Structure):
    """Exact binary match to OBS Studio's `struct queue_header` on Windows x64."""

    _fields_ = [
        ("write_idx", ctypes.c_uint32),
        ("read_idx", ctypes.c_uint32),
        ("state", ctypes.c_uint32),
        ("offsets", ctypes.c_uint32 * 3),
        ("type", ctypes.c_uint32),
        ("cx", ctypes.c_uint32),
        ("cy", ctypes.c_uint32),
        ("interval", ctypes.c_uint64),
        ("reserved", ctypes.c_uint32 * 8),
    ]


def _align32(size: int) -> int:
    return (size + 31) & ~31


def get_obs_virtualcam_dll_path() -> str | None:
    """Return the registered OBS Virtual Camera DirectShow DLL path if present on disk."""
    if platform.system() != "Windows":
        return None
    try:
        import winreg

        for root in (winreg.HKEY_CLASSES_ROOT, winreg.HKEY_LOCAL_MACHINE):
            base = _OBS_VCAM_CLSID if root == winreg.HKEY_CLASSES_ROOT else rf"SOFTWARE\Classes\{_OBS_VCAM_CLSID}"
            inproc = rf"{base}\InprocServer32"
            try:
                with winreg.OpenKey(root, inproc) as key:
                    dll_path, _ = winreg.QueryValueEx(key, "")
                    cleaned = str(dll_path).strip('"')
                    if cleaned and Path(cleaned).is_file():
                        return cleaned
            except OSError:
                continue
    except Exception:
        pass
    return None


def is_obs_virtualcam_installed() -> bool:
    """Return True only if OBS Virtual Camera is registered AND its DLL file actually exists on disk."""
    return get_obs_virtualcam_dll_path() is not None


def _fit_frame_aspect(rgb_frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Aspect-ratio-preserving cover-crop + resize to `(height, width)` without stretching."""
    h, w = rgb_frame.shape[:2]
    if w == width and h == height:
        return rgb_frame

    target_ar = width / float(height)
    src_ar = w / float(max(1, h))
    if abs(src_ar - target_ar) > 0.01:
        if src_ar > target_ar:
            # Source is wider than target -> crop left/right equally
            new_w = max(2, int(round(h * target_ar)))
            x0 = max(0, (w - new_w) // 2)
            rgb_frame = rgb_frame[:, x0 : x0 + new_w]
        else:
            # Source is taller than target (e.g. 4:3 -> 16:9) -> crop top/bottom equally
            new_h = max(2, int(round(w / target_ar)))
            y0 = max(0, (h - new_h) // 2)
            rgb_frame = rgb_frame[y0 : y0 + new_h, :]

    interp = cv2.INTER_AREA if (rgb_frame.shape[1] > width or rgb_frame.shape[0] > height) else cv2.INTER_LINEAR
    return cv2.resize(rgb_frame, (width, height), interpolation=interp)


def _rgb_to_nv12_into(rgb_frame: np.ndarray, width: int, height: int, out_buf: np.ndarray) -> bool:
    """Convert an RGB uint8 image into pre-allocated NV12 buffer (zero intermediate bytes copy)."""
    fitted = _fit_frame_aspect(rgb_frame, width, height)
    i420 = cv2.cvtColor(fitted, cv2.COLOR_RGB2YUV_I420)
    y_size = width * height
    uv_size = y_size // 4
    expected = y_size + 2 * uv_size
    if out_buf.size != expected:
        return False

    flat = i420.reshape(-1)
    out_buf[:y_size] = flat[:y_size]
    out_buf[y_size::2] = flat[y_size : y_size + uv_size]
    out_buf[y_size + 1 :: 2] = flat[y_size + uv_size : expected]
    return True


def _rgb_to_nv12_bytes(rgb_frame: np.ndarray, width: int, height: int) -> bytes:
    """Compatibility helper returning NV12 bytes."""
    buf = np.empty(width * height * 3 // 2, dtype=np.uint8)
    if not _rgb_to_nv12_into(rgb_frame, width, height, buf):
        return b""
    return buf.tobytes()


class OBSVirtualCamOutput:
    """Streams live RGB frames into Windows' `OBSVirtualCamVideo` shared-memory ring buffer."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        self._width = max(2, int(width) & ~1)  # NV12 requires even width & height
        self._height = max(2, int(height) & ~1)
        self._fps = max(1, int(fps))
        self._interval_100ns = int(10_000_000 // self._fps)

        self._mmap: mmap.mmap | None = None
        self._header: _QueueHeader | None = None
        self._offsets: list[int] = [0, 0, 0]
        self._frame_bytes: int = 0
        self._nv12_buf: np.ndarray | None = None
        self._write_idx: int = 0
        self._start_ns: int = 0

        self._active: bool = False
        self._state: VirtualCamState = "off"
        self._last_message: str = "Virtual Cam: OFF"
        self._last_error: str = ""
        self._consecutive_errors: int = 0

        # Telemetry
        self._frames_sent: int = 0
        self._frames_dropped: int = 0
        self._measured_fps: float = 0.0
        self._last_latency_ms: float = 0.0
        self._fps_window_count: int = 0
        self._fps_window_ts: float = time.perf_counter()

        # Bounded 1-slot latest-frame async writer (optional, enabled via start(threaded=True))
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._writer_thread: threading.Thread | None = None
        self._writer_stop = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def state(self) -> VirtualCamState:
        return self._state

    @property
    def resolution(self) -> tuple[int, int]:
        return self._width, self._height

    def status(self) -> VirtualCamStatus:
        return VirtualCamStatus(
            state=self._state,
            active=self._active,
            backend_available=is_obs_virtualcam_installed(),
            backend_name="OBS Virtual Camera",
            width=self._width,
            height=self._height,
            fps=round(self._measured_fps, 1),
            target_fps=self._fps,
            frames_sent=self._frames_sent,
            frames_dropped=self._frames_dropped,
            latency_ms=round(self._last_latency_ms, 2),
            message=self._last_message,
            error=self._last_error,
        )

    def start(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        *,
        require_driver: bool = True,
        threaded: bool = False,
    ) -> tuple[bool, str]:
        """Create and initialize the `OBSVirtualCamVideo` shared-memory ring buffer."""
        if platform.system() != "Windows":
            self._set_error("OBS Virtual Camera shared memory is only supported on Windows.")
            return False, self._last_error

        self.stop()
        self._state = "starting"
        self._last_message = "Virtual Cam: STARTING"
        self._last_error = ""

        if require_driver and not is_obs_virtualcam_installed():
            self._set_error(
                "OBS Virtual Camera driver not found. Install free OBS Studio from obsproject.com once "
                "(OBS does not need to stay open) so Zoom, Discord, Meet & Teams list 'OBS Virtual Camera'."
            )
            return False, self._last_error

        if width is not None:
            self._width = max(2, int(width) & ~1)
        if height is not None:
            self._height = max(2, int(height) & ~1)
        if fps is not None:
            self._fps = max(1, int(fps))
            self._interval_100ns = int(10_000_000 // self._fps)

        # Ensure OBS Studio or another GestureVoice instance isn't already broadcasting to the same mapping
        kernel32 = ctypes.windll.kernel32
        existing = kernel32.OpenFileMappingW(0x0004, False, _VIDEO_NAME)  # FILE_MAP_READ
        if existing:
            kernel32.CloseHandle(existing)
            self._set_error(
                "Virtual Camera is already in use by another application (OBS Studio or another GestureVoice window). "
                "Stop it there and try again."
            )
            return False, self._last_error

        frame_size = self._width * self._height * 3 // 2
        header_size = ctypes.sizeof(_QueueHeader)
        size = _align32(header_size)

        offsets: list[int] = []
        for _ in range(3):
            offsets.append(size)
            size = _align32(size + _FRAME_HEADER_SIZE + frame_size)

        try:
            mm = mmap.mmap(-1, size, tagname=_VIDEO_NAME, access=mmap.ACCESS_WRITE)
        except OSError as exc:
            self._set_error(f"Failed to open Virtual Camera shared memory: {exc}")
            return False, self._last_error

        header = _QueueHeader.from_buffer(mm)
        header.write_idx = 0
        header.read_idx = 0
        header.state = _STATE_STARTING
        for i in range(3):
            header.offsets[i] = offsets[i]
        header.type = 0  # SHARED_QUEUE_TYPE_VIDEO
        header.cx = self._width
        header.cy = self._height
        header.interval = self._interval_100ns

        self._mmap = mm
        self._header = header
        self._offsets = offsets
        self._frame_bytes = frame_size
        self._nv12_buf = np.empty(frame_size, dtype=np.uint8)
        self._write_idx = 0
        self._start_ns = time.perf_counter_ns()
        self._frames_sent = 0
        self._frames_dropped = 0
        self._measured_fps = 0.0
        self._last_latency_ms = 0.0
        self._fps_window_count = 0
        self._fps_window_ts = time.perf_counter()
        self._consecutive_errors = 0
        self._active = True
        self._state = "live"

        # Seed an initial frame immediately so Discord/Zoom/Meet see _STATE_READY right away
        try:
            init_frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
            self.send_rgb(init_frame)
            # Reset user-visible frame counters after initial readiness seed
            self._frames_sent = 0
            self._fps_window_count = 0
            self._fps_window_ts = time.perf_counter()
        except Exception as exc:
            logger.warning("Virtual Camera initial seed frame failed: %s", exc)

        if threaded:
            self._writer_stop = False
            self._latest_frame = None
            self._frame_event.clear()
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="GestureVoice-VirtualCamWriter",
                daemon=True,
            )
            self._writer_thread.start()

        self._last_message = f"Virtual Cam: LIVE ({self._width}×{self._height} @ {self._fps} FPS)"
        return True, self._last_message

    def _set_error(self, message: str) -> None:
        self._active = False
        self._state = "error"
        self._last_error = message
        self._last_message = f"Virtual Cam: ERROR — {message}"
        logger.warning("Virtual Camera error: %s", message)

    def submit_rgb(self, rgb_frame: np.ndarray) -> bool:
        """Non-blocking bounded latest-frame submission (drops stale pending frame instead of blocking)."""
        if not self._active:
            return False
        if self._writer_thread is None or not self._writer_thread.is_alive():
            return self.send_rgb(rgb_frame)
        with self._lock:
            if self._latest_frame is not None:
                self._frames_dropped += 1
            self._latest_frame = rgb_frame
        self._frame_event.set()
        return True

    def _writer_loop(self) -> None:
        while not self._writer_stop and self._active:
            if not self._frame_event.wait(timeout=0.1):
                continue
            self._frame_event.clear()
            with self._lock:
                frame = self._latest_frame
                self._latest_frame = None
            if frame is not None and self._active:
                self.send_rgb(frame)

    def send_rgb(self, rgb_frame: np.ndarray) -> bool:
        """Convert & write one RGB uint8 frame into the next NV12 ring slot (keeps stable output resolution)."""
        if not self._active or self._mmap is None or self._header is None or self._nv12_buf is None:
            return False

        if (
            rgb_frame is None
            or not isinstance(rgb_frame, np.ndarray)
            or rgb_frame.ndim != 3
            or rgb_frame.shape[2] != 3
            or rgb_frame.dtype != np.uint8
            or rgb_frame.size == 0
        ):
            self._record_send_failure("Invalid RGB frame format received by Virtual Camera.")
            return False

        t0 = time.perf_counter()
        try:
            if not _rgb_to_nv12_into(rgb_frame, self._width, self._height, self._nv12_buf):
                self._record_send_failure("NV12 frame conversion size mismatch.")
                return False

            self._write_idx = (self._write_idx + 1) & 0xFFFFFFFF
            self._header.write_idx = self._write_idx
            slot = self._write_idx % 3
            off = self._offsets[slot]

            ts_ns = max(1, time.perf_counter_ns() - self._start_ns)
            self._mmap[off : off + 8] = bytes(ctypes.c_uint64(ts_ns))
            frame_start = off + _FRAME_HEADER_SIZE
            self._mmap[frame_start : frame_start + self._frame_bytes] = memoryview(self._nv12_buf)

            self._header.read_idx = self._write_idx
            self._header.state = _STATE_READY
        except Exception as exc:
            self._record_send_failure(f"Virtual Camera frame write failed: {exc}")
            return False

        t1 = time.perf_counter()
        self._last_latency_ms = (t1 - t0) * 1000.0
        self._consecutive_errors = 0
        self._frames_sent += 1
        self._fps_window_count += 1
        elapsed = t1 - self._fps_window_ts
        if elapsed >= 0.5:
            self._measured_fps = self._fps_window_count / elapsed
            self._fps_window_count = 0
            self._fps_window_ts = t1
            self._last_message = (
                f"Virtual Cam: LIVE ({self._width}×{self._height} @ {self._measured_fps:.0f} FPS)"
            )
        return True

    def _record_send_failure(self, reason: str) -> None:
        self._consecutive_errors += 1
        logger.warning("Virtual Camera send failure (%d): %s", self._consecutive_errors, reason)
        if self._consecutive_errors >= 5:
            self._release_handles()
            self._set_error(reason)

    def _release_handles(self) -> None:
        self._active = False
        self._writer_stop = True
        self._frame_event.set()
        wt = self._writer_thread
        if wt is not None and wt is not threading.current_thread() and wt.is_alive():
            wt.join(timeout=1.0)
        self._writer_thread = None
        with self._lock:
            self._latest_frame = None
        if self._header is not None:
            try:
                self._header.state = _STATE_STOPPING
            except Exception:
                pass
            self._header = None
        if self._mmap is not None:
            try:
                self._mmap.close()
            except Exception:
                pass
            self._mmap = None
        self._nv12_buf = None

    def stop(self) -> None:
        """Signal consumer apps that streaming stopped and release all shared-memory resources."""
        self._release_handles()
        self._state = "off"
        self._measured_fps = 0.0
        self._last_error = ""
        self._last_message = "Virtual Cam: OFF"
