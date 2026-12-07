"""Pure-Python Windows OBS Virtual Camera shared-memory output (zero C++ build dependencies).

Implements the exact `OBSVirtualCamVideo` shared-memory ring buffer protocol from
OBS Studio (`plugins/win-dshow/shared-memory-queue.c`), allowing GestureVoice to stream
its live/invisible camera feed directly into Discord, Zoom, Google Meet, Microsoft Teams,
and any app that supports `OBS Virtual Camera` — even on Python 3.15 without `pyvirtualcam`.
"""

from __future__ import annotations

import ctypes
import mmap
import platform
import time

import cv2
import numpy as np

_VIDEO_NAME = "OBSVirtualCamVideo"
_FRAME_HEADER_SIZE = 32

_STATE_INVALID = 0
_STATE_STARTING = 1
_STATE_READY = 2
_STATE_STOPPING = 3

# Official OBS Virtual Camera DirectShow filter CLSID on Windows
_OBS_VCAM_CLSID = r"CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"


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


def is_obs_virtualcam_installed() -> bool:
    """Return True only if OBS Virtual Camera is registered AND its DLL file actually exists on disk."""
    if platform.system() != "Windows":
        return False
    try:
        from pathlib import Path
        import winreg

        for root in (winreg.HKEY_CLASSES_ROOT, winreg.HKEY_LOCAL_MACHINE):
            base = _OBS_VCAM_CLSID if root == winreg.HKEY_CLASSES_ROOT else rf"SOFTWARE\Classes\{_OBS_VCAM_CLSID}"
            inproc = rf"{base}\InprocServer32"
            try:
                with winreg.OpenKey(root, inproc) as key:
                    dll_path, _ = winreg.QueryValueEx(key, "")
                    if dll_path and Path(str(dll_path).strip('"')).is_file():
                        return True
            except OSError:
                continue
    except Exception:
        pass
    return False


def _rgb_to_nv12_bytes(rgb_frame: np.ndarray, width: int, height: int) -> bytes:
    """Convert an RGB uint8 image into contiguous NV12 bytes (Y plane + interleaved UV plane)."""
    if rgb_frame.shape[1] != width or rgb_frame.shape[0] != height:
        rgb_frame = cv2.resize(rgb_frame, (width, height), interpolation=cv2.INTER_LINEAR)

    i420 = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2YUV_I420)
    y_size = width * height
    uv_size = y_size // 4

    flat = i420.reshape(-1)
    y_plane = flat[:y_size]
    u_plane = flat[y_size : y_size + uv_size]
    v_plane = flat[y_size + uv_size : y_size + 2 * uv_size]

    nv12 = np.empty(y_size + 2 * uv_size, dtype=np.uint8)
    nv12[:y_size] = y_plane
    nv12[y_size::2] = u_plane
    nv12[y_size + 1 :: 2] = v_plane
    return nv12.tobytes()


class OBSVirtualCamOutput:
    """Streams live RGB frames into Windows' `OBSVirtualCamVideo` shared memory ring buffer."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        self._width = int(width) & ~1   # NV12 requires even width & height
        self._height = int(height) & ~1
        self._fps = max(1, int(fps))
        self._interval_100ns = int(10_000_000 // self._fps)

        self._mmap: mmap.mmap | None = None
        self._header: _QueueHeader | None = None
        self._offsets: list[int] = [0, 0, 0]
        self._frame_bytes: int = 0
        self._write_idx: int = 0
        self._start_ns: int = 0
        self._active: bool = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def resolution(self) -> tuple[int, int]:
        return self._width, self._height

    def start(self, width: int | None = None, height: int | None = None, fps: int | None = None) -> tuple[bool, str]:
        """Create and initialize the `OBSVirtualCamVideo` shared-memory ring buffer."""
        if platform.system() != "Windows":
            return False, "OBS Virtual Camera shared memory is supported on Windows."

        self.stop()
        if width is not None:
            self._width = int(width) & ~1
        if height is not None:
            self._height = int(height) & ~1
        if fps is not None:
            self._fps = max(1, int(fps))
            self._interval_100ns = int(10_000_000 // self._fps)

        # Ensure OBS itself isn't already actively broadcasting to the same named mapping
        kernel32 = ctypes.windll.kernel32
        existing = kernel32.OpenFileMappingW(0x0004, False, _VIDEO_NAME)  # FILE_MAP_READ
        if existing:
            kernel32.CloseHandle(existing)
            return False, "OBS Virtual Camera is already in use by OBS Studio (stop OBS Virtual Camera first)."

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
            return False, f"Failed to open Virtual Camera shared memory: {exc}"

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
        self._write_idx = 0
        self._start_ns = time.perf_counter_ns()
        self._active = True

        if not is_obs_virtualcam_installed():
            return (
                True,
                "Virtual Cam buffer active (install OBS Studio from obsproject.com so Discord lists 'OBS Virtual Camera')",
            )
        return True, f"Streaming to OBS Virtual Camera ({self._width}×{self._height} @ {self._fps} FPS)"

    def send_rgb(self, rgb_frame: np.ndarray) -> bool:
        """Write one RGB uint8 frame into the next NV12 ring slot."""
        if not self._active or self._mmap is None or self._header is None:
            return False

        # Re-init cleanly if input webcam resolution changed
        h, w = rgb_frame.shape[:2]
        even_w, even_h = w & ~1, h & ~1
        if even_w > 0 and even_h > 0 and (even_w != self._width or even_h != self._height):
            ok, _ = self.start(even_w, even_h, self._fps)
            if not ok:
                return False

        nv12 = _rgb_to_nv12_bytes(rgb_frame, self._width, self._height)
        if len(nv12) != self._frame_bytes:
            return False

        self._write_idx = (self._write_idx + 1) & 0xFFFFFFFF
        self._header.write_idx = self._write_idx
        slot = self._write_idx % 3
        off = self._offsets[slot]

        ts_ns = max(1, time.perf_counter_ns() - self._start_ns)
        ts_bytes = ctypes.c_uint64(ts_ns)
        self._mmap[off : off + 8] = bytes(ts_bytes)
        frame_start = off + _FRAME_HEADER_SIZE
        self._mmap[frame_start : frame_start + self._frame_bytes] = nv12

        self._header.read_idx = self._write_idx
        self._header.state = _STATE_READY
        return True

    def stop(self) -> None:
        """Signal consumer apps that streaming stopped and release shared memory."""
        self._active = False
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
