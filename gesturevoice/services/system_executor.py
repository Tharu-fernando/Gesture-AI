"""Real OS Automation Executor for GestureVoice (Windows-optimized with safe fallbacks)."""

from __future__ import annotations

import ctypes
import logging
import math
import os
import re
import platform
import shutil
import subprocess
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path

from PIL import ImageGrab

logger = logging.getLogger(__name__)

# User-facing message when Windows UIPI blocks simulated input to an elevated app
UIPI_BLOCKED_MESSAGE = "Windows does not allow control of this app"


class _LazyPyAutoGUI:
    """Delays importing pyautogui until first actual call so it never forces legacy System DPI
    awareness before Qt initializes Per-Monitor V2 DPI awareness on Windows."""

    def __init__(self) -> None:
        self._mod = None

    def _load(self):
        if self._mod is None:
            import pyautogui as _pg

            _pg.PAUSE = 0
            _pg.FAILSAFE = True
            self._mod = _pg
        return self._mod

    def __getattr__(self, name: str):
        return getattr(self._load(), name)


pyautogui = _LazyPyAutoGUI()

# Windows virtual key codes for media & volume control
_VK_VOLUME_MUTE = 0xAD
_VK_VOLUME_DOWN = 0xAE
_VK_VOLUME_UP = 0xAF
_VK_MEDIA_NEXT_TRACK = 0xB0
_VK_MEDIA_PREV_TRACK = 0xB1
_VK_MEDIA_STOP = 0xB2
_VK_MEDIA_PLAY_PAUSE = 0xB3
_KEYEVENTF_KEYUP = 0x0002

# Native Win32 SendInput mouse constants (reliable on Windows Desktop & File Explorer)
_INPUT_MOUSE = 0
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_HWHEEL = 0x01000
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000
_WHEEL_DELTA = 120

# Browser keyboard shortcuts (Chrome / Edge / Firefox share these)
_BROWSER_HOTKEYS: dict[str, tuple[tuple[str, ...], str]] = {
    "back": (("alt", "left"), "Browser: went back"),
    "forward": (("alt", "right"), "Browser: went forward"),
    "refresh": (("f5",), "Browser: refreshed page"),
    "new_tab": (("ctrl", "t"), "Browser: opened new tab"),
    "close_tab": (("ctrl", "w"), "Browser: closed tab"),
    "next_tab": (("ctrl", "tab"), "Browser: next tab"),
    "prev_tab": (("ctrl", "shift", "tab"), "Browser: previous tab"),
    "page_down": (("pagedown",), "Scrolled one page down"),
    "page_up": (("pageup",), "Scrolled one page up"),
    "top": (("home",), "Jumped to top of page"),
    "bottom": (("end",), "Jumped to bottom of page"),
    "zoom_in": (("ctrl", "="), "Zoomed in"),
    "zoom_out": (("ctrl", "-"), "Zoomed out"),
    "zoom_reset": (("ctrl", "0"), "Reset zoom"),
    "fullscreen": (("f11",), "Toggled full screen"),
}

# Editing / MS Paint keyboard shortcuts
_EDIT_HOTKEYS: dict[str, tuple[tuple[str, ...], str]] = {
    "undo": (("ctrl", "z"), "Undo (Ctrl+Z)"),
    "redo": (("ctrl", "y"), "Redo (Ctrl+Y)"),
    "brush_bigger": (("ctrl", "add"), "Brush size increased (Ctrl+Num +)"),
    "brush_smaller": (("ctrl", "subtract"), "Brush size decreased (Ctrl+Num -)"),
    "save": (("ctrl", "s"), "Save (Ctrl+S)"),
    "select_all": (("ctrl", "a"), "Select all (Ctrl+A)"),
    "copy": (("ctrl", "c"), "Copy (Ctrl+C)"),
    "paste": (("ctrl", "v"), "Paste (Ctrl+V)"),
}


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]


def _win32_mouse_flag(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
    mi = _MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, 0)
    inp = _INPUT(type=_INPUT_MOUSE, union=_INPUT_UNION(mi=mi))
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _foreground_window_info() -> tuple[str, str]:
    """Return (window title, process exe name) of the active window on Windows."""
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return "", ""
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value

    exe = ""
    pid = ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if handle:
        try:
            size = ctypes.c_ulong(520)
            path_buf = ctypes.create_unicode_buffer(size.value)
            if kernel32.QueryFullProcessImageNameW(handle, 0, path_buf, ctypes.byref(size)):
                exe = Path(path_buf.value).name.lower()
        finally:
            kernel32.CloseHandle(handle)
    return title, exe


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def _get_virtual_screen_rect() -> tuple[int, int, int, int]:
    """Return `(left, top, width, height)` spanning all monitors with DPI awareness."""
    if platform.system() == "Windows":
        try:
            u32 = ctypes.windll.user32
            left = int(u32.GetSystemMetrics(76))    # SM_XVIRTUALSCREEN
            top = int(u32.GetSystemMetrics(77))     # SM_YVIRTUALSCREEN
            width = int(u32.GetSystemMetrics(78))   # SM_CXVIRTUALSCREEN
            height = int(u32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
            if width > 0 and height > 0:
                return left, top, width, height
        except Exception:
            pass
    w, h = pyautogui.size()
    return 0, 0, int(w), int(h)


def _get_primary_screen_size() -> tuple[int, int]:
    """Return primary monitor `(width, height)` via Win32 without importing pyautogui at startup."""
    if platform.system() == "Windows":
        try:
            u32 = ctypes.windll.user32
            w = int(u32.GetSystemMetrics(0))  # SM_CXSCREEN
            h = int(u32.GetSystemMetrics(1))  # SM_CYSCREEN
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass
    w, h = pyautogui.size()
    return int(w), int(h)


def _is_process_elevated_win32(process_handle: int) -> bool | None:
    """Return True if the given Win32 process handle has an elevated (admin) token, False if not, None on error."""
    try:
        advapi32 = ctypes.windll.advapi32
        kernel32 = ctypes.windll.kernel32
        token = ctypes.c_void_p(0)
        TOKEN_QUERY = 0x0008
        if not advapi32.OpenProcessToken(ctypes.c_void_p(process_handle), TOKEN_QUERY, ctypes.byref(token)):
            return None
        try:
            elevation = ctypes.c_ulong(0)
            ret_len = ctypes.c_ulong(0)
            TokenElevation = 20
            ok = advapi32.GetTokenInformation(
                token,
                TokenElevation,
                ctypes.byref(elevation),
                ctypes.sizeof(elevation),
                ctypes.byref(ret_len),
            )
            if not ok:
                return None
            return bool(elevation.value)
        finally:
            kernel32.CloseHandle(token)
    except Exception:
        return None


_SELF_ELEVATED_CACHE: bool | None = None


def _is_current_process_elevated() -> bool:
    global _SELF_ELEVATED_CACHE
    if _SELF_ELEVATED_CACHE is not None:
        return _SELF_ELEVATED_CACHE
    if platform.system() != "Windows":
        _SELF_ELEVATED_CACHE = False
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        res = _is_process_elevated_win32(int(kernel32.GetCurrentProcess()))
        _SELF_ELEVATED_CACHE = bool(res)
    except Exception:
        _SELF_ELEVATED_CACHE = False
    return _SELF_ELEVATED_CACHE


def _is_foreground_window_higher_privilege() -> bool:
    """Detect whether the active Windows foreground app has higher privileges (UIPI blocks SendInput)."""
    if platform.system() != "Windows":
        return False
    if _is_current_process_elevated():
        return False
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == 0 or pid.value == os.getpid():
            return False
        kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid.value)
        if not handle:
            # ERROR_ACCESS_DENIED (5) indicates a protected / elevated process (e.g. Task Manager / UAC)
            err = ctypes.windll.kernel32.GetLastError()
            return err == 5
        try:
            elev = _is_process_elevated_win32(int(handle))
            if elev is None:
                # OpenProcessToken denied on elevated process
                return ctypes.windll.kernel32.GetLastError() == 5
            return bool(elev)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


class _CursorGlide:
    """Moves the real cursor toward the latest hand target at ~144 Hz (used for Paint Draw Mode).

    Sleeps completely idle (0 Hz wakeups) when no Paint glide target is active, and stops cleanly
    on `close()` so no background thread leaks after app exit.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._stop_flag = False
        self._target: tuple[float, float] | None = None
        self._drag = False
        self._cur: tuple[float, float] | None = None
        self._last_update = 0.0
        self._last_px: tuple[int, int] | None = None
        self._vrect = (0, 0, 1920, 1080)
        self._thread = threading.Thread(target=self._run, name="CursorGlide", daemon=True)
        self._thread.start()

    def set_screen(self, w: int, h: int, left: int = 0, top: int = 0) -> None:
        self._vrect = (left, top, max(1, w), max(1, h))

    def set_target(self, x: int, y: int, drag: bool) -> None:
        with self._wake:
            self._target = (float(x), float(y))
            self._drag = drag
            self._last_update = time.perf_counter()
            self._wake.notify()

    def stop_gliding(self) -> None:
        with self._wake:
            self._target = None
            self._cur = None
            self._last_px = None

    def close(self) -> None:
        with self._wake:
            self._stop_flag = True
            self._target = None
            self._cur = None
            self._last_px = None
            self._wake.notify_all()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.5)

    def snap(self) -> None:
        """Jump to the target immediately (used right before pen-down / clicks)."""
        with self._lock:
            if self._target is None:
                return
            self._cur = self._target
            self._apply(int(round(self._cur[0])), int(round(self._cur[1])), self._drag)

    def _apply(self, x: int, y: int, drag: bool) -> None:
        if (x, y) == self._last_px:
            return
        self._last_px = (x, y)
        if drag:
            vl, vt, vw, vh = self._vrect
            ax = int((x - vl) * 65535 / max(1, vw - 1))
            ay = int((y - vt) * 65535 / max(1, vh - 1))
            _win32_mouse_flag(
                _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
                max(0, min(65535, ax)),
                max(0, min(65535, ay)),
            )
        else:
            ctypes.windll.user32.SetCursorPos(x, y)

    def _run(self) -> None:
        tau = 0.007
        last = time.perf_counter()
        while True:
            with self._wake:
                while not self._stop_flag and self._target is None:
                    self._wake.wait()
                if self._stop_flag:
                    return
                now = time.perf_counter()
                if now - self._last_update > 0.25:
                    self._target = None
                    self._cur = None
                    self._last_px = None
                    continue
                dt = max(0.001, min(0.05, now - last))
                last = now
                if self._cur is None:
                    pt = _POINT()
                    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                    self._cur = (float(pt.x), float(pt.y))
                k = 1.0 - math.exp(-dt / tau)
                cx = self._cur[0] + (self._target[0] - self._cur[0]) * k
                cy = self._cur[1] + (self._target[1] - self._cur[1]) * k
                self._cur = (cx, cy)
                self._apply(int(round(cx)), int(round(cy)), self._drag)
            time.sleep(1.0 / 144.0)


class SystemExecutor:
    """Executes real mouse, scroll, screenshot, application, and media commands on the computer."""

    def __init__(self, mouse_backend=None) -> None:
        self._is_windows = platform.system() == "Windows"
        self._mouse_backend = mouse_backend  # Optional mock backend for safe automated testing
        self._vleft, self._vtop, self._screen_w, self._screen_h = (
            mouse_backend.virtual_screen_rect() if mouse_backend is not None else _get_virtual_screen_rect()
        )
        self._primary_w, self._primary_h = (
            (self._screen_w, self._screen_h) if mouse_backend is not None else _get_primary_screen_size()
        )
        self._screenshot_dir = Path.home() / "Pictures" / "GestureVoice Screenshots"
        self._music_triggered = False
        self._pen_down = False
        self._dragging = False
        self._mouse_lock = threading.Lock()
        self._subpx_x: float | None = None
        self._subpx_y: float | None = None
        self._last_applied_xy: tuple[int, int] | None = None
        self._last_screen_refresh_ts: float = time.perf_counter()
        self._uipi_cache_ts: float = 0.0
        self._uipi_blocked: bool = False
        self._submit_cancel_event = threading.Event()
        self._glide = _CursorGlide() if (self._is_windows and mouse_backend is None) else None
        if self._glide is not None:
            self._glide.set_screen(self._screen_w, self._screen_h, self._vleft, self._vtop)

    @property
    def pen_down(self) -> bool:
        return self._pen_down

    @property
    def dragging(self) -> bool:
        return self._dragging

    @property
    def primary_screen_size(self) -> tuple[int, int]:
        return int(self._primary_w), int(self._primary_h)

    def get_virtual_screen_rect(self) -> tuple[int, int, int, int]:
        return self._vleft, self._vtop, self._screen_w, self._screen_h

    def refresh_screen_size(self) -> tuple[int, int]:
        if self._mouse_backend is not None:
            self._vleft, self._vtop, self._screen_w, self._screen_h = self._mouse_backend.virtual_screen_rect()
            self._primary_w, self._primary_h = self._screen_w, self._screen_h
        else:
            self._vleft, self._vtop, self._screen_w, self._screen_h = _get_virtual_screen_rect()
            self._primary_w, self._primary_h = _get_primary_screen_size()
        self._last_screen_refresh_ts = time.perf_counter()
        if self._glide is not None:
            self._glide.set_screen(self._screen_w, self._screen_h, self._vleft, self._vtop)
        return self._screen_w, self._screen_h

    def is_foreground_blocked_by_uipi(self, force: bool = False) -> bool:
        """Return True if the active foreground app has higher Windows privileges (UIPI blocks SendInput)."""
        if self._mouse_backend is not None:
            fn = getattr(self._mouse_backend, "is_foreground_elevated", None)
            blocked = bool(fn()) if callable(fn) else False
            self._uipi_blocked = blocked
            return blocked
        now = time.perf_counter()
        if not force and (now - self._uipi_cache_ts) < 0.15:
            return self._uipi_blocked
        self._uipi_cache_ts = now
        self._uipi_blocked = _is_foreground_window_higher_privilege()
        return self._uipi_blocked

    @property
    def last_uipi_blocked(self) -> bool:
        return self._uipi_blocked

    def _get_cursor_pos(self) -> tuple[int, int]:
        if self._mouse_backend is not None:
            return self._mouse_backend.get_cursor_pos()
        if self._is_windows:
            pt = _POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return int(pt.x), int(pt.y)
        p = pyautogui.position()
        return int(p.x), int(p.y)

    def _set_cursor_pos(self, x: int, y: int, drag: bool = False) -> None:
        if self._mouse_backend is not None:
            self._mouse_backend.set_cursor_pos(x, y, drag=drag)
            return
        if self._is_windows:
            if drag:
                ax = int((x - self._vleft) * 65535 / max(1, self._screen_w - 1))
                ay = int((y - self._vtop) * 65535 / max(1, self._screen_h - 1))
                _win32_mouse_flag(
                    _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
                    max(0, min(65535, ax)),
                    max(0, min(65535, ay)),
                )
            else:
                ctypes.windll.user32.SetCursorPos(x, y)
        else:
            pyautogui.moveTo(x, y, _pause=False)

    # ------------------------------------------------------------------
    # Hand Gesture OS Actions
    # ------------------------------------------------------------------

    def move_cursor_by_delta(self, dx_px: float, dy_px: float, drag: bool = False) -> tuple[int, int]:
        """Move the OS cursor by relative sub-pixel delta across all monitors (touchpad-style)."""
        with self._mouse_lock:
            if self._glide is not None:
                self._glide.stop_gliding()
            # Keep multi-monitor / mixed-DPI virtual desktop bounds fresh automatically
            if self._mouse_backend is None and (time.perf_counter() - self._last_screen_refresh_ts) >= 2.5:
                self._vleft, self._vtop, self._screen_w, self._screen_h = _get_virtual_screen_rect()
                self._last_screen_refresh_ts = time.perf_counter()
            cur_x, cur_y = self._get_cursor_pos()
            # Re-sync accumulator if the user moved the physical mouse externally
            if (
                self._subpx_x is None
                or self._subpx_y is None
                or self._last_applied_xy is None
                or abs(cur_x - self._last_applied_xy[0]) > 4
                or abs(cur_y - self._last_applied_xy[1]) > 4
            ):
                self._subpx_x = float(cur_x)
                self._subpx_y = float(cur_y)

            min_x = self._vleft
            max_x = self._vleft + self._screen_w - 1
            min_y = self._vtop
            max_y = self._vtop + self._screen_h - 1

            self._subpx_x = max(float(min_x), min(float(max_x), self._subpx_x + float(dx_px)))
            self._subpx_y = max(float(min_y), min(float(max_y), self._subpx_y + float(dy_px)))

            tx = int(round(self._subpx_x))
            ty = int(round(self._subpx_y))
            if (tx, ty) != self._last_applied_xy:
                self._set_cursor_pos(tx, ty, drag=drag or self._dragging)
                self._last_applied_xy = (tx, ty)
            return tx, ty

    def move_cursor_normalized(self, nx: float, ny: float) -> tuple[int, int]:
        """Move the OS mouse cursor to normalized virtual-screen coordinates (0..1, 0..1)."""
        x = max(self._vleft, min(self._vleft + self._screen_w - 1, self._vleft + int(nx * self._screen_w)))
        y = max(self._vtop, min(self._vtop + self._screen_h - 1, self._vtop + int(ny * self._screen_h)))
        if self._mouse_backend is not None:
            self._mouse_backend.set_cursor_pos(x, y, drag=False)
        elif self._glide is not None:
            self._glide.set_target(x, y, drag=False)
        else:
            pyautogui.moveTo(x, y, _pause=False)
        return x, y

    def click_mouse(self) -> str:
        """Perform a crisp native left click (works reliably on Desktop & File Explorer)."""
        if self.is_foreground_blocked_by_uipi(force=True):
            return UIPI_BLOCKED_MESSAGE
        if self._mouse_backend is not None:
            self._mouse_backend.left_click()
            return "Left mouse click executed"
        if self._glide is not None:
            self._glide.snap()
        if self._is_windows:
            _win32_mouse_flag(_MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.018)
            _win32_mouse_flag(_MOUSEEVENTF_LEFTUP)
        else:
            pyautogui.click(_pause=False)
        return "Left mouse click executed"

    def double_click_mouse(self) -> str:
        """Perform a clean native double-click to open Desktop icons & File Explorer folders."""
        if self.is_foreground_blocked_by_uipi(force=True):
            return UIPI_BLOCKED_MESSAGE
        if self._mouse_backend is not None:
            self._mouse_backend.double_click()
            return "Double-click executed (open folder / item)"
        if self._glide is not None:
            self._glide.snap()
        if self._is_windows:
            for idx in range(2):
                _win32_mouse_flag(_MOUSEEVENTF_LEFTDOWN)
                time.sleep(0.018)
                _win32_mouse_flag(_MOUSEEVENTF_LEFTUP)
                if idx == 0:
                    time.sleep(0.055)
        else:
            pyautogui.doubleClick(_pause=False)
        return "Double-click executed (open folder / item)"

    def right_click_mouse(self) -> str:
        """Perform a crisp native right-click (context menu)."""
        if self.is_foreground_blocked_by_uipi(force=True):
            return UIPI_BLOCKED_MESSAGE
        if self._mouse_backend is not None:
            self._mouse_backend.right_click()
            return "Right-click executed"
        if self._glide is not None:
            self._glide.snap()
        if self._is_windows:
            _win32_mouse_flag(_MOUSEEVENTF_RIGHTDOWN)
            time.sleep(0.018)
            _win32_mouse_flag(_MOUSEEVENTF_RIGHTUP)
        else:
            pyautogui.rightClick(_pause=False)
        return "Right-click executed"

    def mouse_down_left(self) -> str:
        """Press and hold the left mouse button for drag operations."""
        if self.is_foreground_blocked_by_uipi(force=True):
            return UIPI_BLOCKED_MESSAGE
        with self._mouse_lock:
            if self._dragging:
                return ""
            self._dragging = True
            if self._mouse_backend is not None:
                self._mouse_backend.left_down()
            elif self._is_windows:
                _win32_mouse_flag(_MOUSEEVENTF_LEFTDOWN)
            else:
                pyautogui.mouseDown(_pause=False)
        return "Drag started"

    def mouse_up_left(self) -> str:
        """Release the left mouse button to finish a drag / drop."""
        with self._mouse_lock:
            if not self._dragging:
                return ""
            self._dragging = False
            if self._mouse_backend is not None:
                self._mouse_backend.left_up()
            elif self._is_windows:
                _win32_mouse_flag(_MOUSEEVENTF_LEFTUP)
            else:
                pyautogui.mouseUp(_pause=False)
        return "Dropped"

    def release_all_mouse_buttons(self) -> None:
        """Safety release: guarantees no mouse button or Paint pen can ever remain stuck down."""
        self.mouse_up_left()
        self.pen_release()
        if self._glide is not None:
            self._glide.stop_gliding()

    def release_all_inputs(self) -> None:
        """Emergency release: release mouse buttons, held modifier keys, and cancel pending submit timers."""
        self._submit_cancel_event.set()
        self.release_all_mouse_buttons()
        if self._mouse_backend is not None:
            fn = getattr(self._mouse_backend, "release_modifier_keys", None)
            if callable(fn):
                fn()
            return
        if self._is_windows:
            user32 = ctypes.windll.user32
            # Release only modifiers currently reported down so we never inject stray key-up events
            for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5):
                try:
                    if user32.GetAsyncKeyState(vk) & 0x8000:
                        user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)
                except Exception:
                    pass

    def close(self) -> None:
        """Release all inputs and cleanly terminate the background _CursorGlide helper thread."""
        self.release_all_inputs()
        if self._glide is not None:
            self._glide.close()

    def scroll_smooth(self, wheel_units: int) -> str:
        """Smooth high-resolution vertical scroll (120 units = 1 standard wheel notch)."""
        if wheel_units == 0:
            return ""
        if self.is_foreground_blocked_by_uipi():
            return UIPI_BLOCKED_MESSAGE
        if self._mouse_backend is not None:
            self._mouse_backend.scroll(int(wheel_units))
        elif self._is_windows:
            _win32_mouse_flag(_MOUSEEVENTF_WHEEL, data=int(wheel_units))
        else:
            pyautogui.scroll(int(wheel_units), _pause=False)
        return "Scrolled up" if wheel_units > 0 else "Scrolled down"

    def scroll(self, ticks: int) -> str:
        """Scroll vertically. Positive ticks = scroll up, negative = scroll down."""
        if ticks == 0:
            return ""
        return self.scroll_smooth(int(ticks * 90))

    def hscroll(self, ticks: int) -> str:
        """Scroll horizontally. Positive ticks = scroll right, negative = scroll left."""
        if ticks == 0:
            return ""
        units = int(ticks * 90)
        if self._mouse_backend is not None:
            self._mouse_backend.hscroll(units)
        elif self._is_windows:
            # pyautogui.hscroll falls back to vertical scrolling on Windows, so use native HWHEEL
            _win32_mouse_flag(_MOUSEEVENTF_HWHEEL, data=units)
        else:
            pyautogui.hscroll(units, _pause=False)
        return "Scrolled right" if ticks > 0 else "Scrolled left"

    # ------------------------------------------------------------------
    # Draw Mode (MS Paint): pen down / drag / pen up
    # ------------------------------------------------------------------

    def drag_cursor_normalized(self, nx: float, ny: float) -> tuple[int, int]:
        """Move the cursor with a real mouse-move input event so held-button drags paint strokes."""
        x = max(self._vleft, min(self._vleft + self._screen_w - 1, self._vleft + int(nx * self._screen_w)))
        y = max(self._vtop, min(self._vtop + self._screen_h - 1, self._vtop + int(ny * self._screen_h)))
        if self._mouse_backend is not None:
            self._mouse_backend.set_cursor_pos(x, y, drag=True)
        elif self._glide is not None:
            self._glide.set_target(x, y, drag=True)
        else:
            pyautogui.moveTo(x, y, _pause=False)
        return x, y

    def pen_press(self) -> str:
        if self._pen_down:
            return ""
        self._pen_down = True
        if self._mouse_backend is not None:
            self._mouse_backend.left_down()
            return "Pen down (drawing)"
        if self._glide is not None:
            self._glide.snap()  # press exactly where the pen is, no stroke tail
        if self._is_windows:
            _win32_mouse_flag(_MOUSEEVENTF_LEFTDOWN)
        else:
            pyautogui.mouseDown(_pause=False)
        return "Pen down (drawing)"

    def pen_release(self) -> str:
        if not self._pen_down:
            return ""
        self._pen_down = False
        if self._mouse_backend is not None:
            self._mouse_backend.left_up()
            return "Pen up"
        if self._is_windows:
            _win32_mouse_flag(_MOUSEEVENTF_LEFTUP)
        else:
            pyautogui.mouseUp(_pause=False)
        return "Pen up"

    def is_paint_foreground(self) -> bool:
        """True when Microsoft Paint is the active window."""
        if not self._is_windows:
            return False
        try:
            title, exe = _foreground_window_info()
        except Exception as exc:
            logger.warning("Foreground window lookup failed in is_paint_foreground: %s", exc)
            return False
        return exe == "mspaint.exe" or title.endswith("- Paint") or title == "Paint"

    def open_paint(self) -> str:
        if self._is_windows:
            try:
                subprocess.Popen(["mspaint.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return "Opened MS Paint (Draw Mode activates when Paint is in front)"
            except OSError:
                try:
                    os.startfile("ms-paint:")
                    return "Opened MS Paint (Draw Mode activates when Paint is in front)"
                except OSError:
                    pass
        return "Could not open MS Paint"

    # ------------------------------------------------------------------
    # Web Search & Browsing
    # ------------------------------------------------------------------

    def _browser_exe(self, browser: str) -> str | None:
        pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        local = os.environ.get("LOCALAPPDATA", "")
        b = browser.lower()
        if "chrome" in b:
            cands = [
                Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
                Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe",
                Path(local) / "Google" / "Chrome" / "Application" / "chrome.exe",
            ]
        elif "edge" in b:
            cands = [
                Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            ]
        elif "firefox" in b:
            cands = [
                Path(pf) / "Mozilla Firefox" / "firefox.exe",
                Path(pf86) / "Mozilla Firefox" / "firefox.exe",
            ]
        elif "brave" in b:
            cands = [
                Path(pf) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                Path(local) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
            ]
        else:
            return None
        for c in cands:
            if c.is_file():
                return str(c)
        return None

    def open_url(self, url: str, browser: str = "System default", submit_when_title: str = "") -> str:
        """Open a URL in the chosen browser (falls back to the system default browser).

        submit_when_title: for AI chat pages that may only pre-fill the question box, press Enter
        once a window whose title contains this text is in front and has had time to load.
        """
        exe = self._browser_exe(browser)
        if exe:
            subprocess.Popen([exe, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            where = f"in {browser}"
        else:
            webbrowser.open(url, new=2)
            where = "in default browser"
        if submit_when_title and self._is_windows:
            self._submit_cancel_event.clear()
            threading.Thread(
                target=self._submit_when_ready, args=(submit_when_title.lower(),), daemon=True
            ).start()
        return f"Opened {where}"

    def _submit_when_ready(self, title_part: str, timeout: float = 15.0) -> None:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if self._submit_cancel_event.wait(timeout=0.5):
                return
            try:
                title, _ = _foreground_window_info()
            except Exception:
                return
            if title_part in title.lower():
                if self._submit_cancel_event.wait(timeout=2.5):
                    return
                try:
                    title, _ = _foreground_window_info()
                except Exception:
                    return
                if title_part in title.lower():  # still the AI chat window in front -> safe to submit
                    pyautogui.press("enter", _pause=False)
                return

    # Built-in Windows apps that have no Start-menu shortcut file
    _SHELL_APPS: dict[str, str] = {
        "settings": "ms-settings:",
        "windows settings": "ms-settings:",
        "calculator": "calc.exe",
        "camera": "microsoft.windows.camera:",
        "microsoft store": "ms-windows-store:",
        "store": "ms-windows-store:",
        "file explorer": "explorer.exe",
        "explorer": "explorer.exe",
        "files": "explorer.exe",
        "my files": "explorer.exe",
        "task manager": "taskmgr.exe",
        "notepad": "notepad.exe",
        "paint": "mspaint.exe",
        "command prompt": "cmd.exe",
        "cmd": "cmd.exe",
        "control panel": "control.exe",
        "photos": "ms-photos:",
        "clock": "ms-clock:",
        "alarms": "ms-clock:",
        "mail": "outlookmail:",
        "calendar": "outlookcal:",
        "maps": "bingmaps:",
        "snipping tool": "ms-screenclip:",
    }

    def _start_menu_shortcuts(self) -> list[Path]:
        if getattr(self, "_shortcut_cache", None) is None:
            roots = [
                Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
                Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            ]
            found: list[Path] = []
            for root in roots:
                if root.is_dir():
                    found.extend(p for p in root.rglob("*.lnk") if "uninstall" not in p.stem.lower())
            self._shortcut_cache = found
        return self._shortcut_cache

    def open_app(self, name: str, exact_only: bool = False) -> str | None:
        """Launch an installed app by spoken name via its Start-menu shortcut. None if not found.

        exact_only: only launch when the name matches a shortcut exactly (used before website
        handling, so "open google" still opens google.com rather than "Google Chrome")."""
        if not self._is_windows:
            return None
        key = re.sub(r"[^a-z0-9+ ]", "", name.lower()).strip()
        if not key:
            return None
        if key in self._SHELL_APPS:
            target = self._SHELL_APPS[key]
            try:
                if target.endswith(".exe"):
                    subprocess.Popen([target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    os.startfile(target)
                return f"Opened {name.title()}"
            except OSError:
                pass

        compact = key.replace(" ", "")
        best: tuple[int, Path] | None = None
        for lnk in self._start_menu_shortcuts():
            stem = re.sub(r"[^a-z0-9+ ]", "", lnk.stem.lower())
            stem_c = stem.replace(" ", "")
            if stem == key or stem_c == compact:
                score = 0
            elif stem.startswith(key) or stem_c.startswith(compact):
                score = 1
            elif re.search(rf"\b{re.escape(key)}\b", stem):
                score = 2
            else:
                continue
            if exact_only and score > 0:
                continue
            cand = (score * 1000 + len(stem), lnk)
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None:
            return None
        try:
            os.startfile(str(best[1]))
            return f"Opened {best[1].stem}"
        except OSError:
            return None

    def browser_action(self, action: str) -> str:
        entry = _BROWSER_HOTKEYS.get(action)
        if entry is None:
            return f"Unknown browser action: {action}"
        keys, msg = entry
        pyautogui.hotkey(*keys, _pause=False)
        return msg

    def edit_action(self, action: str) -> str:
        entry = _EDIT_HOTKEYS.get(action)
        if entry is None:
            return f"Unknown edit action: {action}"
        keys, msg = entry
        pyautogui.hotkey(*keys, _pause=False)
        return msg

    def open_folder(self, folder_key: str) -> str:
        """Open a standard user folder (Desktop, Downloads, Documents, Pictures, Music, Videos, Screenshots)."""
        home = Path.home()
        folder_map = {
            "desktop": home / "Desktop",
            "downloads": home / "Downloads",
            "documents": home / "Documents",
            "pictures": home / "Pictures",
            "music": home / "Music",
            "videos": home / "Videos",
            "screenshots": self._screenshot_dir if self._screenshot_dir.exists() else home / "Pictures" / "Screenshots",
        }
        target = folder_map.get(folder_key.strip().lower(), home)
        target.mkdir(parents=True, exist_ok=True)
        if self._is_windows:
            os.startfile(str(target))
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return f"Opened {target.name} folder"

    def system_action(self, action: str) -> str:
        """Execute OS-level volume, media, and window management controls."""
        act = action.strip().lower()
        if act == "screenshot":
            return self.take_screenshot()
        if act == "volume_up":
            for _ in range(3):
                self._tap_vk(_VK_VOLUME_UP)
            return "Turned volume up"
        if act == "volume_down":
            for _ in range(3):
                self._tap_vk(_VK_VOLUME_DOWN)
            return "Turned volume down"
        if act == "mute":
            self._tap_vk(_VK_VOLUME_MUTE)
            return "Toggled system mute"
        if act == "play_music":
            return self.play_music()
        if act == "pause_media":
            self._tap_vk(_VK_MEDIA_PLAY_PAUSE)
            return "Toggled media play/pause"
        if act == "next_track":
            self._tap_vk(_VK_MEDIA_NEXT_TRACK)
            return "Skipped to next track"
        if act == "prev_track":
            self._tap_vk(_VK_MEDIA_PREV_TRACK)
            return "Went to previous track"
        if act == "minimize_window":
            pyautogui.hotkey("win", "down", _pause=False)
            return "Minimized the active window"
        if act == "maximize_window":
            pyautogui.hotkey("win", "up", _pause=False)
            return "Maximized the active window"
        if act == "close_window":
            pyautogui.hotkey("alt", "f4", _pause=False)
            return "Closed the active window"
        if act == "switch_window":
            pyautogui.hotkey("alt", "tab", _pause=False)
            return "Switched to next window"
        if act == "show_desktop":
            pyautogui.hotkey("win", "d", _pause=False)
            return "Showing desktop"
        if act == "lock_screen" and self._is_windows:
            ctypes.windll.user32.LockWorkStation()
            return "Locked the screen"
        return f"Executed system action: {action}"

    def type_text(self, text: str) -> str:
        """Type dictated text into the currently focused application."""
        clean = text.strip()
        if not clean:
            return "Nothing to type"
        try:
            import pyperclip

            pyperclip.copy(clean)
            pyautogui.hotkey("ctrl", "v", _pause=False)
        except Exception as exc:
            logger.warning("Clipboard paste failed; falling back to direct typing: %s", exc)
            pyautogui.write(clean, interval=0.015)
        return f'Typed "{clean}"'

    # ------------------------------------------------------------------
    # Voice Command OS Actions
    # ------------------------------------------------------------------

    def open_chrome(self) -> str:
        """Launch Google Chrome if installed, otherwise open default browser."""
        candidates = [
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        for path in candidates:
            if path.is_file():
                subprocess.Popen([str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return "Opened Google Chrome"

        chrome_in_path = shutil.which("chrome") or shutil.which("google-chrome")
        if chrome_in_path:
            subprocess.Popen([chrome_in_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "Opened Google Chrome"

        if self._is_windows:
            subprocess.Popen(
                ["cmd", "/c", "start", "", "chrome"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return "Launched Chrome via Windows shell"

        return "Could not locate Google Chrome"

    def _win32_capture_screen(self, out_path: Path) -> bool:
        """Native Win32 BitBlt capture (with CAPTUREBLT) as a reliable Windows 11 fallback."""
        if not self._is_windows:
            return False
        from PIL import Image

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        left = user32.GetSystemMetrics(76)
        top = user32.GetSystemMetrics(77)
        width = user32.GetSystemMetrics(78) or user32.GetSystemMetrics(0)
        height = user32.GetSystemMetrics(79) or user32.GetSystemMetrics(1)
        if width <= 0 or height <= 0:
            return False

        hdc_screen = user32.GetDC(0)
        if not hdc_screen:
            return False
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        hbm = gdi32.CreateCompatibleBitmap(hdc_screen, width, height)
        if not hdc_mem or not hbm:
            if hbm:
                gdi32.DeleteObject(hbm)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)
            return False

        old = gdi32.SelectObject(hdc_mem, hbm)
        try:
            if not gdi32.BitBlt(hdc_mem, 0, 0, width, height, hdc_screen, left, top, 0x00CC0020 | 0x40000000):
                return False

            class _BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", ctypes.c_uint32),
                    ("biWidth", ctypes.c_int32),
                    ("biHeight", ctypes.c_int32),
                    ("biPlanes", ctypes.c_uint16),
                    ("biBitCount", ctypes.c_uint16),
                    ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32),
                    ("biXPelsPerMeter", ctypes.c_int32),
                    ("biYPelsPerMeter", ctypes.c_int32),
                    ("biClrUsed", ctypes.c_uint32),
                    ("biClrImportant", ctypes.c_uint32),
                ]

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = width
            bmi.biHeight = -height
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0

            buf = ctypes.create_string_buffer(width * height * 4)
            if not gdi32.GetDIBits(hdc_mem, hbm, 0, height, buf, ctypes.byref(bmi), 0):
                return False
            img = Image.frombuffer("RGB", (width, height), buf.raw, "raw", "BGRX", 0, 1)
            img.save(str(out_path), "PNG")
            return True
        except Exception as exc:
            logger.warning("Win32 screen capture failed: %s", exc)
            return False
        finally:
            gdi32.SelectObject(hdc_mem, old)
            gdi32.DeleteObject(hbm)
            gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)

    def take_screenshot(self) -> str:
        """Capture the full screen and save a timestamped PNG into Pictures/GestureVoice Screenshots."""
        self._screenshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self._screenshot_dir / f"GestureVoice_{stamp}.png"

        for grab_kwargs in ({"all_screens": True}, {}):
            try:
                img = ImageGrab.grab(**grab_kwargs)
                img.save(str(out_path))
                return f"Saved screenshot → {out_path.name}"
            except Exception:
                continue

        if self._win32_capture_screen(out_path):
            return f"Saved screenshot → {out_path.name}"

        try:
            from PySide6.QtGui import QGuiApplication

            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                pixmap = screen.grabWindow(0)
                if not pixmap.isNull() and pixmap.save(str(out_path), "PNG"):
                    return f"Saved screenshot → {out_path.name}"
        except Exception:
            pass
        return "Screenshot unavailable (desktop session inactive)"

    def play_music(self) -> str:
        """Open a music player (Spotify / Media Player) or trigger system Play/Pause media key."""
        self._music_triggered = True
        spotify_candidates = [
            Path(os.environ.get("APPDATA", "")) / "Spotify" / "Spotify.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps" / "Spotify.exe",
        ]
        for sp in spotify_candidates:
            if sp.is_file():
                subprocess.Popen([str(sp)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._tap_vk(_VK_MEDIA_PLAY_PAUSE)
                return "Opened Spotify & triggered playback"

        if self._is_windows:
            # Trigger media play/pause key and open Windows Media Player URI if idle
            self._tap_vk(_VK_MEDIA_PLAY_PAUSE)
            try:
                os.startfile("mswindowsmusic:")  # Windows Media Player / Groove URI
                return "Opened Windows Media Player & toggled playback"
            except OSError:
                return "Sent Media Play/Pause key"

        return "Triggered media playback"

    def stop_operation(self) -> str:
        """Stop active media playback if triggered and release any held mouse buttons."""
        self.release_all_mouse_buttons()
        if self._mouse_backend is None:
            try:
                pyautogui.mouseUp(_pause=False)
            except Exception:
                pass
        if self._music_triggered and self._is_windows:
            self._tap_vk(_VK_MEDIA_STOP)
            self._music_triggered = False
            return "Stopped media & active operations"
        return "Stopped current operation"

    def execute_voice_action(self, mapping_id: str, action_text: str, transcript: str) -> str:
        """Dispatch built-in and common custom voice commands."""
        if mapping_id == "v_open_chrome":
            return self.open_chrome()
        if mapping_id == "v_screenshot":
            return self.take_screenshot()
        if mapping_id == "v_play_music":
            return self.play_music()
        if mapping_id == "v_stop":
            return self.stop_operation()
        if mapping_id == "v_open_paint":
            return self.open_paint()

        # Smart handlers for custom user-added voice mappings
        combined = f"{transcript} {action_text}".lower()
        if "chrome" in combined:
            return self.open_chrome()
        if "screenshot" in combined or "capture" in combined:
            return self.take_screenshot()
        if "music" in combined or "spotify" in combined:
            return self.play_music()
        if "volume up" in combined:
            self._tap_vk(_VK_VOLUME_UP)
            return "Increased volume"
        if "volume down" in combined:
            self._tap_vk(_VK_VOLUME_DOWN)
            return "Decreased volume"
        if "mute" in combined:
            self._tap_vk(_VK_VOLUME_MUTE)
            return "Toggled system mute"
        if "paint" in combined and self._is_windows:
            return self.open_paint()
        if "notepad" in combined and self._is_windows:
            subprocess.Popen(["notepad.exe"])
            return "Opened Notepad"
        if "calculator" in combined and self._is_windows:
            subprocess.Popen(["calc.exe"])
            return "Opened Calculator"
        if "vs code" in combined or "visual studio code" in combined:
            code_bin = shutil.which("code")
            if code_bin:
                subprocess.Popen([code_bin])
                return "Opened Visual Studio Code"

        url_m = re.search(r"https?://\S+", action_text)
        if url_m:
            return self.open_url(url_m.group(0))

        opened = self.open_app(action_text, exact_only=True)
        if opened:
            return opened

        return f"No runnable OS action configured for: {action_text}"

    def _tap_vk(self, vk_code: int) -> None:
        if not self._is_windows:
            return
        ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk_code, 0, _KEYEVENTF_KEYUP, 0)
