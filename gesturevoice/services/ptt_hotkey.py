"""Privacy-safe Windows global Push-to-Talk hotkey manager (zero keylogging, zero extra deps).

Uses Windows' official `RegisterHotKey` API (`user32.dll`) on a dedicated message-only
thread. Windows only notifies this thread when the EXACT registered hotkey chord is
pressed — no keyboard hook is installed and no other keys are ever inspected or logged.

While the registered hotkey is held, only the hotkey's own virtual-key code is polled
via `GetAsyncKeyState` to detect key release (with a hard maximum-hold safety timeout
to recover from missed key releases such as UAC prompts or Lock Screen).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import platform
import threading
import time

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)

# Win32 constants
_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_SHIFT = 0x0004
_MOD_WIN = 0x0008
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_PM_REMOVE = 0x0001

_HOTKEY_ID = 0x4756       # "GV" (Push-to-Talk)
_STOP_HOTKEY_ID = 0x4757  # "GW" (Global Emergency Stop)

# Preset choices for global Emergency Stop (avoiding Esc which cancels slideshows/modals in other apps)
STOP_HOTKEY_PRESETS: list[str] = [
    "Ctrl+Alt+X",
    "Ctrl+Alt+S",
    "Ctrl+Alt+Pause",
    "Alt+Shift+X",
    "F12",
]

# Preset choices that avoid common Windows, PowerPoint, Zoom, and Teams shortcuts
PTT_HOTKEY_PRESETS: list[str] = [
    "Ctrl+Alt+Space",
    "Ctrl+Alt+V",
    "Ctrl+Alt+T",
    "Alt+Shift+Space",
    "Ctrl+Shift+Space",
    "F9",
    "F10",
    "Pause",
]

_KEY_VK_MAP: dict[str, int] = {
    "space": 0x20,
    "tab": 0x09,
    "pause": 0x13,
    "capslock": 0x14,
    "insert": 0x2D,
    "delete": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "backtick": 0xC0,
    "`": 0xC0,
    "~": 0xC0,
    **{f"f{n}": 0x6F + n for n in range(1, 25)},
    **{chr(c): c for c in range(ord("a"), ord("z") + 1)},
    **{chr(c): c for c in range(ord("0"), ord("9") + 1)},
}
# Lowercase ASCII letters map to uppercase Win32 VK codes (0x41..0x5A)
for _ch in range(ord("a"), ord("z") + 1):
    _KEY_VK_MAP[chr(_ch)] = _ch - 32


def parse_hotkey(spec: str) -> tuple[int, int, str]:
    """Parse a hotkey spec like 'Ctrl+Alt+Space' into `(win32_modifiers, vk_code, canonical_label)`.

    Raises `ValueError` if invalid or unsafe (e.g. a bare letter/digit with no modifier).
    """
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("Hotkey cannot be empty.")

    tokens = [t.strip() for t in raw.split("+") if t.strip()]
    if not tokens:
        raise ValueError("Hotkey cannot be empty.")

    mods = 0
    mod_names: list[str] = []
    key_token = ""

    for tok in tokens:
        low = tok.lower()
        if low in ("ctrl", "control"):
            if not (mods & _MOD_CONTROL):
                mods |= _MOD_CONTROL
                mod_names.append("Ctrl")
        elif low == "alt":
            if not (mods & _MOD_ALT):
                mods |= _MOD_ALT
                mod_names.append("Alt")
        elif low == "shift":
            if not (mods & _MOD_SHIFT):
                mods |= _MOD_SHIFT
                mod_names.append("Shift")
        elif low in ("win", "meta", "super"):
            if not (mods & _MOD_WIN):
                mods |= _MOD_WIN
                mod_names.append("Win")
        else:
            if key_token:
                raise ValueError(f"Hotkey '{spec}' contains multiple trigger keys.")
            key_token = low

    if not key_token or key_token not in _KEY_VK_MAP:
        raise ValueError(f"Unsupported hotkey key in '{spec}'.")

    vk = _KEY_VK_MAP[key_token]
    # Disallow unmodified typing keys (letters, digits, Space) so normal typing is never hijacked
    is_function_or_special = key_token.startswith("f") or key_token in ("pause", "insert", "scrolllock")
    if mods == 0 and not is_function_or_special:
        raise ValueError(f"Hotkey '{spec}' must include a modifier (e.g. Ctrl+Alt+Space) or use a function key (F9/F10).")

    pretty_key = key_token.upper() if len(key_token) <= 3 else key_token.capitalize()
    if key_token == "space":
        pretty_key = "Space"
    canonical = "+".join(mod_names + [pretty_key])
    return mods, vk, canonical


def _is_vk_down(vk: int) -> bool:
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    except Exception:
        return False


def _is_chord_still_held(mods: int, vk: int) -> bool:
    """Check strictly the registered hotkey's own VK + modifiers (never inspects any other keys)."""
    if not _is_vk_down(vk):
        return False
    if (mods & _MOD_CONTROL) and not _is_vk_down(0x11):  # VK_CONTROL
        return False
    if (mods & _MOD_ALT) and not _is_vk_down(0x12):      # VK_MENU
        return False
    if (mods & _MOD_SHIFT) and not _is_vk_down(0x10):    # VK_SHIFT
        return False
    return True


class GlobalPTTHotkeyManager(QObject):
    """Registers a single global Push-to-Talk hotkey and emits press/release signals safely."""

    ptt_pressed = Signal()
    ptt_released = Signal()
    registration_changed = Signal(bool, str)  # (ok, status_or_error_message)

    def __init__(self, max_hold_s: float = 15.0, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._max_hold_s = max(2.0, float(max_hold_s))
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_spec: str = ""
        self._registered: bool = False
        self._last_error: str = ""

    @property
    def registered(self) -> bool:
        return self._registered

    @property
    def active_hotkey(self) -> str:
        return self._active_spec

    @property
    def last_error(self) -> str:
        return self._last_error

    def register(self, hotkey_spec: str) -> tuple[bool, str]:
        """Register (or replace) the global Push-to-Talk hotkey. Always unregisters any prior hotkey first."""
        self.unregister()

        try:
            mods, vk, canonical = parse_hotkey(hotkey_spec)
        except ValueError as exc:
            self._registered = False
            self._last_error = str(exc)
            self.registration_changed.emit(False, self._last_error)
            return False, self._last_error

        if platform.system() != "Windows":
            self._registered = False
            self._last_error = "Global Push-to-Talk hotkey requires Windows; use the on-screen Hold to Speak button."
            self.registration_changed.emit(False, self._last_error)
            return False, self._last_error

        ready = threading.Event()
        result: list[tuple[bool, str]] = []
        self._stop_event.clear()

        def _worker() -> None:
            user32 = ctypes.windll.user32
            reg_ok = bool(user32.RegisterHotKey(None, _HOTKEY_ID, mods | _MOD_NOREPEAT, vk))
            if not reg_ok:
                err_code = ctypes.get_last_error() or ctypes.windll.kernel32.GetLastError()
                msg = (
                    f"Could not register global hotkey '{canonical}' (error {err_code} — "
                    "it may be used by another app). Pick another hotkey in Settings or use 'Hold to Speak'."
                )
                result.append((False, msg))
                ready.set()
                return

            result.append((True, f"Global Push-to-Talk hotkey active: {canonical}"))
            ready.set()

            msg_struct = wintypes.MSG()
            held = False
            hold_started = 0.0

            try:
                while not self._stop_event.is_set():
                    while user32.PeekMessageW(ctypes.byref(msg_struct), None, 0, 0, _PM_REMOVE):
                        if msg_struct.message == _WM_QUIT:
                            return
                        if msg_struct.message == _WM_HOTKEY and msg_struct.wParam == _HOTKEY_ID:
                            if not held:
                                held = True
                                hold_started = time.perf_counter()
                                self.ptt_pressed.emit()

                    if held:
                        now = time.perf_counter()
                        if (not _is_chord_still_held(mods, vk)) or ((now - hold_started) >= self._max_hold_s):
                            held = False
                            self.ptt_released.emit()

                    time.sleep(0.025)
            finally:
                if held:
                    held = False
                    self.ptt_released.emit()
                try:
                    user32.UnregisterHotKey(None, _HOTKEY_ID)
                except Exception as exc:
                    logger.warning("UnregisterHotKey failed cleanly: %s", exc)

        t = threading.Thread(target=_worker, name="GestureVoice-PTTHotkey", daemon=True)
        with self._lock:
            self._thread = t
        t.start()
        ready.wait(timeout=2.0)

        ok, status_msg = result[0] if result else (False, f"Timed out registering hotkey '{canonical}'.")
        self._registered = ok
        self._active_spec = canonical if ok else ""
        self._last_error = "" if ok else status_msg
        if not ok:
            self.unregister()
        self.registration_changed.emit(ok, status_msg)
        return ok, status_msg

    def unregister(self) -> None:
        """Stop the hotkey thread cleanly and release the OS hotkey registration."""
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._registered = False
        self._active_spec = ""


class GlobalEmergencyStopHotkey(QObject):
    """Registers a global Windows Emergency Stop hotkey (works while ANY app is focused).

    Uses Win32 RegisterHotKey (zero keylogging) and fires `stop_triggered` immediately
    so mouse buttons are released and hand control pauses until explicitly resumed.
    """

    stop_triggered = Signal()
    registration_changed = Signal(bool, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_spec: str = ""
        self._registered: bool = False
        self._last_error: str = ""

    @property
    def registered(self) -> bool:
        return self._registered

    @property
    def active_hotkey(self) -> str:
        return self._active_spec

    @property
    def last_error(self) -> str:
        return self._last_error

    def register(self, hotkey_spec: str) -> tuple[bool, str]:
        self.unregister()
        try:
            mods, vk, canonical = parse_hotkey(hotkey_spec)
        except ValueError as exc:
            self._registered = False
            self._last_error = str(exc)
            self.registration_changed.emit(False, self._last_error)
            return False, self._last_error

        if platform.system() != "Windows":
            self._registered = False
            self._last_error = "Global emergency stop hotkey requires Windows."
            self.registration_changed.emit(False, self._last_error)
            return False, self._last_error

        ready = threading.Event()
        result: list[tuple[bool, str]] = []
        self._stop_event.clear()

        def _worker() -> None:
            user32 = ctypes.windll.user32
            reg_ok = bool(user32.RegisterHotKey(None, _STOP_HOTKEY_ID, mods | _MOD_NOREPEAT, vk))
            if not reg_ok:
                err_code = ctypes.get_last_error() or ctypes.windll.kernel32.GetLastError()
                msg = (
                    f"Could not register global stop hotkey '{canonical}' (error {err_code}). "
                    "Choose another hotkey in Settings."
                )
                result.append((False, msg))
                ready.set()
                return

            result.append((True, f"Global Stop hotkey active: {canonical}"))
            ready.set()
            msg_struct = wintypes.MSG()
            try:
                while not self._stop_event.is_set():
                    while user32.PeekMessageW(ctypes.byref(msg_struct), None, 0, 0, _PM_REMOVE):
                        if msg_struct.message == _WM_QUIT:
                            return
                        if msg_struct.message == _WM_HOTKEY and msg_struct.wParam == _STOP_HOTKEY_ID:
                            self.stop_triggered.emit()
                    time.sleep(0.025)
            finally:
                try:
                    user32.UnregisterHotKey(None, _STOP_HOTKEY_ID)
                except Exception as exc:
                    logger.warning("Stop UnregisterHotKey failed cleanly: %s", exc)

        t = threading.Thread(target=_worker, name="GestureVoice-StopHotkey", daemon=True)
        with self._lock:
            self._thread = t
        t.start()
        ready.wait(timeout=2.0)

        ok, status_msg = result[0] if result else (False, f"Timed out registering stop hotkey '{canonical}'.")
        self._registered = ok
        self._active_spec = canonical if ok else ""
        self._last_error = "" if ok else status_msg
        if not ok:
            self.unregister()
        self.registration_changed.emit(ok, status_msg)
        return ok, status_msg

    def unregister(self) -> None:
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._registered = False
        self._active_spec = ""
