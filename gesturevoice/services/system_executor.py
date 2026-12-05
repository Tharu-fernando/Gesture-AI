"""Real OS Automation Executor for GestureVoice (Windows-optimized with safe fallbacks)."""

from __future__ import annotations

import ctypes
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

import pyautogui
from PIL import ImageGrab

# Disable PyAutoGUI's default 100ms delay for responsive real-time hand cursor tracking
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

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
_MOUSEEVENTF_HWHEEL = 0x01000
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


class _CursorGlide:
    """Moves the real cursor toward the latest hand target at ~144 Hz.

    The camera only delivers ~30 hand positions per second; jumping straight to each one looks
    steppy on a 60-144 Hz display. This thread glides between targets with a ~18 ms time constant,
    and goes idle (leaving the physical mouse alone) once targets stop arriving.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._target: tuple[float, float] | None = None
        self._drag = False
        self._cur: tuple[float, float] | None = None
        self._last_update = 0.0
        self._last_px: tuple[int, int] | None = None
        self._screen = (1920, 1080)
        self._thread = threading.Thread(target=self._run, name="CursorGlide", daemon=True)
        self._thread.start()

    def set_screen(self, w: int, h: int) -> None:
        self._screen = (w, h)

    def set_target(self, x: int, y: int, drag: bool) -> None:
        with self._lock:
            self._target = (float(x), float(y))
            self._drag = drag
            self._last_update = time.perf_counter()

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
            w, h = self._screen
            _win32_mouse_flag(
                _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE,
                int(x * 65535 / max(1, w - 1)),
                int(y * 65535 / max(1, h - 1)),
            )
        else:
            ctypes.windll.user32.SetCursorPos(x, y)

    def _run(self) -> None:
        tau = 0.018
        last = time.perf_counter()
        while True:
            time.sleep(1.0 / 144.0)
            now = time.perf_counter()
            dt = now - last
            last = now
            with self._lock:
                if self._target is None or now - self._last_update > 0.25:
                    self._cur = None  # idle: hand control stopped, leave the mouse alone
                    self._last_px = None
                    continue
                if self._cur is None:
                    pt = _POINT()
                    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                    self._cur = (float(pt.x), float(pt.y))
                k = 1.0 - math.exp(-dt / tau)
                cx = self._cur[0] + (self._target[0] - self._cur[0]) * k
                cy = self._cur[1] + (self._target[1] - self._cur[1]) * k
                self._cur = (cx, cy)
                self._apply(int(round(cx)), int(round(cy)), self._drag)


class SystemExecutor:
    """Executes real mouse, scroll, screenshot, application, and media commands on the computer."""

    def __init__(self) -> None:
        self._is_windows = platform.system() == "Windows"
        self._screen_w, self._screen_h = pyautogui.size()
        self._screenshot_dir = Path.home() / "Pictures" / "GestureVoice Screenshots"
        self._music_triggered = False
        self._pen_down = False
        self._glide = _CursorGlide() if self._is_windows else None
        if self._glide is not None:
            self._glide.set_screen(self._screen_w, self._screen_h)

    @property
    def pen_down(self) -> bool:
        return self._pen_down

    def refresh_screen_size(self) -> tuple[int, int]:
        self._screen_w, self._screen_h = pyautogui.size()
        if self._glide is not None:
            self._glide.set_screen(self._screen_w, self._screen_h)
        return self._screen_w, self._screen_h

    # ------------------------------------------------------------------
    # Hand Gesture OS Actions
    # ------------------------------------------------------------------

    def move_cursor_normalized(self, nx: float, ny: float) -> tuple[int, int]:
        """Move the OS mouse cursor to normalized screen coordinates (0..1, 0..1)."""
        x = max(1, min(self._screen_w - 2, int(nx * self._screen_w)))
        y = max(1, min(self._screen_h - 2, int(ny * self._screen_h)))
        if self._glide is not None:
            self._glide.set_target(x, y, drag=False)
        else:
            pyautogui.moveTo(x, y, _pause=False)
        return x, y

    def click_mouse(self) -> str:
        """Perform a crisp native left click (works reliably on Desktop & File Explorer)."""
        if self._glide is not None:
            self._glide.snap()
        if self._is_windows:
            _win32_mouse_flag(_MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.035)
            _win32_mouse_flag(_MOUSEEVENTF_LEFTUP)
        else:
            pyautogui.click(_pause=False)
        return "Left mouse click executed"

    def double_click_mouse(self) -> str:
        """Perform a clean native double-click to open Desktop icons & File Explorer folders."""
        if self._glide is not None:
            self._glide.snap()
        if self._is_windows:
            for idx in range(2):
                _win32_mouse_flag(_MOUSEEVENTF_LEFTDOWN)
                time.sleep(0.03)
                _win32_mouse_flag(_MOUSEEVENTF_LEFTUP)
                if idx == 0:
                    time.sleep(0.075)
        else:
            pyautogui.doubleClick(_pause=False)
        return "Double-click executed (open folder / item)"

    def scroll(self, ticks: int) -> str:
        """Scroll vertically. Positive ticks = scroll up, negative = scroll down."""
        if ticks == 0:
            return ""
        # Windows scroll wheel unit is 120 per notch
        pyautogui.scroll(int(ticks * 90), _pause=False)
        return "Scrolled up" if ticks > 0 else "Scrolled down"

    def hscroll(self, ticks: int) -> str:
        """Scroll horizontally. Positive ticks = scroll right, negative = scroll left."""
        if ticks == 0:
            return ""
        if self._is_windows:
            # pyautogui.hscroll falls back to vertical scrolling on Windows, so use native HWHEEL
            _win32_mouse_flag(_MOUSEEVENTF_HWHEEL, data=int(ticks * 90))
        else:
            pyautogui.hscroll(int(ticks * 90), _pause=False)
        return "Scrolled right" if ticks > 0 else "Scrolled left"

    # ------------------------------------------------------------------
    # Draw Mode (MS Paint): pen down / drag / pen up
    # ------------------------------------------------------------------

    def drag_cursor_normalized(self, nx: float, ny: float) -> tuple[int, int]:
        """Move the cursor with a real mouse-move input event so held-button drags paint strokes."""
        x = max(1, min(self._screen_w - 2, int(nx * self._screen_w)))
        y = max(1, min(self._screen_h - 2, int(ny * self._screen_h)))
        if self._glide is not None:
            self._glide.set_target(x, y, drag=True)
        else:
            pyautogui.moveTo(x, y, _pause=False)
        return x, y

    def pen_press(self) -> str:
        if self._pen_down:
            return ""
        self._pen_down = True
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
        except Exception:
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
            threading.Thread(
                target=self._submit_when_ready, args=(submit_when_title.lower(),), daemon=True
            ).start()
        return f"Opened {where}"

    def _submit_when_ready(self, title_part: str, timeout: float = 15.0) -> None:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            time.sleep(0.5)
            try:
                title, _ = _foreground_window_info()
            except Exception:
                return
            if title_part in title.lower():
                time.sleep(2.5)  # let the chat composer finish loading and pre-fill the question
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
        except Exception:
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

    def take_screenshot(self) -> str:
        """Capture the full screen and save a timestamped PNG into Pictures/GestureVoice Screenshots."""
        self._screenshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self._screenshot_dir / f"GestureVoice_{stamp}.png"
        try:
            img = ImageGrab.grab(all_screens=True)
            img.save(str(out_path))
            return f"Saved screenshot → {out_path.name}"
        except OSError:
            # Fallback to Qt screen grab if Win32 BitBlt is unavailable (e.g. UAC / locked desktop)
            from PySide6.QtGui import QGuiApplication

            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                pixmap = screen.grabWindow(0)
                if not pixmap.isNull() and pixmap.save(str(out_path), "PNG"):
                    return f"Saved screenshot → {out_path.name}"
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
        self.pen_release()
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

        return f"Executed: {action_text}"

    def _tap_vk(self, vk_code: int) -> None:
        if not self._is_windows:
            return
        ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk_code, 0, _KEYEVENTF_KEYUP, 0)
