"""Real OS Automation Executor for GestureVoice (Windows-optimized with safe fallbacks)."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import time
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
_VK_MEDIA_STOP = 0xB2
_VK_MEDIA_PLAY_PAUSE = 0xB3
_KEYEVENTF_KEYUP = 0x0002

# Native Win32 SendInput mouse constants (reliable on Windows Desktop & File Explorer)
_INPUT_MOUSE = 0
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004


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


def _win32_mouse_flag(flags: int) -> None:
    inp = _INPUT(type=_INPUT_MOUSE, union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, flags, 0, 0)))
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


class SystemExecutor:
    """Executes real mouse, scroll, screenshot, application, and media commands on the computer."""

    def __init__(self) -> None:
        self._is_windows = platform.system() == "Windows"
        self._screen_w, self._screen_h = pyautogui.size()
        self._screenshot_dir = Path.home() / "Pictures" / "GestureVoice Screenshots"
        self._music_triggered = False

    def refresh_screen_size(self) -> tuple[int, int]:
        self._screen_w, self._screen_h = pyautogui.size()
        return self._screen_w, self._screen_h

    # ------------------------------------------------------------------
    # Hand Gesture OS Actions
    # ------------------------------------------------------------------

    def move_cursor_normalized(self, nx: float, ny: float) -> tuple[int, int]:
        """Move the OS mouse cursor to normalized screen coordinates (0..1, 0..1)."""
        x = max(1, min(self._screen_w - 2, int(nx * self._screen_w)))
        y = max(1, min(self._screen_h - 2, int(ny * self._screen_h)))
        if self._is_windows:
            ctypes.windll.user32.SetCursorPos(x, y)
        else:
            pyautogui.moveTo(x, y, _pause=False)
        return x, y

    def click_mouse(self) -> str:
        """Perform a crisp native left click (works reliably on Desktop & File Explorer)."""
        if self._is_windows:
            _win32_mouse_flag(_MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.035)
            _win32_mouse_flag(_MOUSEEVENTF_LEFTUP)
        else:
            pyautogui.click(_pause=False)
        return "Left mouse click executed"

    def double_click_mouse(self) -> str:
        """Perform a clean native double-click to open Desktop icons & File Explorer folders."""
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
