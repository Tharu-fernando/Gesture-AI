"""Text-to-speech using the voice built into Windows (System.Speech), no extra downloads.

A single PowerShell process stays open and speaks asynchronously, so a new answer or a
"stop" command interrupts the current one immediately.
"""

from __future__ import annotations

import base64
import platform
import subprocess
import threading
import time

_TTS_WORKER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToDefaultAudioDevice()
$s.Rate = [int]$env:GV_TTS_RATE
[Console]::Out.WriteLine('READY')
[Console]::Out.Flush()
while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line -or $line -eq '__EXIT__') { break }
    if ($line -eq '__STOP__') { $s.SpeakAsyncCancelAll(); continue }
    if ($line.StartsWith('RATE ')) { $s.Rate = [int]$line.Substring(5); continue }
    try {
        $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($line))
        $s.SpeakAsyncCancelAll()
        [void]$s.SpeakAsync($text)
    } catch { }
}
$s.SpeakAsyncCancelAll()
$s.Dispose()
"""


class SpeechOutput:
    """Speaks text aloud through the default speakers (Windows only; silently no-op elsewhere)."""

    def __init__(self, rate: int = 0) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._rate = max(-10, min(10, rate))
        self._speaking_until = 0.0
        self._started = False

    @property
    def available(self) -> bool:
        return platform.system() == "Windows"

    def is_speaking(self) -> bool:
        return time.perf_counter() < self._speaking_until

    def _ensure_started(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        if not self.available:
            return False
        try:
            import os

            env = os.environ.copy()
            env["GV_TTS_RATE"] = str(self._rate)
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", _TTS_WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            ready = self._proc.stdout.readline().strip() if self._proc.stdout else ""
            if ready != "READY":
                self.close()
                return False
            return True
        except OSError:
            self._proc = None
            return False

    def _send(self, line: str) -> bool:
        with self._lock:
            if not self._ensure_started() or self._proc is None or self._proc.stdin is None:
                return False
            try:
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
                return True
            except OSError:
                self._proc = None
                return False

    def speak(self, text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        ok = self._send(payload)
        if ok:
            # ~2.6 words/second at rate 0; used to ignore the assistant's own voice on the microphone
            words = max(1, len(text.split()))
            speed = 2.6 * (1.0 + self._rate * 0.08)
            self._speaking_until = time.perf_counter() + words / max(1.0, speed) + 0.8
        return ok

    def stop(self) -> None:
        self._speaking_until = 0.0
        if self._proc is not None and self._proc.poll() is None:
            self._send("__STOP__")

    def set_rate(self, rate: int) -> None:
        self._rate = max(-10, min(10, int(rate)))
        if self._proc is not None and self._proc.poll() is None:
            self._send(f"RATE {self._rate}")

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write("__EXIT__\n")
                        self._proc.stdin.flush()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
