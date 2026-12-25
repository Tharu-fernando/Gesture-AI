"""Text-to-speech using the voice built into Windows (System.Speech), no extra downloads.

A single PowerShell process stays open and speaks asynchronously, so a new answer or a
"stop" command interrupts the current one immediately.
"""

from __future__ import annotations

import base64
import logging
import platform
import subprocess
import threading
import time

logger = logging.getLogger(__name__)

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
    """Speaks text aloud through the default speakers (Windows only; silently no-op elsewhere).

    Every wait on the PowerShell TTS helper has a strict time limit; hung processes are killed,
    pipes are always closed cleanly, and the helper restarts safely on the next speak() call.
    """

    def __init__(self, rate: int = 0, startup_timeout_s: float = 4.0) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._rate = max(-10, min(10, rate))
        self._startup_timeout_s = max(0.1, float(startup_timeout_s))
        self._speaking_until = 0.0
        self._started = False
        self._last_error: str = ""

    @property
    def available(self) -> bool:
        return platform.system() == "Windows"

    @property
    def last_error(self) -> str:
        return self._last_error

    def is_speaking(self) -> bool:
        return time.perf_counter() < self._speaking_until

    @staticmethod
    def _close_pipes(proc: subprocess.Popen) -> None:
        for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
            if stream is not None:
                try:
                    stream.close()
                except Exception as exc:
                    logger.debug("TTS pipe close ignored: %s", exc)

    def _terminate_proc(self, proc: subprocess.Popen, graceful: bool = True) -> None:
        """Stop a TTS helper within a strict <= 1.0s limit and always close its pipes."""
        try:
            if graceful and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("__EXIT__\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=0.6)
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception as exc:
                    logger.warning("Failed to kill stalled TTS helper: %s", exc)
                try:
                    proc.wait(timeout=0.4)
                except Exception as exc:
                    logger.debug("TTS helper post-kill wait timed out: %s", exc)
        finally:
            self._close_pipes(proc)

    def _read_ready_with_timeout(self, proc: subprocess.Popen, timeout_s: float) -> str:
        """Read the helper's READY handshake with a strict timeout so startup can NEVER hang."""
        out: list[str] = []
        done = threading.Event()

        def _reader() -> None:
            try:
                if proc.stdout is not None:
                    out.append(proc.stdout.readline().strip())
            except Exception:
                pass
            finally:
                done.set()

        t = threading.Thread(target=_reader, name="WindowsTTS-Handshake", daemon=True)
        t.start()
        if not done.wait(timeout=timeout_s):
            return ""
        return out[0] if out else ""

    def _ensure_started(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        if self._proc is not None:
            self._terminate_proc(self._proc, graceful=False)
            self._proc = None
        if not self.available:
            return False
        proc: subprocess.Popen | None = None
        try:
            import os

            env = os.environ.copy()
            env["GV_TTS_RATE"] = str(self._rate)
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", _TTS_WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            ready = self._read_ready_with_timeout(proc, self._startup_timeout_s)
            if ready != "READY":
                self._last_error = "Windows speech helper timed out or failed to initialize; restarted safely."
                logger.warning("SpeechOutput helper did not report READY within %.2fs; terminating.", self._startup_timeout_s)
                self._terminate_proc(proc, graceful=False)
                self._proc = None
                return False
            self._proc = proc
            self._last_error = ""
            return True
        except Exception as exc:
            self._last_error = f"Speech helper unavailable: {exc}"
            logger.warning("SpeechOutput failed to start: %s", exc)
            if proc is not None:
                self._terminate_proc(proc, graceful=False)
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
            except OSError as exc:
                logger.warning("SpeechOutput helper pipe broken (%s); terminating for safe restart.", exc)
                self._terminate_proc(self._proc, graceful=False)
                self._proc = None
                return False

    def speak(self, text: str) -> bool:
        """Speak text without blocking the Qt GUI thread while PowerShell TTS initializes."""
        text = text.strip()
        if not text or not self.available:
            return False
        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        # ~2.6 words/second at rate 0; used to ignore the assistant's own voice on the microphone
        words = max(1, len(text.split()))
        speed = 2.6 * (1.0 + self._rate * 0.08)
        self._speaking_until = time.perf_counter() + words / max(1.0, speed) + 1.0
        if self._proc is not None and self._proc.poll() is None:
            return self._send(payload)
        threading.Thread(target=self._send, args=(payload,), name="WindowsTTS", daemon=True).start()
        return True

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
            proc = self._proc
            self._proc = None
        if proc is not None:
            self._terminate_proc(proc, graceful=True)
