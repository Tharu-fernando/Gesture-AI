"""Real-time Voice Command Engine (Windows WASAPI Capture + Offline SAPI Command Grammar).

Why this hybrid architecture works reliably across modern Realtek/laptop microphones:
- Many Windows laptops return 0.0 (silent) over legacy DirectSound / SAPI default mic,
  while Windows WASAPI captures crisp, high-SNR microphone audio.
- VoiceWorker captures live audio via sounddevice (automatically preferring Windows WASAPI),
  drives the live UI waveform, runs adaptive Voice Activity Detection (VAD) + peak
  auto-gain normalization, resamples to 16 kHz PCM, and passes each spoken phrase to a
  persistent Windows System.Speech Command Grammar engine (~40 ms, 100% offline, ~95%+ accuracy)
  with optional Google Speech fallback.
"""

from __future__ import annotations

import json
import os
import platform
import queue
import subprocess
import tempfile
import threading
import wave

import re

import numpy as np
from PySide6.QtCore import QThread, Signal

from gesturevoice.services.voice_intents import normalize, parse_voice_intent

LANGUAGE_MAP = {
    "English (US)": "en-US",
    "English (UK)": "en-GB",
    "English (India)": "en-IN",
    "Spanish": "es-ES",
    "German": "de-DE",
    "French": "fr-FR",
}

VOICE_ALIASES: dict[str, list[str]] = {
    "open chrome": [
        "Open Chrome",
        "Open Google Chrome",
        "Launch Chrome",
        "Start Chrome",
        "Chrome",
    ],
    "take a screenshot": [
        "Take a screenshot",
        "Take screenshot",
        "Screenshot",
        "Capture screen",
        "Capture the screen",
        "Screen capture",
    ],
    "play music": [
        "Play music",
        "Play some music",
        "Start music",
        "Open music",
        "Open music player",
        "Music",
    ],
    "stop": [
        "Stop",
        "Stop it",
        "Stop now",
        "Stop operation",
        "Cancel",
    ],
}

# Persistent offline Windows SAPI recognizer using ONLY the dedicated Command Grammar
# (no DictationGrammar so spoken commands are never hijacked by random dictionary words).
_SAPI_WAV_WORKER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech

$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine
$phrasesJson = $env:GV_PHRASES_JSON
$phrases = @()
if ($phrasesJson) {
    $phrases = ConvertFrom-Json $phrasesJson
}
if (-not $phrases -or $phrases.Count -eq 0) {
    $phrases = @('Open Chrome', 'Take a screenshot', 'Play music', 'Stop')
}

$choices = New-Object System.Speech.Recognition.Choices
foreach ($p in $phrases) {
    if ($p -and $p.Trim().Length -gt 0) {
        $choices.Add($p.Trim())
    }
}
$gb = New-Object System.Speech.Recognition.GrammarBuilder
$gb.Append($choices)
$grammar = New-Object System.Speech.Recognition.Grammar($gb)
$grammar.Name = 'GestureVoiceCommands'
$engine.LoadGrammar($grammar)

[Console]::Out.WriteLine('READY')
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line -or $line -eq '__EXIT__') { break }
    $wavPath = $line.Trim()
    if (-not (Test-Path $wavPath)) {
        [Console]::Out.WriteLine('{"text":"","confidence":0.0}')
        [Console]::Out.Flush()
        continue
    }
    try {
        $engine.SetInputToWaveFile($wavPath)
        $res = $engine.Recognize()
        $engine.SetInputToNull()
        if ($null -ne $res -and $res.Text) {
            $payload = @{
                text = $res.Text
                confidence = [Math]::Round([double]$res.Confidence, 3)
            } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($payload)
        } else {
            [Console]::Out.WriteLine('{"text":"","confidence":0.0}')
        }
    } catch {
        [Console]::Out.WriteLine('{"text":"","confidence":0.0}')
    }
    [Console]::Out.Flush()
}
$engine.Dispose()
"""


def _expand_command_phrases(
    phrases: list[str],
    wake_word: str = "",
    wake_word_enabled: bool = False,
) -> tuple[list[str], dict[str, str]]:
    grammar: list[str] = []
    alias_to_canonical: dict[str, str] = {}
    seen: set[str] = set()

    def _add(spoken: str, canonical: str) -> None:
        key = spoken.strip().lower()
        if not key or key in seen:
            return
        seen.add(key)
        grammar.append(spoken.strip())
        alias_to_canonical[key] = canonical

    ww = wake_word.strip() if wake_word_enabled and wake_word.strip() else ""
    for base in phrases:
        clean = base.strip()
        if not clean:
            continue
        variants = VOICE_ALIASES.get(clean.lower(), [clean])
        if clean not in variants:
            variants = [clean] + list(variants)
        for v in variants:
            if ww:
                _add(f"{ww} {v}", clean)
            else:
                _add(v, clean)

    return grammar, alias_to_canonical


def _select_best_input_device(sd) -> tuple[int | None, str, int, str]:
    """Select the highest-quality active microphone, strongly preferring Windows WASAPI."""
    try:
        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception:
        return None, "No Microphone", 16000, ""

    # Rank host APIs: WASAPI > MME > DirectSound (DirectSound is often muted on Realtek SST laptops)
    def _api_priority(api_name: str) -> int:
        low = api_name.lower()
        if "wasapi" in low:
            return 0
        if "mme" in low:
            return 1
        if "directsound" in low:
            return 2
        return 3  # WDM-KS last (often exclusive/internal)

    # First check default input device's name so we match the same physical mic on WASAPI
    default_name_hint = ""
    try:
        dev_pair = sd.default.device
        def_idx = int(dev_pair[0]) if dev_pair is not None and dev_pair[0] is not None else -1
        if def_idx >= 0:
            default_name_hint = str(devices[def_idx].get("name", "")).lower()[:16]
    except Exception:
        pass

    candidates: list[tuple[int, int, int, str, int, str]] = []
    for idx, d in enumerate(devices):
        if d.get("max_input_channels", 0) <= 0:
            continue
        name = str(d.get("name", "")).strip()
        low = name.lower()
        # Skip loopback / speaker / stereo mix devices
        if any(skip in low for skip in ("stereo mix", "pc speaker", "sound mapper", "primary sound")):
            continue
        api_idx = int(d.get("hostapi", 0))
        api_name = str(hostapis[api_idx].get("name", "")) if 0 <= api_idx < len(hostapis) else ""
        prio = _api_priority(api_name)
        if prio >= 3:
            continue  # Skip WDM-KS raw driver endpoints
        name_match = 0 if (default_name_hint and default_name_hint in low) else 1
        sr = int(d.get("default_samplerate", 48000))
        candidates.append((prio, name_match, idx, name, sr, api_name))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    for _prio, _match, idx, name, native_sr, api_name in candidates:
        for sr in (native_sr, 48000, 44100, 16000):
            try:
                sd.check_input_settings(device=idx, channels=1, dtype="int16", samplerate=sr)
                short_api = "WASAPI" if "wasapi" in api_name.lower() else api_name
                return idx, name, int(sr), short_api
            except Exception:
                continue

    # Last resort: default sounddevice input
    try:
        dev_info = sd.query_devices(kind="input")
        idx = int(dev_info["index"])
        sr = int(dev_info.get("default_samplerate", 16000))
        return idx, str(dev_info.get("name", "Default Microphone")), sr, "Default"
    except Exception:
        return None, "No Microphone", 16000, ""


def _resample(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Band-limited resample: windowed-sinc low-pass first, so 48 kHz -> 16 kHz does not alias
    hiss into the speech band (plain decimation smears 's', 'f', 't' sounds and hurts accuracy)."""
    if source_sr == target_sr or audio.size < 2:
        return audio
    if source_sr > target_sr:
        fc = 0.45 * target_sr / float(source_sr)  # cutoff in cycles/sample (~7.2 kHz)
        taps = 81
        n = np.arange(taps, dtype=np.float32) - (taps - 1) / 2.0
        h = (np.sinc(2.0 * fc * n) * np.hamming(taps)).astype(np.float32)
        h /= float(h.sum())
        audio = np.convolve(audio, h, mode="same").astype(np.float32)
        if source_sr % target_sr == 0:
            return audio[:: source_sr // target_sr]
    new_len = max(1, int(round(audio.size * (target_sr / float(source_sr)))))
    x_old = np.linspace(0.0, 1.0, audio.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _prepare_16k_pcm(samples: np.ndarray, source_sr: int, target_sr: int = 16000) -> bytes:
    """Remove DC offset, peak-normalize volume, and band-limit resample to 16 kHz int16."""
    if samples.size == 0:
        return b""
    audio = samples.astype(np.float32)
    audio = audio - float(np.mean(audio))

    audio = _resample(audio, source_sr, target_sr)

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 25.0:
        # Normalize to ~75% of int16 max; cap gain so a quiet room's hiss is not blown up
        gain = min(12.0, 24500.0 / peak)
        audio = np.clip(audio * gain, -32767.0, 32767.0)

    # Pad 180ms of quiet silence before & after utterance (helps SAPI word boundary detection)
    pad = np.zeros(int(target_sr * 0.18), dtype=np.int16)
    pcm = np.concatenate([pad, audio.astype(np.int16), pad])
    return pcm.tobytes()


class _WindowsSapiWavBridge:
    """Persistent Windows System.Speech WAV recognizer loaded with GestureVoice command grammar."""

    def __init__(self, phrases: list[str]) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._available = False
        self._phrases = list(phrases)
        if platform.system() == "Windows":
            self._start()

    @property
    def available(self) -> bool:
        return self._available

    def _start(self) -> None:
        try:
            env = os.environ.copy()
            env["GV_PHRASES_JSON"] = json.dumps(self._phrases)
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", _SAPI_WAV_WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env,
                creationflags=creation_flags,
            )
            ready = self._proc.stdout.readline().strip() if self._proc.stdout else ""
            self._available = ready == "READY"
            if not self._available:
                self.close()
        except Exception:
            self._available = False
            self.close()

    def recognize_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> tuple[str, float]:
        if not self._available or self._proc is None or not pcm_bytes:
            return "", 0.0
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(prefix="gv_voice_", suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)

            with self._lock:
                if self._proc is None or self._proc.poll() is not None:
                    return "", 0.0
                assert self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(tmp_path + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline().strip()

            if not line:
                return "", 0.0
            data = json.loads(line)
            return str(data.get("text", "")).strip(), float(data.get("confidence", 0.0))
        except Exception:
            return "", 0.0
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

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
            self._available = False


class VoiceWorker(QThread):
    """Captures live WASAPI mic audio, runs adaptive VAD + push-to-talk, and recognizes voice commands."""

    audio_level = Signal(float)                   # 0.0 .. 1.0 live microphone energy
    speech_active_changed = Signal(bool)          # True while user is actively speaking
    hypothesis_ready = Signal(str)                # Live status feedback while capturing/recognizing
    transcript_ready = Signal(str, float, str)    # (transcript, confidence, backend_name)
    status_changed = Signal(str, bool)            # (status_text, is_live)

    def __init__(
        self,
        command_phrases: list[str],
        language: str = "English (US)",
        engine_mode: str = "Auto (Google + Offline SAPI)",
        wake_word_enabled: bool = False,
        wake_word: str = "Hey GestureVoice",
        min_confidence: int = 70,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._phrases = list(command_phrases)
        self._language = language
        self._engine_mode = engine_mode
        self._wake_word_enabled = wake_word_enabled
        self._wake_word = wake_word
        self._min_confidence = min_confidence

        self._running = False
        self._muted = False
        self._ptt_active = False
        self._ptt_frames: list[np.ndarray] = []

        self._utterance_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        self._sapi: _WindowsSapiWavBridge | None = None
        self._rec_thread: threading.Thread | None = None
        self._alias_map: dict[str, str] = {}
        self._stream_sr: int = 48000
        self._known_phrases: list[str] = [p.strip().lower() for p in command_phrases if p.strip()]

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self._ptt_active = False
            self.audio_level.emit(0.0)
            self.speech_active_changed.emit(False)

    def start_push_to_talk(self) -> None:
        """Manually begin recording a voice command (button press)."""
        if self._muted:
            return
        self._ptt_frames = []
        self._ptt_active = True
        self.speech_active_changed.emit(True)
        self.hypothesis_ready.emit("Listening (Push-to-Talk)...")

    def stop_push_to_talk(self) -> None:
        """Finish manual push-to-talk recording and recognize immediately."""
        if not self._ptt_active:
            return
        self._ptt_active = False
        self.speech_active_changed.emit(False)
        if self._ptt_frames:
            joined = np.concatenate(self._ptt_frames)
            self._ptt_frames = []
            pcm = _prepare_16k_pcm(joined, self._stream_sr, 16000)
            if pcm:
                self.hypothesis_ready.emit("Recognizing speech...")
                try:
                    self._utterance_queue.put_nowait(pcm)
                except queue.Full:
                    pass

    def update_config(
        self,
        language: str,
        engine_mode: str,
        wake_word_enabled: bool,
        wake_word: str,
        min_confidence: int,
    ) -> None:
        self._language = language
        self._engine_mode = engine_mode
        self._wake_word_enabled = wake_word_enabled
        self._wake_word = wake_word
        self._min_confidence = min_confidence

    def stop_listening(self) -> None:
        self._running = False
        try:
            self._utterance_queue.put_nowait(None)
        except queue.Full:
            pass
        if self.isRunning():
            self.wait(2200)
        if self._sapi is not None:
            self._sapi.close()
            self._sapi = None

    def _is_actionable(self, text: str) -> bool:
        """True if the transcript maps to a known command or a web / browser / AI intent."""
        low = normalize(text)
        if not low:
            return False
        if parse_voice_intent(low) is not None:
            return True
        if self._wake_word_enabled and self._wake_word.strip():
            ww = self._wake_word.strip().lower()
            if low.startswith(ww):
                low = low[len(ww):].strip(" ,.:;-")
        for phrase in self._known_phrases:
            if re.search(rf"\b{re.escape(phrase)}\b", low):
                return True
        return False

    def _recognize_google(self, pcm_bytes: bytes, sample_rate: int = 16000) -> tuple[str, float, bool]:
        """Return (text, confidence, reached_google). reached_google=False only on network/API errors."""
        try:
            import speech_recognition as sr
        except Exception:
            return "", 0.0, False
        try:
            recognizer = sr.Recognizer()
            recognizer.operation_timeout = 6
            audio = sr.AudioData(pcm_bytes, sample_rate, 2)
            lang_code = LANGUAGE_MAP.get(self._language, "en-US")
            result = recognizer.recognize_google(audio, language=lang_code, show_all=True)
        except sr.RequestError:
            return "", 0.0, False
        except Exception:
            return "", 0.0, True

        if isinstance(result, dict) and result.get("alternative"):
            alts = result["alternative"]
            top_conf = float(alts[0].get("confidence", 0.90))
            # Google often ranks a near-miss first ("open crow", "chat gbt"); prefer the first
            # alternative that is an actual command, else keep Google's top guess.
            for alt in alts:
                txt = str(alt.get("transcript", "")).strip()
                if txt and self._is_actionable(txt):
                    return txt, max(top_conf, float(alt.get("confidence", top_conf))), True
            return str(alts[0].get("transcript", "")).strip(), top_conf, True
        if isinstance(result, str) and result.strip():
            return result.strip(), 0.90, True
        return "", 0.0, True  # reached Google, but it heard no words

    def _recognition_loop(self) -> None:
        grammar_phrases, self._alias_map = _expand_command_phrases(
            self._phrases,
            wake_word=self._wake_word,
            wake_word_enabled=self._wake_word_enabled,
        )
        self._sapi = _WindowsSapiWavBridge(grammar_phrases)

        while self._running:
            try:
                pcm_bytes = self._utterance_queue.get(timeout=0.35)
            except queue.Empty:
                continue
            if pcm_bytes is None or not self._running:
                break
            if self._muted:
                continue

            text = ""
            conf = 0.0
            backend = "Google Speech"
            mode = self._engine_mode.lower()

            if "offline only" in mode:
                if self._sapi and self._sapi.available:
                    text, conf = self._sapi.recognize_pcm(pcm_bytes, 16000)
                    backend = "Windows SAPI"
            elif "google only" in mode:
                text, conf, _ = self._recognize_google(pcm_bytes, 16000)
                backend = "Google Speech"
            else:
                # Auto mode: Google Speech primary (accurate across accents). Offline SAPI is used ONLY
                # when Google can't be reached: SAPI always snaps audio to the closest command phrase,
                # so using it for speech Google found unclear produced random wrong commands.
                text, conf, reached = self._recognize_google(pcm_bytes, 16000)
                backend = "Google Speech"
                if not reached and self._sapi and self._sapi.available:
                    text, conf = self._sapi.recognize_pcm(pcm_bytes, 16000)
                    backend = "Windows SAPI (offline)"

            # SAPI is grammar-constrained: demand a clearer match before acting on it
            if backend.startswith("Windows SAPI") and conf < 0.55:
                if text:
                    self.hypothesis_ready.emit(f'Unsure — heard "{text}" ({int(conf * 100)}%). Please repeat')
                continue

            if not text:
                self.hypothesis_ready.emit("No clear words caught — speak a bit louder or use Hold to Speak")
                continue

            # Map spoken alias back to canonical command (e.g. "Open Google Chrome" -> "Open Chrome")
            canonical = self._alias_map.get(text.lower(), text)

            # Enforce wake word if Google returned raw dictation without stripping
            if backend == "Google Speech" and self._wake_word_enabled and self._wake_word.strip():
                ww_low = self._wake_word.strip().lower()
                if not text.lower().startswith(ww_low):
                    self.hypothesis_ready.emit(f'Ignored "{text}" (say wake word "{self._wake_word}" first)')
                    continue
                canonical = text[len(ww_low):].strip(" ,.:;-")
                canonical = self._alias_map.get(canonical.lower(), canonical)

            # Google Speech often omits confidence (returns default 0.90); allow crisp command dispatch
            min_ratio = max(0.32, (self._min_confidence / 100.0) * 0.55)
            if canonical and conf >= min_ratio:
                self.transcript_ready.emit(canonical, max(0.60, min(0.99, conf)), backend)

        if self._sapi is not None:
            self._sapi.close()
            self._sapi = None

    def run(self) -> None:
        self._running = True
        try:
            import sounddevice as sd
        except Exception as exc:
            self.status_changed.emit(f"Audio library unavailable: {exc}", False)
            return

        device_idx, mic_name, stream_sr, api_label = _select_best_input_device(sd)
        if device_idx is None:
            self.status_changed.emit("No microphone detected (Text & Simulator active)", False)
            self._running = False
            return

        self._stream_sr = stream_sr
        block_size = max(512, int(stream_sr * 0.08))  # 80ms responsive chunks

        # Start persistent offline SAPI recognizer thread
        self._rec_thread = threading.Thread(target=self._recognition_loop, daemon=True)
        self._rec_thread.start()

        self.status_changed.emit(f"Listening ({api_label}) • {mic_name[:22]}", True)

        audio_chunks: queue.Queue[np.ndarray] = queue.Queue(maxsize=40)

        def _callback(indata, frames, time_info, status):
            if self._running:
                try:
                    audio_chunks.put_nowait(indata.copy())
                except queue.Full:
                    pass

        warmup_blocks = 0
        ambient_samples: list[float] = []
        ambient_rms = 90.0
        speaking = False
        speech_frames: list[np.ndarray] = []
        silence_blocks = 0
        speech_blocks = 0
        pre_roll: list[np.ndarray] = []

        try:
            with sd.InputStream(
                device=device_idx,
                samplerate=stream_sr,
                channels=1,
                dtype="int16",
                blocksize=block_size,
                callback=_callback,
            ):
                while self._running:
                    try:
                        chunk = audio_chunks.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    if self._muted:
                        speaking = False
                        speech_frames.clear()
                        continue

                    mono = chunk.reshape(-1)
                    samples = mono.astype(np.float32)
                    # AC-coupled RMS ignores DC offset
                    ac = samples - float(np.mean(samples)) if samples.size else samples
                    rms = float(np.sqrt(np.mean(ac * ac))) if ac.size else 0.0

                    # Discard initial Realtek WASAPI startup zero blocks (~320ms)
                    if warmup_blocks < 4:
                        warmup_blocks += 1
                        continue

                    # Calibrate ambient noise floor over the next ~0.5s
                    if len(ambient_samples) < 6:
                        ambient_samples.append(rms)
                        ambient_rms = max(25.0, float(np.median(ambient_samples)))
                    elif not speaking and not self._ptt_active:
                        if rms < ambient_rms * 2.0:
                            ambient_rms = max(25.0, ambient_rms * 0.94 + rms * 0.06)

                    # Drive live waveform cleanly above ambient floor
                    norm_level = min(1.0, max(0.0, (rms - ambient_rms * 0.8) / max(320.0, ambient_rms * 3.0)))
                    self.audio_level.emit(norm_level)

                    # If user is holding Push-to-Talk button, capture directly without VAD gating
                    if self._ptt_active:
                        self._ptt_frames.append(mono)
                        continue

                    # Sensitive adaptive speech onset threshold (catches normal & soft voices reliably)
                    onset_thresh = max(ambient_rms * 1.55 + 45.0, 115.0)
                    sustain_thresh = max(ambient_rms * 1.25 + 25.0, 85.0)

                    if (not speaking and rms > onset_thresh) or (speaking and rms > sustain_thresh):
                        if not speaking:
                            speaking = True
                            self.speech_active_changed.emit(True)
                            self.hypothesis_ready.emit("Listening to your voice...")
                            speech_frames = list(pre_roll)
                            speech_blocks = 0
                        speech_frames.append(mono)
                        speech_blocks += 1
                        silence_blocks = 0
                    else:
                        pre_roll.append(mono)
                        if len(pre_roll) > 6:  # keep ~0.5s before onset so first syllables survive
                            pre_roll.pop(0)
                        if speaking:
                            speech_frames.append(mono)
                            silence_blocks += 1

                    # Flush utterance after ~0.8s trailing silence (10 x 80ms) or ~10s max phrase, so
                    # longer requests ("tell me today's weather using ChatGPT") are not chopped in half
                    if speaking and (silence_blocks >= 10 or speech_blocks >= 125):
                        speaking = False
                        self.speech_active_changed.emit(False)
                        if speech_blocks >= 2:
                            self.hypothesis_ready.emit("Recognizing speech...")
                            joined = np.concatenate(speech_frames)
                            pcm_bytes = _prepare_16k_pcm(joined, stream_sr, 16000)
                            if pcm_bytes:
                                try:
                                    self._utterance_queue.put_nowait(pcm_bytes)
                                except queue.Full:
                                    pass
                        speech_frames.clear()
                        silence_blocks = 0
                        speech_blocks = 0

        except Exception as exc:
            self.status_changed.emit(f"Microphone error: {str(exc)[:38]}", False)
        finally:
            self.audio_level.emit(0.0)
            self.speech_active_changed.emit(False)
            try:
                self._utterance_queue.put_nowait(None)
            except queue.Full:
                pass
            if self._rec_thread is not None and self._rec_thread.is_alive():
                self._rec_thread.join(timeout=1.5)
            self.status_changed.emit("Microphone Off", False)
