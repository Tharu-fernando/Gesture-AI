"""Real-time Offline-First Voice Command Engine for GestureVoice.

Privacy & Speech Architecture:
- Speech recognition runs 100% OFFLINE on this PC by default using Vosk (Apache-2.0)
  with a bundled small English model (`vosk-model-small-en-us-0.15`, Apache-2.0).
- All use of SpeechRecognition's built-in Google key (`recognize_google`) is removed.
- Optional online backup (`offline_then_online_backup`) requires BOTH explicit user
  privacy consent AND the user's own official API key stored in Windows Credential
  Manager, and is invoked ONLY when the offline recogniser returns an unclear result.
- Unclear speech, silence, and noise run NOTHING and display "I didn't catch that".
- Stricter confidence is enforced for risky commands (closing windows, locking screen,
  typing text); "Stop" is recognised quickly and reliably; free-text keeps exact words.
- Preserves Push-to-Talk (default), local offline Wake Word (+ 6s follow-up), Mute,
  TTS spoken-reply echo protection, and live mode switching without restart.
"""

from __future__ import annotations

import ctypes
import logging
import platform
import queue
import re
import threading
import time
from typing import Callable

import numpy as np
from PySide6.QtCore import QThread, Signal

from gesturevoice.models import (
    DEFAULT_PTT_HOTKEY,
    VALID_VOICE_ACTIVATION_MODES,
    VALID_VOICE_ENGINE_MODES,
    VoiceActivationMode,
    VoiceEngineMode,
)
from gesturevoice.services.audio_enhancement import AudioEnhancementConfig
from gesturevoice.services.speech_engines import (
    OFFLINE_MODEL_CATALOG,
    ONLINE_BACKUP_PROVIDER,
    OpenAIWhisperOnlineBackup,
    SpeechResult,
    VoskOfflineRecognizer,
    is_risky_command,
    is_stop_command,
)
from gesturevoice.services.virtual_microphone import (
    AudioOutputRouter,
    VirtualMicStatus,
    is_virtual_audio_driver_installed,
)
from gesturevoice.services.voice_intents import normalize, parse_voice_intent

logger = logging.getLogger(__name__)

LANGUAGE_MAP = {lang: spec.lang_code for lang, spec in OFFLINE_MODEL_CATALOG.items()}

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


def strip_wake_word(text: str, wake_word: str) -> tuple[bool, str]:
    """Return `(matched, remainder_without_wake_word)` matching case/punctuation/spacing variants."""
    cleaned = (text or "").strip()
    ww = (wake_word or "").strip()
    if not cleaned or not ww:
        return False, cleaned

    variants = [ww]
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", ww)
    if spaced.lower() != ww.lower():
        variants.append(spaced)
    compact = re.sub(r"\s+", "", ww)
    if compact.lower() not in {v.lower() for v in variants}:
        variants.append(compact)

    for variant in variants:
        tokens = [re.escape(tok) for tok in variant.split() if tok]
        if not tokens:
            continue
        pattern = r"^\s*" + r"[\s,.:;\-!?]*".join(tokens) + r"(?:[\s,.:;\-!?]+(.*)|\s*)$"
        m = re.match(pattern, cleaned, flags=re.IGNORECASE)
        if m:
            remainder = (m.group(1) or "").strip(" ,.:;-!?")
            return True, remainder
    return False, cleaned


def _expand_command_phrases(phrases: list[str]) -> tuple[list[str], dict[str, str]]:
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

    for base in phrases:
        clean = base.strip()
        if not clean:
            continue
        variants = VOICE_ALIASES.get(clean.lower(), [clean])
        if clean not in variants:
            variants = [clean] + list(variants)
        for v in variants:
            _add(v, clean)

    return grammar, alias_to_canonical


def _select_best_input_device(sd, preferred_name: str = "") -> tuple[int | None, str, int, str]:
    """Select the highest-quality active physical microphone, strongly preferring Windows WASAPI."""
    try:
        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception as exc:
        logger.warning("Audio input device enumeration failed: %s", exc)
        return None, "No Microphone", 16000, ""

    def _api_priority(api_name: str) -> int:
        low = api_name.lower()
        if "wasapi" in low:
            return 0
        if "mme" in low:
            return 1
        if "directsound" in low:
            return 2
        return 3

    default_name_hint = preferred_name.strip().lower()[:24] if preferred_name.strip() else ""
    if not default_name_hint:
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
        if any(
            skip in low
            for skip in ("stereo mix", "pc speaker", "sound mapper", "primary sound", "cable output", "voicemeeter out")
        ):
            continue
        api_idx = int(d.get("hostapi", 0))
        api_name = str(hostapis[api_idx].get("name", "")) if 0 <= api_idx < len(hostapis) else ""
        prio = _api_priority(api_name)
        if prio >= 3:
            continue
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

    try:
        dev_info = sd.query_devices(kind="input")
        idx = int(dev_info["index"])
        sr = int(dev_info.get("default_samplerate", 16000))
        return idx, str(dev_info.get("name", "Default Microphone")), sr, "Default"
    except Exception as exc:
        logger.warning("Default microphone lookup failed: %s", exc)
        return None, "No Microphone", 16000, ""


def _resample(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Band-limited resample: windowed-sinc low-pass first to prevent aliasing hiss."""
    if source_sr == target_sr or audio.size < 2:
        return audio
    if source_sr > target_sr:
        fc = 0.45 * target_sr / float(source_sr)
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
        gain = min(12.0, 24500.0 / peak)
        audio = np.clip(audio * gain, -32767.0, 32767.0)

    pad = np.zeros(int(target_sr * 0.18), dtype=np.int16)
    pcm = np.concatenate([pad, audio.astype(np.int16), pad])
    return pcm.tobytes()


def _normalize_engine_mode(mode: str) -> VoiceEngineMode:
    low = (mode or "").strip().lower()
    if low == "offline_then_online_backup":
        return "offline_then_online_backup"
    return "offline_private"


class VoiceWorker(QThread):
    """Captures live WASAPI mic audio with offline-first Vosk speech recognition and privacy activation modes."""

    audio_level = Signal(float)                   # 0.0 .. 1.0 live microphone energy
    speech_active_changed = Signal(bool)          # True while actively capturing a command
    hypothesis_ready = Signal(str)                # Live status feedback while capturing/recognizing
    transcript_ready = Signal(str, float, str)    # (transcript, confidence, backend_name)
    status_changed = Signal(str, bool)            # (status_text, is_live)
    listening_state_changed = Signal(str, str)    # (state_key, display_text)
    engine_indicator_changed = Signal(str, bool)  # (honest_engine_text, is_online_active)
    virtual_mic_status_changed = Signal(object)   # VirtualMicStatus (state/device/error)

    def __init__(
        self,
        command_phrases: list[str],
        language: str = "English (US)",
        engine_mode: str = "offline_private",
        online_backup_consented: bool = False,
        voice_activation_mode: VoiceActivationMode = "push_to_talk",
        ptt_hotkey: str = DEFAULT_PTT_HOTKEY,
        wake_word_enabled: bool = False,
        wake_word: str = "Hey GestureVoice",
        min_confidence: int = 70,
        audio_config: AudioEnhancementConfig | None = None,
        mic_device_name: str = "",
        virtual_mic_enabled: bool = False,
        virtual_audio_output_device: str = "",
        is_speaking_fn: Callable[[], bool] | None = None,
        offline_recognizer: VoskOfflineRecognizer | None = None,
        online_backup: OpenAIWhisperOnlineBackup | None = None,
        # Test injection hooks (zero real mic / network in automated tests)
        wake_detector_fn: Callable[[bytes, int], tuple[str, float]] | None = None,
        offline_recognizer_fn: Callable[[bytes, int], SpeechResult] | None = None,
        online_recognizer_fn: Callable[[bytes, int], SpeechResult] | None = None,
        sapi_recognizer_fn: Callable[[bytes, int], tuple[str, float]] | None = None,
        google_recognizer_fn: Callable[[bytes, int], tuple[str, float, bool]] | None = None,
        local_wake_available_fn: Callable[[], bool] | None = None,
        clock_fn: Callable[[], float] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._phrases = list(command_phrases)
        self._language = language
        self._engine_mode: VoiceEngineMode = _normalize_engine_mode(engine_mode)
        self._online_backup_consented = bool(online_backup_consented)

        if voice_activation_mode in VALID_VOICE_ACTIVATION_MODES:
            self._activation_mode: VoiceActivationMode = voice_activation_mode
        elif wake_word_enabled:
            self._activation_mode = "wake_word"
        else:
            self._activation_mode = "push_to_talk"

        self._ptt_hotkey = (ptt_hotkey or DEFAULT_PTT_HOTKEY).strip()
        self._wake_word = (wake_word or "Hey GestureVoice").strip()
        self._min_confidence = min_confidence
        self._audio_config = audio_config or AudioEnhancementConfig()
        self._mic_device_name = mic_device_name
        self._virtual_mic_enabled = bool(virtual_mic_enabled)
        self._virtual_audio_output_device = virtual_audio_output_device
        self._pending_vmic_cfg: tuple[bool, str] | None = (
            (True, virtual_audio_output_device) if virtual_mic_enabled else None
        )
        self._audio_router: AudioOutputRouter | None = None

        # Offline-first Vosk engine & opt-in official online backup
        self._offline_engine = offline_recognizer or VoskOfflineRecognizer(language=self._language)
        self._online_backup = online_backup or OpenAIWhisperOnlineBackup()
        self._pending_model_lang: str | None = None

        # Injectable hooks for automated offline tests & TTS self-trigger guard
        self._is_speaking_fn = is_speaking_fn
        self._wake_detector_fn = wake_detector_fn
        self._offline_recognizer_fn = offline_recognizer_fn
        self._online_recognizer_fn = online_recognizer_fn
        self._legacy_offline_fn = sapi_recognizer_fn
        self._legacy_online_fn = google_recognizer_fn
        self._local_wake_available_fn = local_wake_available_fn
        self._clock = clock_fn or time.perf_counter

        self._running = False
        self._muted = False

        # Push-to-Talk state
        self._ptt_lock = threading.Lock()
        self._ptt_active = False
        self._ptt_started_ts: float = 0.0
        self._ptt_frames: list[np.ndarray] = []
        self._min_ptt_s: float = 0.18
        self._max_ptt_s: float = 15.0

        # Wake-word follow-up window (~6s) & TTS echo guard
        self._wake_followup_s: float = 6.0
        self._wake_followup_until: float = 0.0
        self._last_tts_ts: float = 0.0
        self._tts_echo_tail_s: float = 0.45

        # VAD state (active ONLY in wake_word / always_listening modes)
        self._warmup_blocks = 0
        self._ambient_samples: list[float] = []
        self._ambient_rms = 35.0
        self._speaking = False
        self._speech_frames: list[np.ndarray] = []
        self._silence_blocks = 0
        self._speech_blocks = 0
        self._pre_roll: list[np.ndarray] = []

        self._utterance_queue: queue.Queue[tuple[bytes, str] | None] = queue.Queue(maxsize=4)
        self._rec_thread: threading.Thread | None = None
        _, self._alias_map = _expand_command_phrases(self._phrases)
        self._stream_sr: int = 48000
        self._known_phrases: list[str] = [p.strip().lower() for p in command_phrases if p.strip()]
        self._last_state_pair: tuple[str, str] = ("", "")
        self._last_engine_pair: tuple[str, bool] = ("", False)

    @property
    def activation_mode(self) -> VoiceActivationMode:
        return self._activation_mode

    @property
    def engine_mode(self) -> VoiceEngineMode:
        return self._engine_mode

    def _can_use_online_backup(self) -> bool:
        """Online backup is strictly allowed ONLY when mode + explicit user consent + credentials all exist."""
        if self._engine_mode != "offline_then_online_backup":
            return False
        if not self._online_backup_consented:
            return False
        if self._online_recognizer_fn is not None or self._legacy_online_fn is not None:
            return True
        return self._online_backup.has_credentials()

    def current_engine_indicator(self) -> tuple[str, bool]:
        """Return honest UI engine indicator string + whether online backup is armed."""
        if self._can_use_online_backup():
            return f"Online - audio is sent to {self._online_backup.provider_name} (backup only)", True
        return "Offline - audio stays on this PC", False

    def _emit_engine_indicator(self, sending_online_now: bool = False) -> None:
        if sending_online_now and self._can_use_online_backup():
            pair = (f"Online - audio is sent to {self._online_backup.provider_name}", True)
        else:
            pair = self.current_engine_indicator()
        if pair != self._last_engine_pair:
            self._last_engine_pair = pair
            self.engine_indicator_changed.emit(pair[0], pair[1])

    def _emit_state(self, state_key: str, label: str) -> None:
        pair = (state_key, label)
        if pair != self._last_state_pair:
            self._last_state_pair = pair
            self.listening_state_changed.emit(state_key, label)

    def _is_offline_engine_ready(self) -> bool:
        if self._offline_recognizer_fn is not None or self._legacy_offline_fn is not None:
            return True
        return self._offline_engine.ready

    def _is_local_wake_available(self) -> bool:
        if self._local_wake_available_fn is not None:
            return bool(self._local_wake_available_fn())
        if self._wake_detector_fn is not None:
            return True
        return self._is_offline_engine_ready()

    def _emit_idle_state(self) -> None:
        self._emit_engine_indicator(False)
        if self._muted:
            self._emit_state("muted", "Muted")
            return
        if self._offline_engine.loading:
            self._emit_state("loading", "Loading voice model")
            return
        if not self._is_offline_engine_ready() and self._offline_engine.error:
            self._emit_state("unavailable", self._offline_engine.error)
            return
        if self._activation_mode == "push_to_talk":
            self._emit_state("ptt_idle", f"Hold {self._ptt_hotkey} to speak")
            return
        if self._activation_mode == "wake_word":
            if self._clock() < self._wake_followup_until:
                self._emit_state("listening", "Listening")
            elif not self._is_local_wake_available():
                self._emit_state("unavailable", "Wake word unavailable — use Push-to-Talk")
            else:
                self._emit_state("wake_waiting", "Waiting for wake word")
            return
        self._emit_state("listening", "Listening")

    def _is_tts_playing_or_echo(self) -> bool:
        now = self._clock()
        if self._is_speaking_fn is not None:
            try:
                if self._is_speaking_fn():
                    self._last_tts_ts = now
                    return True
            except Exception as exc:
                logger.debug("is_speaking_fn error: %s", exc)
        return self._last_tts_ts > 0.0 and (now - self._last_tts_ts) < self._tts_echo_tail_s

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._muted:
            with self._ptt_lock:
                self._ptt_active = False
                self._ptt_frames.clear()
            self._wake_followup_until = 0.0
            self._reset_vad()
            self.audio_level.emit(0.0)
            self.speech_active_changed.emit(False)
        self._emit_idle_state()

    def _reset_vad(self) -> None:
        self._speaking = False
        self._speech_frames.clear()
        self._silence_blocks = 0
        self._speech_blocks = 0
        self._pre_roll.clear()

    def start_push_to_talk(self) -> None:
        """Begin Push-to-Talk capture (from on-screen button or global hotkey)."""
        if self._muted:
            return
        with self._ptt_lock:
            if self._ptt_active:
                return
            self._ptt_frames = []
            self._ptt_active = True
            self._ptt_started_ts = self._clock()
        self._reset_vad()
        self.speech_active_changed.emit(True)
        self._emit_state("listening", "Listening")
        self.hypothesis_ready.emit("Listening (Push-to-Talk)...")

    def stop_push_to_talk(self, *, enqueue: bool = True) -> bytes:
        """Finish Push-to-Talk capture; returns 16 kHz PCM bytes if valid, else b''."""
        with self._ptt_lock:
            if not self._ptt_active:
                return b""
            self._ptt_active = False
            held_s = self._clock() - self._ptt_started_ts
            frames = list(self._ptt_frames)
            self._ptt_frames = []

        self.speech_active_changed.emit(False)
        if self._muted:
            self._emit_idle_state()
            return b""

        if not frames:
            if held_s < self._min_ptt_s:
                self.hypothesis_ready.emit("Hold a little longer to speak")
            self._emit_idle_state()
            return b""

        joined = np.concatenate(frames)
        audio_dur_s = joined.size / float(max(1, self._stream_sr))
        if held_s < self._min_ptt_s and audio_dur_s < 0.16:
            self.hypothesis_ready.emit("Hold a little longer to speak")
            self._emit_idle_state()
            return b""

        pcm = _prepare_16k_pcm(joined, self._stream_sr, 16000)
        if not pcm:
            self._emit_idle_state()
            return b""

        if enqueue:
            self._emit_state("processing", "Processing")
            self.hypothesis_ready.emit("Processing speech...")
            try:
                self._utterance_queue.put_nowait((pcm, "ptt"))
            except queue.Full:
                self._emit_idle_state()
        return pcm

    def update_config(
        self,
        language: str,
        engine_mode: str,
        wake_word_enabled: bool = False,
        wake_word: str = "Hey GestureVoice",
        min_confidence: int = 70,
        voice_activation_mode: VoiceActivationMode | None = None,
        ptt_hotkey: str | None = None,
        online_backup_consented: bool | None = None,
    ) -> None:
        """Apply voice settings immediately without restarting the microphone thread."""
        if language and language != self._language:
            self._language = language
            self._pending_model_lang = language

        self._engine_mode = _normalize_engine_mode(engine_mode)
        if online_backup_consented is not None:
            self._online_backup_consented = bool(online_backup_consented)
        self._min_confidence = min_confidence
        if ptt_hotkey is not None and ptt_hotkey.strip():
            self._ptt_hotkey = ptt_hotkey.strip()

        new_ww = (wake_word or "Hey GestureVoice").strip()
        if new_ww:
            self._wake_word = new_ww

        if voice_activation_mode in VALID_VOICE_ACTIVATION_MODES:
            new_mode: VoiceActivationMode = voice_activation_mode
        else:
            new_mode = "wake_word" if wake_word_enabled else self._activation_mode

        if new_mode != self._activation_mode:
            self._activation_mode = new_mode
            self._wake_followup_until = 0.0
            self._reset_vad()
            with self._ptt_lock:
                self._ptt_active = False
                self._ptt_frames.clear()
            self.speech_active_changed.emit(False)
            if new_mode == "wake_word" and not self._is_local_wake_available():
                self.hypothesis_ready.emit(
                    "Local offline wake-word detection is unavailable — switch to Push-to-Talk."
                )

        self._emit_idle_state()

    def request_model_reload(self, language: str | None = None) -> None:
        """Reload offline Vosk model cleanly on the recognition background thread."""
        self._pending_model_lang = language or self._language

    def update_audio_config(self, audio_config: AudioEnhancementConfig) -> None:
        self._audio_config = audio_config
        router = self._audio_router
        if router is not None:
            router.set_internal_enhancement_enabled(audio_config.enabled)
            router.update_enhancement_config(audio_config)

    def set_virtual_mic_config(self, enabled: bool, output_device_name: str = "") -> None:
        self._virtual_mic_enabled = bool(enabled)
        self._virtual_audio_output_device = output_device_name
        self._pending_vmic_cfg = (bool(enabled), output_device_name)

    @staticmethod
    def _detect_sleep_wake_jump(prev_wall_ts: float, now_wall_ts: float, threshold_s: float = 5.0) -> bool:
        """Return True when wall-clock jumps forward unexpectedly (Windows sleep/hibernate wake)."""
        return (now_wall_ts - prev_wall_ts) >= threshold_s

    def begin_stop(self) -> None:
        """Non-blocking signal to stop microphone & speech worker loops immediately."""
        self._running = False
        try:
            self._utterance_queue.put_nowait(None)
        except queue.Full:
            pass

    def stop_listening(self, timeout_ms: int = 1800) -> None:
        self.begin_stop()
        if self.isRunning():
            self.wait(max(300, int(timeout_ms)))
        self._offline_engine.close()

    # ------------------------------------------------------------------
    # Offline-First Speech Recognition + Opt-In Online Backup
    # ------------------------------------------------------------------

    def _run_offline_stt(self, pcm_bytes: bytes, sample_rate: int = 16000) -> SpeechResult:
        if self._offline_recognizer_fn is not None:
            return self._offline_recognizer_fn(pcm_bytes, sample_rate)
        if self._legacy_offline_fn is not None:
            txt, conf = self._legacy_offline_fn(pcm_bytes, sample_rate)
            unclear = (not txt.strip()) or (conf < 0.50)
            return SpeechResult(text=txt.strip(), confidence=conf, min_word_conf=conf, is_unclear=unclear, backend="Offline (Vosk)")
        return self._offline_engine.recognize_pcm(pcm_bytes, sample_rate)

    def _run_online_backup(self, pcm_bytes: bytes, sample_rate: int = 16000) -> SpeechResult:
        """Invoke online backup ONLY when mode == offline_then_online_backup AND consented AND credentials exist."""
        if not self._can_use_online_backup():
            return SpeechResult(is_unclear=True, backend="Offline (Vosk)")
        self._emit_engine_indicator(sending_online_now=True)
        try:
            if self._online_recognizer_fn is not None:
                return self._online_recognizer_fn(pcm_bytes, sample_rate)
            if self._legacy_online_fn is not None:
                txt, conf, reached = self._legacy_online_fn(pcm_bytes, sample_rate)
                return SpeechResult(
                    text=txt.strip() if reached else "",
                    confidence=conf if reached else 0.0,
                    min_word_conf=conf if reached else 0.0,
                    is_unclear=(not reached) or (not txt.strip()),
                    backend=self._online_backup.provider_name,
                )
            return self._online_backup.transcribe(
                pcm_bytes,
                language=self._language,
                user_consented=self._online_backup_consented,
                sample_rate=sample_rate,
            )
        finally:
            self._emit_engine_indicator(sending_online_now=False)

    def _detect_wake_word_offline(self, pcm_bytes: bytes, sample_rate: int = 16000) -> tuple[bool, str, float]:
        """Run 100% LOCAL OFFLINE wake-word detection. Never calls any network service."""
        if not self._is_local_wake_available():
            return False, "", 0.0
        if self._wake_detector_fn is not None:
            raw_text, conf = self._wake_detector_fn(pcm_bytes, sample_rate)
            if not raw_text or conf < 0.50:
                return False, "", conf
            matched, remainder = strip_wake_word(raw_text, self._wake_word)
            return (True, remainder, conf) if matched else (False, "", conf)

        res = self._run_offline_stt(pcm_bytes, sample_rate)
        if not res.text or res.confidence < 0.48:
            return False, "", res.confidence
        matched, remainder = strip_wake_word(res.text, self._wake_word)
        return (True, remainder, res.confidence) if matched else (False, "", res.confidence)

    def _recognize_offline_first(self, pcm_bytes: bytes) -> SpeechResult:
        """Always run offline first; only escalate to opt-in online backup when offline is unclear."""
        off_res = self._run_offline_stt(pcm_bytes, 16000)
        if not off_res.is_unclear and off_res.text:
            return off_res
        if self._can_use_online_backup():
            on_res = self._run_online_backup(pcm_bytes, 16000)
            if not on_res.is_unclear and on_res.text:
                return on_res
            if on_res.error and not off_res.error:
                off_res.error = on_res.error
        return off_res

    def poll_timers(self) -> None:
        """Enforce Push-to-Talk max hold timeout and Wake-Word follow-up expiration."""
        now = self._clock()
        with self._ptt_lock:
            ptt_expired = self._ptt_active and ((now - self._ptt_started_ts) >= self._max_ptt_s)
        if ptt_expired:
            self.hypothesis_ready.emit(f"Max Push-to-Talk length ({int(self._max_ptt_s)}s) reached — processing...")
            self.stop_push_to_talk(enqueue=True)

        if self._wake_followup_until > 0.0 and now >= self._wake_followup_until:
            self._wake_followup_until = 0.0
            if self._activation_mode == "wake_word" and not self._muted:
                self.hypothesis_ready.emit("Wake word timed out — waiting for wake word")
            self._emit_idle_state()

    def _passes_safety_confidence(self, text: str, conf: float, min_word_conf: float) -> bool:
        """Enforce stricter confidence for risky actions and fast reliable matching for 'Stop'."""
        if not text.strip():
            return False
        if is_stop_command(text):
            return conf >= 0.50
        if is_risky_command(text):
            return conf >= 0.78 and min_word_conf >= 0.58
        min_ratio = max(0.50, (self._min_confidence / 100.0) * 0.75)
        return conf >= min_ratio

    def process_utterance_sync(self, pcm_bytes: bytes, source: str) -> str | None:
        """Process one captured utterance offline-first, respecting Mute, activation mode, and safety thresholds."""
        if self._muted or not pcm_bytes:
            self._emit_idle_state()
            return None

        self.poll_timers()
        res = SpeechResult(is_unclear=True)

        if source == "ptt":
            res = self._recognize_offline_first(pcm_bytes)
        elif source == "always_vad":
            if self._activation_mode != "always_listening":
                self._emit_idle_state()
                return None
            res = self._recognize_offline_first(pcm_bytes)
        elif source == "wake_vad":
            if self._activation_mode != "wake_word":
                self._emit_idle_state()
                return None

            now = self._clock()
            if now < self._wake_followup_until:
                self._wake_followup_until = 0.0
                res = self._recognize_offline_first(pcm_bytes)
                matched_ww, rem = strip_wake_word(res.text, self._wake_word)
                if matched_ww:
                    res.text = rem
            else:
                if not self._is_local_wake_available():
                    self._emit_state("unavailable", "Wake word unavailable — use Push-to-Talk")
                    self.hypothesis_ready.emit(
                        "Local offline wake-word engine unavailable — please switch to Push-to-Talk."
                    )
                    return None

                detected, offline_remainder, wake_conf = self._detect_wake_word_offline(pcm_bytes, 16000)
                if not detected:
                    self._emit_idle_state()
                    return None

                if not offline_remainder.strip():
                    self._wake_followup_until = self._clock() + self._wake_followup_s
                    self._emit_state("listening", "Listening")
                    self.hypothesis_ready.emit(f'Heard "{self._wake_word}" — listening for command...')
                    return None

                # One-sentence wake word + command: offline result used first; online backup only if unclear
                res = SpeechResult(
                    text=offline_remainder,
                    confidence=wake_conf,
                    min_word_conf=wake_conf,
                    is_unclear=not self._passes_safety_confidence(offline_remainder, wake_conf, wake_conf),
                    backend="Offline (Vosk)",
                )
                if res.is_unclear and self._can_use_online_backup():
                    on_res = self._run_online_backup(pcm_bytes, 16000)
                    if not on_res.is_unclear and on_res.text:
                        matched_on, rem_on = strip_wake_word(on_res.text, self._wake_word)
                        on_res.text = rem_on if matched_on else on_res.text
                        res = on_res
        else:
            self._emit_idle_state()
            return None

        # Strip accidental wake word in PTT / Always Listening
        text = res.text.strip()
        if text:
            matched_ww, rem = strip_wake_word(text, self._wake_word)
            if matched_ww:
                text = rem

        if res.is_unclear or not text or not self._passes_safety_confidence(text, res.confidence, res.min_word_conf):
            if res.error:
                self.hypothesis_ready.emit(res.error)
            else:
                self.hypothesis_ready.emit("I didn't catch that")
            self._emit_idle_state()
            return None

        canonical = self._alias_map.get(text.lower(), text)
        self.transcript_ready.emit(canonical, max(0.50, min(0.99, res.confidence)), res.backend)
        self._emit_idle_state()
        return canonical

    def feed_audio_chunk(
        self,
        mono_int16: np.ndarray,
        sample_rate: int | None = None,
        *,
        enqueue: bool = True,
    ) -> tuple[bytes, str] | None:
        """Process one mono int16 mic chunk through audio router, PTT buffer, or mode-gated VAD."""
        if sample_rate is not None:
            self._stream_sr = int(sample_rate)

        if self._muted:
            self._reset_vad()
            self.poll_timers()
            return None

        mono = mono_int16.reshape(-1)
        if self._audio_router is not None:
            mono, enh_stats = self._audio_router.route_chunk(mono)
            transient_only = enh_stats.is_transient_only
        else:
            transient_only = False

        # Push-to-Talk capture takes immediate priority
        with self._ptt_lock:
            ptt_on = self._ptt_active
            if ptt_on:
                self._ptt_frames.append(mono.copy())
                held_s = self._clock() - self._ptt_started_ts
            else:
                held_s = 0.0

        samples = mono.astype(np.float32)
        ac = samples - float(np.mean(samples)) if samples.size else samples
        rms = float(np.sqrt(np.mean(ac * ac))) if ac.size else 0.0

        if ptt_on:
            norm_level = min(1.0, max(0.0, rms / 1800.0))
            self.audio_level.emit(norm_level)
            if held_s >= self._max_ptt_s:
                self.hypothesis_ready.emit(f"Max Push-to-Talk length ({int(self._max_ptt_s)}s) reached — processing...")
                pcm = self.stop_push_to_talk(enqueue=enqueue)
                return (pcm, "ptt") if pcm else None
            return None

        self.poll_timers()

        # STRICT PRIVACY: in Push-to-Talk mode, NEVER run VAD, buffer, save, or enqueue ambient audio!
        if self._activation_mode == "push_to_talk":
            self.audio_level.emit(0.0)
            self._reset_vad()
            return None

        # Prevent self-triggering while GestureVoice is speaking aloud
        if self._is_tts_playing_or_echo():
            self._reset_vad()
            self.audio_level.emit(0.0)
            return None

        if self._warmup_blocks < 4:
            self._warmup_blocks += 1
            return None

        if len(self._ambient_samples) < 6:
            self._ambient_samples.append(rms)
            self._ambient_rms = max(18.0, float(np.median(self._ambient_samples)))
        elif not self._speaking:
            if rms < self._ambient_rms * 2.0:
                self._ambient_rms = max(18.0, self._ambient_rms * 0.94 + rms * 0.06)

        norm_level = min(1.0, max(0.0, (rms - self._ambient_rms * 0.8) / max(220.0, self._ambient_rms * 3.0)))
        self.audio_level.emit(norm_level)

        onset_thresh = max(self._ambient_rms * 1.65 + 26.0, 62.0)
        sustain_thresh = max(self._ambient_rms * 1.25 + 16.0, 42.0)

        if (not self._speaking and rms > onset_thresh and not transient_only) or (
            self._speaking and rms > sustain_thresh
        ):
            if not self._speaking:
                self._speaking = True
                self.speech_active_changed.emit(True)
                if self._activation_mode == "always_listening" or self._clock() < self._wake_followup_until:
                    self._emit_state("listening", "Listening")
                    self.hypothesis_ready.emit("Listening to your voice...")
                self._speech_frames = list(self._pre_roll)
                self._speech_blocks = 0
            self._speech_frames.append(mono)
            self._speech_blocks += 1
            self._silence_blocks = 0
        else:
            self._pre_roll.append(mono)
            if len(self._pre_roll) > 6:
                self._pre_roll.pop(0)
            if self._speaking:
                self._speech_frames.append(mono)
                self._silence_blocks += 1

        if self._speaking and (self._silence_blocks >= 10 or self._speech_blocks >= 125):
            self._speaking = False
            self.speech_active_changed.emit(False)
            result: tuple[bytes, str] | None = None
            if self._speech_blocks >= 2:
                joined = np.concatenate(self._speech_frames)
                pcm_bytes = _prepare_16k_pcm(joined, self._stream_sr, 16000)
                if pcm_bytes:
                    src = "wake_vad" if self._activation_mode == "wake_word" else "always_vad"
                    result = (pcm_bytes, src)
                    if enqueue:
                        if src == "always_vad" or self._clock() < self._wake_followup_until:
                            self._emit_state("processing", "Processing")
                            self.hypothesis_ready.emit("Processing speech...")
                        try:
                            self._utterance_queue.put_nowait(result)
                        except queue.Full:
                            pass
            self._speech_frames.clear()
            self._silence_blocks = 0
            self._speech_blocks = 0
            return result

        return None

    def _load_offline_model_bg(self, lang: str) -> None:
        if self._offline_recognizer_fn is not None or self._legacy_offline_fn is not None:
            self._emit_idle_state()
            return
        self._emit_state("loading", "Loading voice model")
        self.hypothesis_ready.emit(f"Loading offline voice model ({lang})...")
        ok, msg = self._offline_engine.load(language=lang)
        if not ok:
            self.hypothesis_ready.emit(msg)
        self._emit_idle_state()

    def _recognition_loop(self) -> None:
        _, self._alias_map = _expand_command_phrases(self._phrases)
        self._load_offline_model_bg(self._language)

        while self._running:
            if self._pending_model_lang is not None:
                lang = self._pending_model_lang
                self._pending_model_lang = None
                self._load_offline_model_bg(lang)

            try:
                item = self._utterance_queue.get(timeout=0.35)
            except queue.Empty:
                self.poll_timers()
                continue
            if item is None or not self._running:
                break
            pcm_bytes, source = item
            self.process_utterance_sync(pcm_bytes, source)

        self._offline_engine.close()

    def run(self) -> None:
        self._running = True
        if platform.system() == "Windows":
            try:
                ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), 1)
            except Exception as exc:
                logger.debug("Could not boost VoiceWorker thread priority: %s", exc)
        try:
            import sounddevice as sd
        except Exception as exc:
            self.status_changed.emit(f"Audio library unavailable: {exc}", False)
            return

        self._rec_thread = threading.Thread(target=self._recognition_loop, name="GestureVoice-VoiceRec", daemon=True)
        self._rec_thread.start()

        reconnect_attempts = 0
        try:
            while self._running:
                device_idx, mic_name, stream_sr, api_label = _select_best_input_device(sd, self._mic_device_name)
                if device_idx is None:
                    reconnect_attempts += 1
                    if reconnect_attempts == 1:
                        self.status_changed.emit("No microphone detected (retrying in background...)", False)
                    deadline = time.perf_counter() + min(6.0, 2.0 + reconnect_attempts * 0.75)
                    while self._running and time.perf_counter() < deadline:
                        time.sleep(0.1)
                    continue

                self._stream_sr = stream_sr
                if self._audio_router is None:
                    self._audio_router = AudioOutputRouter(
                        sample_rate=stream_sr,
                        enhancement_config=self._audio_config,
                        internal_enhancement_enabled=self._audio_config.enabled,
                    )
                else:
                    self._audio_router.reset(sample_rate=stream_sr)
                    self._audio_router.set_internal_enhancement_enabled(self._audio_config.enabled)
                    self._audio_router.update_enhancement_config(self._audio_config)

                block_size = max(512, int(stream_sr * 0.08))
                audio_chunks: queue.Queue[np.ndarray] = queue.Queue(maxsize=40)

                def _callback(indata, frames, time_info, status):
                    if self._running:
                        try:
                            audio_chunks.put_nowait(indata.copy())
                        except queue.Full:
                            pass

                self._warmup_blocks = 0
                self._ambient_samples = []
                self._ambient_rms = 35.0
                self._reset_vad()
                idle_timeouts = 0

                try:
                    with sd.InputStream(
                        device=device_idx,
                        samplerate=stream_sr,
                        channels=1,
                        dtype="int16",
                        blocksize=block_size,
                        callback=_callback,
                    ):
                        reconnect_attempts = 0
                        last_wall_ts = time.time()
                        self.status_changed.emit(f"Mic ready ({api_label}) • {mic_name[:22]}", True)
                        self._emit_idle_state()
                        while self._running:
                            now_wall_ts = time.time()
                            if self._detect_sleep_wake_jump(last_wall_ts, now_wall_ts):
                                logger.info("System sleep/wake detected — reconnecting microphone stream cleanly.")
                                raise RuntimeError("Reconnecting microphone after sleep/wake")
                            last_wall_ts = now_wall_ts
                            if self._pending_vmic_cfg is not None and self._audio_router is not None:
                                want_vmic, dev_name = self._pending_vmic_cfg
                                self._pending_vmic_cfg = None
                                if want_vmic:
                                    self.virtual_mic_status_changed.emit(
                                        VirtualMicStatus(
                                            state="starting",
                                            active=False,
                                            driver_available=is_virtual_audio_driver_installed(),
                                            message="Virtual Mic: STARTING",
                                        )
                                    )
                                    self._audio_router.virtual_mic.start(
                                        output_device_name=dev_name,
                                        sample_rate=stream_sr,
                                        input_device_name=mic_name,
                                    )
                                else:
                                    self._audio_router.virtual_mic.stop()
                                self.virtual_mic_status_changed.emit(self._audio_router.virtual_mic.status())

                            try:
                                chunk = audio_chunks.get(timeout=0.25)
                                idle_timeouts = 0
                            except queue.Empty:
                                idle_timeouts += 1
                                self.poll_timers()
                                if idle_timeouts >= 20:
                                    raise RuntimeError("Audio stream stalled")
                                continue

                            self.feed_audio_chunk(chunk.reshape(-1), sample_rate=stream_sr, enqueue=True)
                except Exception as exc:
                    if not self._running:
                        break
                    reconnect_attempts += 1
                    self.status_changed.emit(f"Mic reconnecting ({str(exc)[:28]})...", False)
                    self.audio_level.emit(0.0)
                    self.speech_active_changed.emit(False)
                    deadline = time.perf_counter() + min(5.0, 1.2 + reconnect_attempts * 0.6)
                    while self._running and time.perf_counter() < deadline:
                        time.sleep(0.1)
        finally:
            if self._audio_router is not None:
                self._audio_router.close()
                self.virtual_mic_status_changed.emit(self._audio_router.virtual_mic.status())
            self.audio_level.emit(0.0)
            self.speech_active_changed.emit(False)
            try:
                self._utterance_queue.put_nowait(None)
            except queue.Full:
                pass
            if self._rec_thread is not None and self._rec_thread.is_alive():
                self._rec_thread.join(timeout=1.5)
            self.status_changed.emit("Microphone Off", False)
            self._emit_state("muted", "Muted")
