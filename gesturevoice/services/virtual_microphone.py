"""Windows Virtual Microphone Output & Shared Audio Output Router for GestureVoice.

Implements a single-pass audio routing architecture:
    Physical Microphone
        -> Audio Capture (VoiceWorker)
        -> Shared AI Audio Enhancement Engine (runs ONCE per chunk)
        -> AudioOutputRouter:
             A) Internal Output -> GestureVoice VAD, Voice Commands & Speech Recognition
             B) External Output -> VirtualMicOutput -> Windows Virtual Playback Endpoint
                                   (e.g. VB-CABLE 'CABLE Input' -> Discord/Zoom/Meet/Teams
                                    select 'CABLE Output' as their Microphone)

Strict safety guarantees:
- Never confuses virtual playback endpoints (write target) with recording endpoints (external mic).
- Never reports `LIVE` unless a real virtual audio playback endpoint is actually opened.
- Never silently installs drivers or modifies Windows system audio settings.
- Prevents feedback loops (rejects routing a virtual cable's output back into its own input).
- Uses a bounded buffer (max 4 chunks) with mono->stereo conversion and silence underrun fill.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from gesturevoice.services.audio_enhancement import (
    AudioEnhancementConfig,
    AudioEnhancementEngine,
    AudioEnhancementStats,
)

logger = logging.getLogger(__name__)

VirtualMicState = Literal["off", "starting", "live", "error"]

# Known Windows virtual audio playback endpoints -> corresponding recording endpoint name
_VIRTUAL_PLAYBACK_PATTERNS: list[tuple[str, str]] = [
    ("cable input", "CABLE Output (VB-Audio Virtual Cable)"),
    ("vb-audio virtual cable", "CABLE Output (VB-Audio Virtual Cable)"),
    ("voicemeeter aux input", "VoiceMeeter Aux Output"),
    ("voicemeeter vaio3 input", "VoiceMeeter VAIO3 Output"),
    ("voicemeeter input", "VoiceMeeter Output"),
    ("line 1 (virtual audio cable)", "Line 1 (Virtual Audio Cable)"),
    ("virtual audio cable", "Virtual Audio Cable (Recording)"),
]

_VIRTUAL_RECORDING_SKIP = (
    "stereo mix",
    "pc speaker",
    "sound mapper",
    "primary sound",
    "cable output",
    "voicemeeter out",
    "voicemeeter aux out",
)


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Normalized metadata for a Windows physical microphone or virtual audio playback endpoint."""

    index: int
    name: str
    host_api: str
    sample_rate: int
    channels: int
    is_virtual: bool = False
    paired_mic_name: str = ""


@dataclass
class VirtualMicStatus:
    """Real-time status snapshot for Virtual Microphone UI indicators and diagnostics."""

    state: VirtualMicState = "off"
    active: bool = False
    driver_available: bool = False
    output_device_name: str = ""
    external_mic_name: str = ""
    sample_rate: int = 48000
    channels: int = 2
    chunks_sent: int = 0
    chunks_dropped: int = 0
    underruns: int = 0
    latency_ms: float = 0.0
    message: str = "Virtual Mic: OFF"
    error: str = ""


def _host_api_priority(api_name: str) -> int:
    low = api_name.lower()
    if "wasapi" in low:
        return 0
    if "mme" in low:
        return 1
    if "directsound" in low:
        return 2
    return 3  # WDM-KS last


def _match_virtual_playback(device_name: str) -> str | None:
    """If `device_name` is a known virtual playback endpoint, return its paired recording mic name."""
    low = device_name.lower()
    if "cable output" in low or "voicemeeter out" in low:
        return None
    for pat, paired in _VIRTUAL_PLAYBACK_PATTERNS:
        if pat in low:
            return paired
    return None


def list_physical_microphones() -> list[AudioDeviceInfo]:
    """Enumerate usable physical microphone input devices (preferring WASAPI, deduplicated by name)."""
    try:
        import sounddevice as sd

        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception as exc:
        logger.warning("Failed to list physical microphones: %s", exc)
        return []

    raw: list[tuple[int, AudioDeviceInfo]] = []
    for idx, d in enumerate(devices):
        in_ch = int(d.get("max_input_channels", 0))
        if in_ch <= 0:
            continue
        name = str(d.get("name", "")).strip()
        low = name.lower()
        if any(skip in low for skip in _VIRTUAL_RECORDING_SKIP):
            continue
        api_idx = int(d.get("hostapi", 0))
        api_name = str(hostapis[api_idx].get("name", "")) if 0 <= api_idx < len(hostapis) else ""
        prio = _host_api_priority(api_name)
        if prio >= 3:
            continue
        short_api = "WASAPI" if "wasapi" in api_name.lower() else api_name
        raw.append(
            (
                prio,
                AudioDeviceInfo(
                    index=idx,
                    name=name,
                    host_api=short_api,
                    sample_rate=int(d.get("default_samplerate", 48000)),
                    channels=min(2, in_ch),
                    is_virtual=False,
                ),
            )
        )

    raw.sort(key=lambda pair: (pair[0], pair[1].index))
    seen_names: set[str] = set()
    result: list[AudioDeviceInfo] = []
    for _prio, info in raw:
        key = info.name.lower()
        if key in seen_names:
            continue
        seen_names.add(key)
        result.append(info)
    return result


def list_virtual_audio_outputs() -> list[AudioDeviceInfo]:
    """Enumerate installed virtual audio playback endpoints (e.g. VB-CABLE 'CABLE Input')."""
    try:
        import sounddevice as sd

        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception as exc:
        logger.warning("Failed to list virtual audio outputs: %s", exc)
        return []

    raw: list[tuple[int, AudioDeviceInfo]] = []
    for idx, d in enumerate(devices):
        out_ch = int(d.get("max_output_channels", 0))
        if out_ch <= 0:
            continue
        name = str(d.get("name", "")).strip()
        paired = _match_virtual_playback(name)
        if paired is None:
            continue
        api_idx = int(d.get("hostapi", 0))
        api_name = str(hostapis[api_idx].get("name", "")) if 0 <= api_idx < len(hostapis) else ""
        prio = _host_api_priority(api_name)
        if prio >= 3:
            continue
        short_api = "WASAPI" if "wasapi" in api_name.lower() else api_name
        raw.append(
            (
                prio,
                AudioDeviceInfo(
                    index=idx,
                    name=name,
                    host_api=short_api,
                    sample_rate=int(d.get("default_samplerate", 48000)),
                    channels=min(2, out_ch),
                    is_virtual=True,
                    paired_mic_name=paired,
                ),
            )
        )

    raw.sort(key=lambda pair: (pair[0], pair[1].index))
    seen_names: set[str] = set()
    result: list[AudioDeviceInfo] = []
    for _prio, info in raw:
        key = info.name.lower()
        if key in seen_names:
            continue
        seen_names.add(key)
        result.append(info)
    return result


def is_virtual_audio_driver_installed() -> bool:
    """Return True ONLY if a genuine virtual audio playback endpoint exists in Windows."""
    return len(list_virtual_audio_outputs()) > 0


def detect_feedback_loop(input_device_name: str, output_device_name: str) -> str | None:
    """Return an error reason if routing `input_device_name` -> `output_device_name` would cause a loop."""
    in_low = input_device_name.lower().strip()
    out_low = output_device_name.lower().strip()
    if not in_low or not out_low:
        return None
    if ("cable output" in in_low and "cable input" in out_low) or (
        "voicemeeter" in in_low and "voicemeeter" in out_low
    ):
        return (
            f"Feedback loop blocked: cannot route '{input_device_name}' into '{output_device_name}'. "
            "Select your physical microphone as input."
        )
    if "speakers" in out_low and ("microphone" in in_low or "mic" in in_low):
        return (
            f"Acoustic feedback blocked: '{output_device_name}' is a physical speaker, not a virtual audio cable. "
            "Install VB-CABLE (vb-audio.com/Cable) and select 'CABLE Input'."
        )
    return None


def _resample_int16(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size < 2:
        return samples
    new_len = max(1, int(round(samples.size * (dst_sr / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, samples.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
    out = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(np.round(out), -32767.0, 32767.0).astype(np.int16)


class VirtualMicOutput:
    """Streams enhanced mono int16 audio into a Windows virtual audio playback endpoint."""

    def __init__(self, max_buffered_chunks: int = 4) -> None:
        self._max_chunks = max(2, int(max_buffered_chunks))
        self._lock = threading.Lock()
        self._ring: collections.deque[np.ndarray] = collections.deque()
        self._partial = np.empty((0, 1), dtype=np.int16)

        self._stream = None
        self._active = False
        self._state: VirtualMicState = "off"
        self._device: AudioDeviceInfo | None = None
        self._sample_rate = 48000
        self._channels = 2
        self._chunks_sent = 0
        self._chunks_dropped = 0
        self._underruns = 0
        self._last_latency_ms = 0.0
        self._last_message = "Virtual Mic: OFF"
        self._last_error = ""

    @property
    def active(self) -> bool:
        return self._active

    @property
    def state(self) -> VirtualMicState:
        return self._state

    def status(self) -> VirtualMicStatus:
        return VirtualMicStatus(
            state=self._state,
            active=self._active,
            driver_available=is_virtual_audio_driver_installed(),
            output_device_name=self._device.name if self._device else "",
            external_mic_name=self._device.paired_mic_name if self._device else "",
            sample_rate=self._sample_rate,
            channels=self._channels,
            chunks_sent=self._chunks_sent,
            chunks_dropped=self._chunks_dropped,
            underruns=self._underruns,
            latency_ms=round(self._last_latency_ms, 2),
            message=self._last_message,
            error=self._last_error,
        )

    def start(
        self,
        output_device_name: str = "",
        sample_rate: int = 48000,
        input_device_name: str = "",
        *,
        stream_factory=None,
    ) -> tuple[bool, str]:
        """Open the selected Windows virtual audio playback endpoint (never fakes LIVE)."""
        self.stop()
        self._state = "starting"
        self._last_message = "Virtual Mic: STARTING"
        self._last_error = ""

        virtual_devices = list_virtual_audio_outputs()
        selected: AudioDeviceInfo | None = None
        if output_device_name.strip():
            low_req = output_device_name.strip().lower()
            for dev in virtual_devices:
                if low_req in dev.name.lower():
                    selected = dev
                    break
        elif virtual_devices:
            selected = virtual_devices[0]

        if selected is None:
            self._set_error(
                "No Windows virtual audio driver detected (e.g. VB-CABLE). "
                "Install free VB-CABLE from https://vb-audio.com/Cable/, restart GestureVoice, "
                "select 'CABLE Input' here, and select 'CABLE Output' in Discord/Zoom/Meet/Teams."
            )
            return False, self._last_error

        loop_err = detect_feedback_loop(input_device_name, selected.name)
        if loop_err:
            self._set_error(loop_err)
            return False, self._last_error

        target_sr = selected.sample_rate if selected.sample_rate > 0 else int(sample_rate)
        channels = max(1, min(2, selected.channels))
        blocksize = max(256, int(target_sr * 0.02))  # 20 ms low-latency playback callback

        self._device = selected
        self._sample_rate = target_sr
        self._channels = channels
        self._chunks_sent = 0
        self._chunks_dropped = 0
        self._underruns = 0
        self._last_latency_ms = 0.0
        with self._lock:
            self._ring.clear()
            self._partial = np.empty((0, channels), dtype=np.int16)

        def _audio_callback(outdata, frames, time_info, status_flags):
            out = np.zeros((frames, channels), dtype=np.int16)
            filled = 0
            with self._lock:
                while filled < frames:
                    if self._partial.shape[0] == 0:
                        if not self._ring:
                            self._underruns += 1
                            break
                        self._partial = self._ring.popleft()
                    take = min(frames - filled, self._partial.shape[0])
                    out[filled : filled + take] = self._partial[:take]
                    self._partial = self._partial[take:]
                    filled += take
            outdata[:] = out

        try:
            if stream_factory is not None:
                stream = stream_factory(selected, target_sr, channels, blocksize, _audio_callback)
            else:
                import sounddevice as sd

                stream = sd.OutputStream(
                    device=selected.index,
                    samplerate=target_sr,
                    channels=channels,
                    dtype="int16",
                    blocksize=blocksize,
                    latency="low",
                    callback=_audio_callback,
                )
                stream.start()
        except Exception as exc:
            self._set_error(f"Failed to open virtual playback device '{selected.name}': {exc}")
            return False, self._last_error

        self._stream = stream
        self._active = True
        self._state = "live"
        self._last_message = (
            f"Virtual Mic: LIVE -> {selected.name} ({target_sr // 1000} kHz) | "
            f"Select '{selected.paired_mic_name}' in Discord/Zoom/Meet/Teams"
        )
        return True, self._last_message

    def submit_mono_int16(self, mono_int16: np.ndarray, source_sr: int) -> bool:
        """Non-blocking bounded enqueue of enhanced mono int16 audio to the virtual playback stream."""
        if not self._active or mono_int16 is None or mono_int16.size == 0:
            return False

        t0 = time.perf_counter()
        try:
            pcm = _resample_int16(mono_int16.reshape(-1), int(source_sr), self._sample_rate)
            if self._channels == 2:
                framed = np.column_stack((pcm, pcm))
            else:
                framed = pcm.reshape(-1, 1)

            with self._lock:
                if len(self._ring) >= self._max_chunks:
                    self._ring.popleft()
                    self._chunks_dropped += 1
                self._ring.append(framed)
            self._chunks_sent += 1
            self._last_latency_ms = (time.perf_counter() - t0) * 1000.0
            return True
        except Exception as exc:
            self._set_error(f"Virtual Mic stream write error: {exc}")
            self._close_stream_only()
            return False

    def _set_error(self, message: str) -> None:
        self._active = False
        self._state = "error"
        self._last_error = message
        self._last_message = f"Virtual Mic: ERROR — {message}"
        logger.warning("VirtualMicOutput error: %s", message)

    def _close_stream_only(self) -> None:
        st = self._stream
        self._stream = None
        if st is not None:
            try:
                st.stop()
            except Exception:
                pass
            try:
                st.close()
            except Exception:
                pass
        with self._lock:
            self._ring.clear()
            self._partial = np.empty((0, self._channels), dtype=np.int16)

    def stop(self) -> None:
        """Stop playback stream cleanly and release audio device handles."""
        self._active = False
        self._close_stream_only()
        self._state = "off"
        self._last_error = ""
        self._last_message = "Virtual Mic: OFF"


class AudioOutputRouter:
    """Single-pass router: processes physical mic ONCE and routes independently to Internal + Virtual Mic."""

    def __init__(
        self,
        sample_rate: int = 48000,
        enhancement_config: AudioEnhancementConfig | None = None,
        internal_enhancement_enabled: bool = True,
    ) -> None:
        self._sr = max(8000, int(sample_rate))
        self._internal_enhancement_enabled = bool(internal_enhancement_enabled)
        self.enhancer = AudioEnhancementEngine(sample_rate=self._sr, config=enhancement_config)
        self.virtual_mic = VirtualMicOutput()

    @property
    def internal_enhancement_enabled(self) -> bool:
        return self._internal_enhancement_enabled

    def set_internal_enhancement_enabled(self, enabled: bool) -> None:
        self._internal_enhancement_enabled = bool(enabled)

    def update_enhancement_config(self, config: AudioEnhancementConfig) -> None:
        self.enhancer.update_config(config)

    def reset(self, sample_rate: int | None = None) -> None:
        if sample_rate is not None:
            self._sr = max(8000, int(sample_rate))
        self.enhancer.reset(sample_rate=self._sr)

    def route_chunk(self, raw_mono_int16: np.ndarray) -> tuple[np.ndarray, AudioEnhancementStats]:
        """Process raw mic chunk ONCE and route to Path A (Internal) and Path B (Virtual Mic).

        - If neither internal enhancement nor virtual mic is active: zero-overhead raw passthrough.
        - If only virtual mic is active (internal enhancement OFF): enhances ONCE for Virtual Mic,
          while returning raw audio to Internal Voice Commands (strict output independence!).
        - If both are active: enhances ONCE and delivers the exact same enhanced chunk to both.
        """
        need_internal = self._internal_enhancement_enabled and self.enhancer.config.enabled
        need_external = self.virtual_mic.active

        if not need_internal and not need_external:
            return raw_mono_int16, AudioEnhancementStats(
                enabled=False,
                backend_name=self.enhancer.backend_name,
                is_transient_only=False,
            )

        # Ensure enhancer runs even if internal toggle is off while external Virtual Mic needs enhancement
        if need_external and not self.enhancer.config.enabled:
            temp_cfg = AudioEnhancementConfig(
                enabled=True,
                noise_suppression=self.enhancer.config.noise_suppression,
                noise_suppression_strength=self.enhancer.config.noise_suppression_strength,
                keyboard_reduction=self.enhancer.config.keyboard_reduction,
                voice_clarity=self.enhancer.config.voice_clarity,
            )
            prev_cfg = self.enhancer.config
            self.enhancer.update_config(temp_cfg)
            clean_mono, stats = self.enhancer.process_chunk(raw_mono_int16)
            self.enhancer.update_config(prev_cfg)
        else:
            clean_mono, stats = self.enhancer.process_chunk(raw_mono_int16)

        # Path B: External Virtual Microphone
        if need_external:
            self.virtual_mic.submit_mono_int16(clean_mono, self._sr)

        # Path A: Internal Voice Commands / VAD / Speech Recognition
        if need_internal:
            return clean_mono, stats
        return raw_mono_int16, AudioEnhancementStats(
            enabled=False,
            backend_name=stats.backend_name,
            last_chunk_ms=stats.last_chunk_ms,
            avg_chunk_ms=stats.avg_chunk_ms,
            noise_floor_rms=stats.noise_floor_rms,
            keyboard_transients_suppressed=stats.keyboard_transients_suppressed,
            is_transient_only=False,
            error=stats.error,
        )

    def close(self) -> None:
        self.virtual_mic.stop()
