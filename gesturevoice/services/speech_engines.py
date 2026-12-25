"""Offline-first Speech Recognition Engine (Vosk Apache-2.0) + Official Opt-In Online Backup.

Design guarantees:
- Offline-first by default: Vosk (`vosk==0.3.45`, Apache-2.0) with bundled small English model
  (`vosk-model-small-en-us-0.15`, Apache-2.0) runs 100% locally on CPU (~50-150 ms) with zero network.
- Never forces unclear speech onto the nearest command: uses open-vocabulary Vosk word-level
  confidence + explicit unclear rejection ("I didn't catch that").
- Stricter confidence threshold for risky commands (closing windows, locking screen, typing text).
- Supports packaged `.exe` (`sys._MEIPASS`) and user-downloaded optional language models in
  `%APPDATA%\\GestureVoice\\models` with HTTPS, progress callbacks, SHA-256 verification, and cancel safety.
- Removes ALL use of SpeechRecognition's built-in Google API key. Optional online backup uses ONLY
  the official OpenAI Audio Transcriptions API (`whisper-1`) with the user's own API key stored in
  Windows Credential Manager, explicit privacy consent, and a short 4.5s timeout.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from gesturevoice.services.credential_store import ONLINE_SPEECH_CRED_TARGET, load_secret

logger = logging.getLogger(__name__)

ONLINE_BACKUP_PROVIDER = "OpenAI Whisper API"
_OPENAI_TRANSCRIBE_URL = "https://api.openai.com/v1/audio/transcriptions"


@dataclass(frozen=True)
class OfflineLanguageModelSpec:
    """Metadata for an Apache-2.0 offline Vosk language model."""

    language: str
    lang_code: str
    model_dir_name: str
    download_url: str
    approx_mb: int
    sha256: str = ""  # Filled for verified models; optional downloads verify when non-empty
    licence: str = "Apache-2.0"
    bundled: bool = False


OFFLINE_MODEL_CATALOG: dict[str, OfflineLanguageModelSpec] = {
    "English (US)": OfflineLanguageModelSpec(
        language="English (US)",
        lang_code="en",
        model_dir_name="vosk-model-small-en-us-0.15",
        download_url="https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        approx_mb=40,
        sha256="30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498",
        bundled=True,
    ),
    "English (UK)": OfflineLanguageModelSpec(
        language="English (UK)",
        lang_code="en",
        model_dir_name="vosk-model-small-en-us-0.15",
        download_url="https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        approx_mb=40,
        sha256="30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498",
        bundled=True,
    ),
    "English (India)": OfflineLanguageModelSpec(
        language="English (India)",
        lang_code="en",
        model_dir_name="vosk-model-small-en-in-0.4",
        download_url="https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip",
        approx_mb=36,
        bundled=False,
    ),
    "Spanish": OfflineLanguageModelSpec(
        language="Spanish",
        lang_code="es",
        model_dir_name="vosk-model-small-es-0.42",
        download_url="https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip",
        approx_mb=39,
        bundled=False,
    ),
    "German": OfflineLanguageModelSpec(
        language="German",
        lang_code="de",
        model_dir_name="vosk-model-small-de-0.15",
        download_url="https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip",
        approx_mb=45,
        bundled=False,
    ),
    "French": OfflineLanguageModelSpec(
        language="French",
        lang_code="fr",
        model_dir_name="vosk-model-small-fr-0.22",
        download_url="https://alphacephei.com/vosk/models/vosk-model-small-fr-0.22.zip",
        approx_mb=41,
        bundled=False,
    ),
}


def bundled_assets_dir() -> Path:
    """Locate `gesturevoice/assets` cleanly both from source and inside a PyInstaller `.exe`."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / "gesturevoice" / "assets"
        if candidate.is_dir():
            return candidate
        alt = Path(meipass) / "assets"
        if alt.is_dir():
            return alt
    return Path(__file__).resolve().parent.parent / "assets"


def user_models_dir() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home())
    return Path(appdata) / "GestureVoice" / "models"


def is_valid_vosk_model_dir(model_dir: Path) -> bool:
    """Return True only if `model_dir` contains the essential Vosk acoustic/graph/conf files."""
    if not model_dir.is_dir():
        return False
    has_conf = (model_dir / "conf").is_dir()
    has_am = (model_dir / "am").is_dir()
    has_graph = (model_dir / "graph").is_dir()
    return has_conf and has_am and has_graph


def resolve_offline_model_path(language: str, extra_roots: list[Path] | None = None) -> Path | None:
    """Find a valid installed Vosk model directory for `language` (bundled or %APPDATA%), else None."""
    spec = OFFLINE_MODEL_CATALOG.get(language)
    if spec is None:
        return None
    roots = [bundled_assets_dir(), user_models_dir()]
    if extra_roots:
        roots = list(extra_roots) + roots
    for root in roots:
        cand = root / spec.model_dir_name
        if is_valid_vosk_model_dir(cand):
            return cand
    return None


def is_language_available_offline(language: str, extra_roots: list[Path] | None = None) -> bool:
    return resolve_offline_model_path(language, extra_roots=extra_roots) is not None


def download_language_model(
    language: str,
    *,
    target_root: Path | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout_s: float = 20.0,
) -> tuple[bool, str, Path | None]:
    """Download an optional offline Vosk model over HTTPS with progress, SHA-256 check, and cancel safety."""
    spec = OFFLINE_MODEL_CATALOG.get(language)
    if spec is None:
        return False, f"No offline model available for language '{language}'.", None
    if not spec.download_url.lower().startswith("https://"):
        return False, "Refusing non-HTTPS model download URL.", None

    dest_root = target_root or user_models_dir()
    dest_root.mkdir(parents=True, exist_ok=True)
    final_dir = dest_root / spec.model_dir_name
    tmp_zip = dest_root / f".{spec.model_dir_name}.download.zip"
    tmp_extract = dest_root / f".{spec.model_dir_name}.extracting"

    try:
        req = urllib.request.Request(spec.download_url, headers={"User-Agent": "GestureVoice/1.0"})
        hasher = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp_zip.open("wb") as fout:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return False, "Model download cancelled.", None
                    block = resp.read(65536)
                    if not block:
                        break
                    fout.write(block)
                    hasher.update(block)
                    downloaded += len(block)
                    if progress_cb is not None:
                        progress_cb(downloaded, total)

        digest = hasher.hexdigest().lower()
        if spec.sha256 and digest != spec.sha256.lower():
            return False, "Downloaded model file failed SHA-256 checksum verification (corrupted download).", None

        if tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)
        tmp_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            # Guard against zip-slip path traversal
            for member in zf.infolist():
                member_path = (tmp_extract / member.filename).resolve()
                if not str(member_path).startswith(str(tmp_extract.resolve())):
                    return False, "Model archive contains an unsafe file path.", None
            zf.extractall(tmp_extract)

        extracted_model = tmp_extract / spec.model_dir_name
        if not is_valid_vosk_model_dir(extracted_model):
            return False, "Downloaded model archive is damaged or incomplete.", None

        if final_dir.exists():
            shutil.rmtree(final_dir, ignore_errors=True)
        shutil.move(str(extracted_model), str(final_dir))
        return True, f"Offline voice model ready for {language}.", final_dir
    except zipfile.BadZipFile:
        return False, "Downloaded model archive is corrupted (invalid ZIP).", None
    except Exception as exc:
        logger.warning("Offline model download failed for %s: %s", language, exc)
        return False, f"Model download failed: {exc}", None
    finally:
        for p in (tmp_zip, tmp_extract):
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
            elif p.is_dir():
                shutil.rmtree(p, ignore_errors=True)


@dataclass
class SpeechResult:
    """Normalized recognition output from offline or optional online backup engine."""

    text: str = ""
    confidence: float = 0.0
    min_word_conf: float = 0.0
    words: list[tuple[str, float]] = field(default_factory=list)
    is_unclear: bool = True
    backend: str = "Offline (Vosk)"
    latency_ms: float = 0.0
    error: str = ""


_RISKY_CMD_RE = re.compile(
    r"^(?:close\s+(?:this\s+)?(?:window|app|tab)|lock\s+(?:my\s+)?(?:screen|computer|pc)|(?:type|write|dictate)\s+.+)$",
    flags=re.IGNORECASE,
)


def is_risky_command(text: str) -> bool:
    """True for high-impact actions that require stricter speech recognition confidence."""
    t = (text or "").strip().lower()
    if not t:
        return False
    return bool(_RISKY_CMD_RE.match(t))


def is_stop_command(text: str) -> bool:
    t = (text or "").strip().lower()
    return t in ("stop", "stop it", "stop now", "stop operation", "cancel")


class VoskOfflineRecognizer:
    """Local 100%-offline Vosk speech recogniser with word-level confidence and unclear rejection."""

    def __init__(self, language: str = "English (US)", model_path: Path | None = None) -> None:
        self._language = language
        self._explicit_path = model_path
        self._model = None
        self._model_dir: Path | None = None
        self._loading = False
        self._ready = False
        self._error = ""
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._ready and self._model is not None

    @property
    def loading(self) -> bool:
        return self._loading

    @property
    def error(self) -> str:
        return self._error

    @property
    def language(self) -> str:
        return self._language

    @property
    def model_dir(self) -> Path | None:
        return self._model_dir

    def load(self, language: str | None = None, model_path: Path | None = None) -> tuple[bool, str]:
        """Load the Vosk model once (call from background thread, never UI/camera thread)."""
        with self._lock:
            if language is not None:
                self._language = language
            if model_path is not None:
                self._explicit_path = model_path

            target = self._explicit_path or resolve_offline_model_path(self._language)
            if target is None or not is_valid_vosk_model_dir(target):
                self._model = None
                self._model_dir = None
                self._ready = False
                self._loading = False
                spec = OFFLINE_MODEL_CATALOG.get(self._language)
                if spec and not spec.bundled:
                    self._error = (
                        f"Offline voice model for {self._language} is not downloaded yet. "
                        "Download it in Settings or switch to English (US)."
                    )
                else:
                    self._error = (
                        f"Offline voice model for {self._language} is missing or damaged. "
                        "Re-download or restore the model in Settings."
                    )
                return False, self._error

            if self._ready and self._model is not None and self._model_dir == target:
                return True, f"Offline voice model ready ({self._language})"

            self._loading = True
            self._ready = False
            self._error = ""
            try:
                from vosk import Model, SetLogLevel

                SetLogLevel(-1)
                self._model = Model(str(target))
                self._model_dir = target
                self._ready = True
                self._error = ""
                return True, f"Offline voice model ready ({self._language})"
            except Exception as exc:
                logger.warning("Failed to load Vosk model at %s: %s", target, exc)
                self._model = None
                self._model_dir = None
                self._ready = False
                self._error = f"Offline voice model failed to load (missing or damaged): {exc}"
                return False, self._error
            finally:
                self._loading = False

    def recognize_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> SpeechResult:
        """Transcribe 16 kHz mono int16 PCM offline; rejects silence/noise/unclear speech cleanly."""
        t0 = time.perf_counter()
        if not pcm_bytes:
            return SpeechResult(is_unclear=True, backend="Offline (Vosk)")
        with self._lock:
            model = self._model
        if model is None:
            return SpeechResult(
                is_unclear=True,
                backend="Offline (Vosk)",
                error=self._error or "Offline voice model not loaded.",
            )

        try:
            from vosk import KaldiRecognizer

            rec = KaldiRecognizer(model, float(sample_rate))
            rec.SetWords(True)
            rec.AcceptWaveform(pcm_bytes)
            raw = json.loads(rec.FinalResult() or "{}")
        except Exception as exc:
            logger.warning("Vosk recognition error: %s", exc)
            return SpeechResult(
                is_unclear=True,
                backend="Offline (Vosk)",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"Offline recognition error: {exc}",
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        text = str(raw.get("text", "")).strip()
        word_items = raw.get("result") or []
        words: list[tuple[str, float]] = []
        for item in word_items:
            w = str(item.get("word", "")).strip()
            c = float(item.get("conf", 0.0))
            if w and w != "[unk]":
                words.append((w, c))

        if not text or not words:
            return SpeechResult(text="", confidence=0.0, is_unclear=True, backend="Offline (Vosk)", latency_ms=dt_ms)

        mean_conf = sum(c for _, c in words) / len(words)
        min_conf = min(c for _, c in words)

        # Reject garbled/unclear speech cleanly rather than guessing or forcing a command
        if is_stop_command(text):
            unclear = mean_conf < 0.50
        elif is_risky_command(text):
            unclear = (mean_conf < 0.78) or (min_conf < 0.58)
        else:
            unclear = (mean_conf < 0.55) or (min_conf < 0.30)

        return SpeechResult(
            text=text,
            confidence=round(mean_conf, 3),
            min_word_conf=round(min_conf, 3),
            words=words,
            is_unclear=unclear,
            backend="Offline (Vosk)",
            latency_ms=round(dt_ms, 2),
        )

    def close(self) -> None:
        with self._lock:
            self._model = None
            self._model_dir = None
            self._ready = False


def _pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class OpenAIWhisperOnlineBackup:
    """Official opt-in online backup using the user's own OpenAI API key from Windows Credential Manager."""

    provider_name = ONLINE_BACKUP_PROVIDER

    def __init__(
        self,
        *,
        timeout_s: float = 4.5,
        cred_loader: Callable[[], str] | None = None,
    ) -> None:
        self._timeout_s = max(1.0, float(timeout_s))
        self._cred_loader = cred_loader or (lambda: load_secret(ONLINE_SPEECH_CRED_TARGET))

    def has_credentials(self) -> bool:
        return bool(self._cred_loader().strip())

    def transcribe(
        self,
        pcm_bytes: bytes,
        *,
        language: str = "English (US)",
        user_consented: bool = False,
        sample_rate: int = 16000,
    ) -> SpeechResult:
        """Send audio ONLY when user_consented=True AND user credentials exist; never uses any built-in key."""
        t0 = time.perf_counter()
        if not user_consented:
            return SpeechResult(
                is_unclear=True,
                backend=self.provider_name,
                error="Online backup requires explicit user privacy consent.",
            )
        api_key = self._cred_loader().strip()
        if not api_key:
            return SpeechResult(
                is_unclear=True,
                backend=self.provider_name,
                error="Online backup API key is not saved in Windows Credential Manager.",
            )
        if not pcm_bytes:
            return SpeechResult(is_unclear=True, backend=self.provider_name)

        spec = OFFLINE_MODEL_CATALOG.get(language)
        lang_code = spec.lang_code if spec else "en"
        wav_bytes = _pcm_to_wav_bytes(pcm_bytes, sample_rate)

        boundary = f"----GestureVoiceBoundary{uuid.uuid4().hex}"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{lang_code}\r\n".encode("utf-8"),
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="command.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8")
            + wav_bytes
            + b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(parts)

        req = urllib.request.Request(
            _OPENAI_TRANSCRIBE_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except TimeoutError:
            return SpeechResult(
                is_unclear=True,
                backend=self.provider_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error="Online backup timed out.",
            )
        except urllib.error.URLError as exc:
            return SpeechResult(
                is_unclear=True,
                backend=self.provider_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"Online backup unreachable: {exc.reason}",
            )
        except Exception as exc:
            return SpeechResult(
                is_unclear=True,
                backend=self.provider_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"Online backup failed: {exc}",
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        text = str(payload.get("text", "")).strip()
        if not text:
            return SpeechResult(is_unclear=True, backend=self.provider_name, latency_ms=dt_ms)
        return SpeechResult(
            text=text,
            confidence=0.88,
            min_word_conf=0.88,
            is_unclear=False,
            backend=self.provider_name,
            latency_ms=round(dt_ms, 2),
        )
