"""Single shared truthful status source, real telemetry sampler, safe self-check, and PII-free export.

Design rules:
- One shared source (`evaluate_unified_status`) powers the Top Bar, Sidebar, Mini HUD,
  Dashboard, and Help & Diagnostics so they NEVER disagree.
- Five clear states: `Starting`, `OK`, `Off`, `Warning`, `Error`.
- `Starting` turns into `Error` only after ~10 seconds or upon a real failure.
- `Off` is neutral grey (normal), never a warning or error.
- `Voice` can NEVER be `OK` if `Microphone` is unavailable or starting.
- All reported metrics (CPU %, RAM MB, Threads, Handles, Tracking FPS, Cursor Delay) are
  genuinely measured; before the first real measurement they report `Measuring...`.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Literal

from gesturevoice import __version__
from gesturevoice.services.app_runtime import _PrivacyRedactFilter, run_first_run_checks
from gesturevoice.services.speech_engines import is_language_available_offline
from gesturevoice.services.virtual_camera import is_obs_virtualcam_installed

HealthLevel = Literal["Starting", "OK", "Off", "Warning", "Error"]

DARK_CAMERA_MESSAGE = "Camera image is too dark. Open the lens cover or turn on a light."
STARTUP_GRACE_SECONDS = 10.0

_USERNAME_PATTERNS = [
    re.compile(r"(?i)([A-Z]:\\Users\\)[^\\/\s]+"),
    re.compile(r"(?i)(/home/|/Users/)[^/\s]+"),
]

_HARD_CAM_FAILURE_TOKENS = (
    "unavailable",
    "in use",
    "could not",
    "failed",
    "error",
    "disconnected",
    "not found",
    "reconnecting",
)
_HARD_MIC_FAILURE_TOKENS = (
    "no microphone",
    "unavailable",
    "error",
    "failed",
    "stalled",
    "reconnecting",
    "disconnected",
)


def sanitize_text_no_pii(text: str) -> str:
    """Remove usernames, PC hostname, API keys, speech transcripts, and typed text."""
    if not text:
        return ""
    rec = logging.LogRecord("sanitize", logging.INFO, "", 0, text, (), None)
    _PrivacyRedactFilter().filter(rec)
    out = rec.getMessage()
    for pat in _USERNAME_PATTERNS:
        out = pat.sub(r"\1<USER>", out)
    try:
        user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
        if len(user) >= 3:
            out = re.sub(rf"\b{re.escape(user)}\b", "<USER>", out, flags=re.IGNORECASE)
        host = platform.node() or ""
        if len(host) >= 3:
            out = re.sub(rf"\b{re.escape(host)}\b", "<PC>", out, flags=re.IGNORECASE)
    except Exception:
        pass
    return out


@dataclass
class ComponentHealth:
    name: str
    level: HealthLevel
    detail: str
    fix_tip: str = ""
    action_label: str = ""
    action_target: str = ""  # "settings_camera" | "settings_mic" | "settings_voice" | "retry_hand_tracker" | "dashboard" | "camera_studio"


@dataclass
class UnifiedStatus:
    """Single source of truth consumed by Top Bar, Sidebar, Mini HUD, Dashboard & Help/Diagnostics."""

    components: list[ComponentHealth] = field(default_factory=list)
    top_bar_text: str = "Starting..."
    top_bar_level: HealthLevel = "Starting"
    sidebar_vision_text: str = "Starting..."
    sidebar_voice_text: str = "Starting..."
    has_real_problem: bool = False
    problem_count: int = 0
    problem_summary: str = ""

    def component(self, name: str) -> ComponentHealth | None:
        for c in self.components:
            if c.name == name:
                return c
        return None


@dataclass
class HealthProblem:
    timestamp: str
    component: str
    severity: Literal["Warning", "Error"]
    summary: str
    fix_tip: str
    action_label: str = ""
    action_target: str = ""


@dataclass
class ProcessMetrics:
    rss_mb: float = 0.0
    cpu_pct: float | None = None  # None before first real delta -> UI displays "Measuring..."
    thread_count: int = 0
    handle_count: int = 0


@dataclass
class SystemHealthSnapshot:
    unified: UnifiedStatus = field(default_factory=UnifiedStatus)
    components: list[ComponentHealth] = field(default_factory=list)
    metrics: ProcessMetrics = field(default_factory=ProcessMetrics)
    tracking_fps: float | None = None      # None before first real FPS measurement -> "Measuring..."
    cursor_delay_ms: float | None = None   # None before first real frame -> "Measuring..."
    recent_problems: list[HealthProblem] = field(default_factory=list)
    checked_at: str = ""


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


class ProcessResourceSampler:
    """Measures real process RAM, CPU %, thread count, and Windows handle count."""

    def __init__(self) -> None:
        self._is_windows = platform.system() == "Windows"
        self._last_wall: float | None = None
        self._last_cpu_s: float | None = None
        self._ncpu = max(1, os.cpu_count() or 1)
        self._hproc = None
        if self._is_windows:
            try:
                k32 = ctypes.windll.kernel32
                psapi = ctypes.windll.psapi
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                psapi.GetProcessMemoryInfo.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                    ctypes.c_ulong,
                ]
                psapi.GetProcessMemoryInfo.restype = ctypes.c_int
                k32.GetProcessHandleCount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
                k32.GetProcessHandleCount.restype = ctypes.c_int
                k32.GetProcessTimes.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_FILETIME),
                    ctypes.POINTER(_FILETIME),
                    ctypes.POINTER(_FILETIME),
                    ctypes.POINTER(_FILETIME),
                ]
                k32.GetProcessTimes.restype = ctypes.c_int
                self._hproc = k32.GetCurrentProcess()
            except Exception:
                self._hproc = None

    def sample(self) -> ProcessMetrics:
        threads = threading.active_count()
        rss_mb = 0.0
        handles = 0
        cpu_s = time.process_time()

        if self._is_windows and self._hproc is not None:
            try:
                k32 = ctypes.windll.kernel32
                psapi = ctypes.windll.psapi
                mc = _PROCESS_MEMORY_COUNTERS()
                mc.cb = ctypes.sizeof(mc)
                if psapi.GetProcessMemoryInfo(self._hproc, ctypes.byref(mc), mc.cb):
                    rss_mb = mc.WorkingSetSize / (1024.0 * 1024.0)
                h_cnt = ctypes.c_ulong(0)
                if k32.GetProcessHandleCount(self._hproc, ctypes.byref(h_cnt)):
                    handles = int(h_cnt.value)
                ct, et, kt, ut = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
                if k32.GetProcessTimes(self._hproc, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
                    k_ticks = (kt.dwHighDateTime << 32) | kt.dwLowDateTime
                    u_ticks = (ut.dwHighDateTime << 32) | ut.dwLowDateTime
                    cpu_s = (k_ticks + u_ticks) * 1e-7
            except Exception:
                pass

        now = time.perf_counter()
        cpu_pct: float | None = None
        if self._last_wall is not None and self._last_cpu_s is not None:
            wall_dt = max(1e-3, now - self._last_wall)
            cpu_pct = round(max(0.0, min(100.0, 100.0 * (cpu_s - self._last_cpu_s) / wall_dt / self._ncpu)), 1)
        self._last_wall = now
        self._last_cpu_s = cpu_s

        return ProcessMetrics(
            rss_mb=round(rss_mb, 1),
            cpu_pct=cpu_pct,
            thread_count=threads,
            handle_count=handles,
        )


def _explain_problem(logger_name: str, message: str) -> tuple[str, str, str, str, str]:
    """Translate a technical log message into `(component, summary, fix_tip, action_label, action_target)`."""
    low = f"{logger_name} {message}".lower()
    clean = sanitize_text_no_pii(message)

    if "camera" in low or "webcam" in low:
        return (
            "Camera",
            clean or "Webcam could not be opened.",
            "Check Camera Device Index in Settings (usually 0) and set Discord/Zoom/Teams to 'OBS Virtual Camera'.",
            "Open Camera Settings",
            "settings_camera",
        )
    if "virtual_cam" in low or "virtual camera" in low or "obs" in low:
        return (
            "Virtual Camera",
            clean or "Virtual Camera output had an issue.",
            "Ensure OBS Virtual Camera driver is installed and OBS Studio's own Virtual Camera is stopped.",
            "Open Dashboard",
            "dashboard",
        )
    if "virtual_mic" in low or "vb-cable" in low or "cable" in low:
        return (
            "Microphone",
            clean or "Virtual Microphone driver is not ready.",
            "Install VB-CABLE (vb-audio.com/Cable/), restart GestureVoice, and select 'CABLE Input' in Settings.",
            "Open Mic Settings",
            "settings_mic",
        )
    if "vosk" in low or "voice model" in low or "speech_engine" in low:
        return (
            "Voice",
            clean or "Offline voice model failed to load.",
            "Open Speech Recognition in Settings to download or repair the offline English voice model.",
            "Open Voice Settings",
            "settings_voice",
        )
    if "speech_output" in low or "tts" in low or "speech helper" in low:
        return (
            "Voice",
            clean or "Spoken voice reply helper timed out and restarted safely.",
            "Check your Windows default speaker device; spoken replies recover automatically.",
            "Open Voice Settings",
            "settings_voice",
        )
    if "hotkey" in low:
        return (
            "Voice",
            clean or "Global shortcut could not be registered.",
            "Another app is using that shortcut. Pick a different hotkey in Settings.",
            "Open Voice Settings",
            "settings_voice",
        )
    if "hand" in low or "gesture" in low or "uipi" in low:
        return (
            "Hand Tracking",
            clean or "Hand tracking encountered an issue.",
            "Check that hand_landmarker.task is valid, use good lighting, and click Try again.",
            "Try again",
            "retry_hand_tracker",
        )
    if "background" in low or "segmenter" in low:
        return (
            "Camera",
            clean or "AI background segmentation reported an issue.",
            "Verify selfie_segmenter_256x256.tflite exists or switch to Original Background in Camera Studio.",
            "Open Camera Studio",
            "camera_studio",
        )
    return (
        "System",
        clean or "An unexpected warning occurred.",
        "Click Run Check to re-verify hardware and models.",
        "",
        "",
    )


class RecentProblemStore(logging.Handler):
    """Captures recent WARNING/ERROR log records in plain English (PII-free)."""

    def __init__(self, maxlen: int = 20) -> None:
        super().__init__(level=logging.WARNING)
        self._items: deque[HealthProblem] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.addFilter(_PrivacyRedactFilter())

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            comp, summary, fix, act_lbl, act_tgt = _explain_problem(record.name, msg)
            sev: Literal["Warning", "Error"] = "Error" if record.levelno >= logging.ERROR else "Warning"
            stamp = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
            prob = HealthProblem(
                timestamp=stamp,
                component=comp,
                severity=sev,
                summary=summary[:220],
                fix_tip=fix,
                action_label=act_lbl,
                action_target=act_tgt,
            )
            with self._lock:
                if self._items and self._items[0].summary == prob.summary and self._items[0].component == prob.component:
                    self._items[0] = prob
                else:
                    self._items.appendleft(prob)
        except Exception:
            pass

    def recent(self, limit: int = 12) -> list[HealthProblem]:
        with self._lock:
            return list(self._items)[:limit]

    def record_direct(
        self,
        component: str,
        severity: Literal["Warning", "Error"],
        summary: str,
        fix_tip: str,
        action_label: str = "",
        action_target: str = "",
    ) -> None:
        prob = HealthProblem(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            component=component,
            severity=severity,
            summary=sanitize_text_no_pii(summary)[:220],
            fix_tip=fix_tip,
            action_label=action_label,
            action_target=action_target,
        )
        with self._lock:
            self._items.appendleft(prob)


_GLOBAL_PROBLEM_STORE: RecentProblemStore | None = None


def get_problem_store() -> RecentProblemStore:
    """Return the singleton root-logger problem store (attaches once cleanly)."""
    global _GLOBAL_PROBLEM_STORE
    if _GLOBAL_PROBLEM_STORE is None:
        _GLOBAL_PROBLEM_STORE = RecentProblemStore(maxlen=25)
        root = logging.getLogger()
        if _GLOBAL_PROBLEM_STORE not in root.handlers:
            root.addHandler(_GLOBAL_PROBLEM_STORE)
    return _GLOBAL_PROBLEM_STORE


def evaluate_unified_status(
    controller,
    *,
    now_ts: float | None = None,
    camera_worker=None,
    voice_worker=None,
) -> UnifiedStatus:
    """ONE shared source of truth for Top Bar, Sidebar, Mini HUD, Dashboard, and Help & Diagnostics."""
    now = time.perf_counter() if now_ts is None else float(now_ts)
    items: list[ComponentHealth] = []

    # --- 1. Camera ---
    cam_text = sanitize_text_no_pii(getattr(controller, "_camera_status_text", "") or "")
    cam_low = cam_text.lower()
    cam_elapsed = now - float(getattr(controller, "_camera_started_ts", now))
    if not controller.camera_enabled:
        cam_comp = ComponentHealth("Camera", "Off", "Camera is turned off.", "", "Open Dashboard", "dashboard")
    elif controller.camera_live:
        if getattr(controller, "camera_too_dark", False):
            cam_comp = ComponentHealth(
                "Camera",
                "Warning",
                DARK_CAMERA_MESSAGE,
                DARK_CAMERA_MESSAGE,
                "Open Camera Settings",
                "settings_camera",
            )
        else:
            cam_comp = ComponentHealth("Camera", "OK", cam_text or f"Camera #{controller.settings.camera_index} live")
    else:
        hard_fail = any(tok in cam_low for tok in _HARD_CAM_FAILURE_TOKENS)
        if hard_fail or cam_elapsed >= STARTUP_GRACE_SECONDS:
            detail = cam_text if hard_fail else f"Camera #{controller.settings.camera_index} did not start within {int(STARTUP_GRACE_SECONDS)}s."
            cam_comp = ComponentHealth(
                "Camera",
                "Error",
                detail,
                f"Check Camera Device Index in Settings (currently #{controller.settings.camera_index}, usually 0) "
                "and make sure Discord/Zoom/Teams use 'OBS Virtual Camera'.",
                "Open Camera Settings",
                "settings_camera",
            )
        else:
            cam_comp = ComponentHealth("Camera", "Starting", cam_text or "Starting camera...")
    items.append(cam_comp)

    # --- 2. Microphone ---
    mic_text = sanitize_text_no_pii(getattr(controller, "voice_status_text", "") or "")
    mic_low = mic_text.lower()
    mic_elapsed = now - float(getattr(controller, "_voice_started_ts", now))
    if not controller.voice_enabled:
        mic_comp = ComponentHealth("Microphone", "Off", "Microphone is muted.")
    elif controller.voice_live:
        mic_comp = ComponentHealth("Microphone", "OK", mic_text or "Microphone live")
    else:
        hard_mic_fail = any(tok in mic_low for tok in _HARD_MIC_FAILURE_TOKENS)
        if hard_mic_fail or mic_elapsed >= STARTUP_GRACE_SECONDS:
            detail = mic_text if hard_mic_fail else "Microphone did not connect within 10s."
            mic_comp = ComponentHealth(
                "Microphone",
                "Error",
                detail,
                "Check the selected microphone in Settings and Windows Privacy → Microphone permissions.",
                "Open Mic Settings",
                "settings_mic",
            )
        else:
            mic_comp = ComponentHealth("Microphone", "Starting", "Starting microphone...")
    items.append(mic_comp)

    # --- 3. Hand Tracking ---
    eng_name = controller.vision_engine_name or "Starting..."
    is_fallback = bool(getattr(controller, "hand_tracker_fallback", False))
    ht_err = sanitize_text_no_pii(getattr(controller, "hand_tracker_error", "") or "")
    if not controller.camera_enabled:
        hand_comp = ComponentHealth("Hand Tracking", "Off", "Off while camera is turned off.")
    elif not controller.gesture_enabled:
        hand_comp = ComponentHealth("Hand Tracking", "Off", "Hand gestures are turned off.")
    elif controller.gesture_paused:
        hand_comp = ComponentHealth("Hand Tracking", "Off", f"Paused ({eng_name}). Hold Open Palm or click Resume.")
    elif eng_name == "Starting..." and cam_comp.level == "Starting":
        hand_comp = ComponentHealth("Hand Tracking", "Starting", "Starting hand tracking...")
    elif cam_comp.level == "Error":
        hand_comp = ComponentHealth(
            "Hand Tracking",
            "Error",
            "Waiting for a working camera.",
            "Fix the camera connection first so hand tracking can receive video.",
            "Open Camera Settings",
            "settings_camera",
        )
    elif is_fallback or "opencv" in eng_name.lower():
        reason = ht_err or "MediaPipe hand model did not load; running OpenCV fallback."
        hand_comp = ComponentHealth(
            "Hand Tracking",
            "Warning",
            f"Using {eng_name} — {reason}",
            "Make sure gesturevoice/assets/hand_landmarker.task is present and click Try again.",
            "Try again",
            "retry_hand_tracker",
        )
    elif eng_name == "Starting...":
        hand_comp = ComponentHealth("Hand Tracking", "Starting", "Starting MediaPipe 21-pt AI...")
    else:
        hand_comp = ComponentHealth("Hand Tracking", "OK", f"Active ({eng_name})")
    items.append(hand_comp)

    # --- 4. Voice (strictly linked to Microphone health!) ---
    lang = controller.settings.voice_language
    offline_ok = is_language_available_offline(lang)
    if not controller.voice_enabled:
        voice_comp = ComponentHealth("Voice", "Off", "Voice commands are muted.")
    elif not offline_ok:
        voice_comp = ComponentHealth(
            "Voice",
            "Error",
            f"Offline voice model is missing for {lang}.",
            "Open Voice Settings to download the offline model or switch to English (US).",
            "Open Voice Settings",
            "settings_voice",
        )
    elif mic_comp.level == "Error":
        voice_comp = ComponentHealth(
            "Voice",
            "Error",
            "Unavailable — microphone is not working.",
            "Fix the microphone connection in Settings before using voice commands.",
            "Open Mic Settings",
            "settings_mic",
        )
    elif mic_comp.level == "Starting" or controller.voice_state_key == "loading":
        voice_comp = ComponentHealth("Voice", "Starting", "Starting voice engine...")
    elif not controller._ptt_hotkey_ok and controller.settings.voice_activation_mode == "push_to_talk":
        voice_comp = ComponentHealth(
            "Voice",
            "Warning",
            sanitize_text_no_pii(controller.ptt_hotkey_message or "Push-to-Talk hotkey is in use by another app."),
            "Choose a different Push-to-Talk hotkey in Voice Settings or use the on-screen Hold to Speak button.",
            "Open Voice Settings",
            "settings_voice",
        )
    else:
        voice_comp = ComponentHealth(
            "Voice",
            "OK",
            f"{controller.voice_state_label} · {controller.voice_engine_indicator}",
        )
    items.append(voice_comp)

    # --- 5. Virtual Camera (Off is normal grey, NOT a warning!) ---
    vstat = controller.virtual_cam_status
    if vstat.state == "live" and vstat.active:
        vcam_comp = ComponentHealth(
            "Virtual Camera",
            "OK",
            f"LIVE ({vstat.width}×{vstat.height} @ {vstat.actual_fps:.0f} FPS)",
        )
    elif vstat.state == "starting":
        vcam_comp = ComponentHealth("Virtual Camera", "Starting", "Starting OBS Virtual Camera...")
    elif vstat.state == "error":
        vcam_comp = ComponentHealth(
            "Virtual Camera",
            "Error",
            sanitize_text_no_pii(vstat.error or vstat.message),
            "Stop OBS Studio's own Virtual Camera if running, then click Start Virtual Camera again.",
            "Open Dashboard",
            "dashboard",
        )
    elif vstat.backend_available or is_obs_virtualcam_installed():
        vcam_comp = ComponentHealth("Virtual Camera", "Off", "Off (driver ready when you need Zoom/Teams/Discord).")
    else:
        vcam_comp = ComponentHealth(
            "Virtual Camera",
            "Off",
            "Off (install free OBS Studio if you want to stream to Zoom/Teams/Discord).",
        )
    items.append(vcam_comp)

    # --- Real problem count (ONLY Warning/Error; Off & Starting are NOT problems) ---
    problems = [c for c in items if c.level in ("Error", "Warning")]
    errors = [c for c in items if c.level == "Error"]
    has_problem = len(problems) > 0
    problem_summary = f"{len(problems)} issue(s): " + ", ".join(f"{c.name} ({c.level})" for c in problems[:3]) if problems else ""

    # --- Single shared Top Bar summary (NEVER contradicts Camera/Mic/Hand/Voice states!) ---
    if errors:
        top_level: HealthLevel = "Error"
        if cam_comp.level == "Error" and mic_comp.level == "Error":
            top_text = "● Camera & Mic Unavailable"
        elif cam_comp.level == "Error":
            top_text = "● Camera Unavailable"
        elif mic_comp.level == "Error":
            top_text = "● Microphone Unavailable"
        else:
            top_text = f"● {errors[0].name} Error"
    elif cam_comp.level == "Starting" or mic_comp.level == "Starting" or hand_comp.level == "Starting" or voice_comp.level == "Starting":
        top_level = "Starting"
        top_text = "● Starting..."
    elif problems:
        top_level = "Warning"
        if cam_comp.level == "Warning":
            top_text = "● Camera Too Dark"
        elif hand_comp.level == "Warning":
            top_text = "● Hand Tracking Fallback"
        else:
            top_text = f"● {problems[0].name} Warning"
    elif cam_comp.level == "OK" and hand_comp.level == "OK" and voice_comp.level == "OK":
        top_level = "OK"
        top_text = "● Camera + Voice Ready"
    elif hand_comp.level == "Off" and controller.gesture_paused and voice_comp.level == "OK":
        top_level = "Off"
        top_text = "● Gestures Paused • Voice Ready"
    elif voice_comp.level == "OK":
        top_level = "OK"
        top_text = "● Voice Ready"
    elif cam_comp.level == "OK" and hand_comp.level == "OK":
        top_level = "OK"
        top_text = "● Camera Ready"
    else:
        top_level = "Off"
        top_text = "● Standby (Off)"

    # --- Single shared Sidebar labels ---
    if cam_comp.level == "Starting":
        sb_vision = "Starting..."
    elif cam_comp.level == "Off":
        sb_vision = "Off"
    elif cam_comp.level == "Error":
        sb_vision = "Camera Error"
    elif hand_comp.level == "Starting":
        sb_vision = "Starting..."
    elif hand_comp.level == "Off":
        sb_vision = f"Paused ({eng_name})" if controller.gesture_paused else "Off"
    else:
        sb_vision = eng_name

    if voice_comp.level == "Off":
        sb_voice = "Muted (Off)"
    elif voice_comp.level == "Starting":
        sb_voice = "Starting..."
    elif voice_comp.level == "Error":
        sb_voice = "Mic Error" if mic_comp.level == "Error" else "Model Error"
    else:
        sb_voice = "Offline + Backup" if controller.voice_online_armed else "Offline (Local PC)"

    return UnifiedStatus(
        components=items,
        top_bar_text=top_text,
        top_bar_level=top_level,
        sidebar_vision_text=sb_vision,
        sidebar_voice_text=sb_voice,
        has_real_problem=has_problem,
        problem_count=len(problems),
        problem_summary=problem_summary,
    )


def evaluate_live_components(controller, camera_worker=None, voice_worker=None) -> list[ComponentHealth]:
    """Backward-compatible wrapper returning the unified component list."""
    return evaluate_unified_status(controller, camera_worker=camera_worker, voice_worker=voice_worker).components


def collect_health_snapshot(
    controller,
    sampler: ProcessResourceSampler,
    camera_worker=None,
    voice_worker=None,
    problem_store: RecentProblemStore | None = None,
) -> SystemHealthSnapshot:
    """Collect real live health metrics and statuses without touching OS mouse/keyboard input."""
    store = problem_store or get_problem_store()
    unified = evaluate_unified_status(controller, camera_worker=camera_worker, voice_worker=voice_worker)
    metrics = sampler.sample()
    fps: float | None = None
    delay_ms: float | None = None
    if camera_worker is not None and controller.camera_live:
        raw_fps = float(getattr(camera_worker, "tracking_fps", 0.0) or 0.0)
        raw_delay = float(getattr(camera_worker, "avg_cursor_delay_ms", 0.0) or 0.0)
        if raw_fps > 0.0:
            fps = round(raw_fps, 1)
        if raw_delay > 0.0:
            delay_ms = round(raw_delay, 1)
    return SystemHealthSnapshot(
        unified=unified,
        components=unified.components,
        metrics=metrics,
        tracking_fps=fps,
        cursor_delay_ms=delay_ms,
        recent_problems=store.recent(12),
        checked_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def run_safe_self_check(
    controller,
    sampler: ProcessResourceSampler,
    *,
    camera_worker=None,
    voice_worker=None,
    probe_camera_fn: Callable[[int], bool] | None = None,
    probe_mic_fn: Callable[[], bool] | None = None,
    problem_store: RecentProblemStore | None = None,
) -> SystemHealthSnapshot:
    """Run a non-intrusive hardware & AI model health check. NEVER moves the real mouse or sends keys."""
    store = problem_store or get_problem_store()
    eff_cam_probe = probe_camera_fn
    if eff_cam_probe is None and controller.camera_live:
        eff_cam_probe = lambda _idx: True
    eff_mic_probe = probe_mic_fn
    if eff_mic_probe is None and controller.voice_live:
        eff_mic_probe = lambda: True

    readiness = run_first_run_checks(
        camera_index=controller.settings.camera_index,
        probe_camera_fn=eff_cam_probe,
        probe_mic_fn=eff_mic_probe,
    )
    for item in readiness:
        if not item.ok:
            tgt = "settings_camera" if "camera" in item.name.lower() else (
                "settings_mic" if "micro" in item.name.lower() else (
                    "retry_hand_tracker" if "hand" in item.name.lower() else "settings_voice"
                )
            )
            lbl = "Try again" if tgt == "retry_hand_tracker" else "Open Settings"
            store.record_direct(item.name, "Error", item.detail, item.fix_tip, action_label=lbl, action_target=tgt)

    return collect_health_snapshot(
        controller,
        sampler,
        camera_worker=camera_worker,
        voice_worker=voice_worker,
        problem_store=store,
    )


def format_sanitized_export_report(snapshot: SystemHealthSnapshot) -> str:
    """Format a plain-text System Health report containing ZERO personal data."""
    lines = [
        f"GestureVoice System Health Report (v{__version__})",
        f"Generated: {snapshot.checked_at}",
        f"OS: {platform.system()} {platform.release()} ({platform.machine()})",
        f"Python: {platform.python_version()} | Logical CPUs: {os.cpu_count() or 1}",
        "Privacy Note: No speech transcripts, typed text, API keys, usernames, or file paths are included.",
        "",
        "=== Component Status ===",
    ]
    for c in snapshot.components:
        lines.append(f"- {c.name}: [{c.level}] {sanitize_text_no_pii(c.detail)}")
        if c.fix_tip:
            lines.append(f"    How to fix: {sanitize_text_no_pii(c.fix_tip)}")

    m = snapshot.metrics
    fps_s = f"{snapshot.tracking_fps:.1f} FPS" if snapshot.tracking_fps is not None else "Measuring..."
    delay_s = f"{snapshot.cursor_delay_ms:.1f} ms" if snapshot.cursor_delay_ms is not None else "Measuring..."
    cpu_s = f"{m.cpu_pct:.1f}%" if m.cpu_pct is not None else "Measuring..."
    lines.extend(
        [
            "",
            "=== Live Measured Performance ===",
            f"- Hand Tracking FPS: {fps_s}",
            f"- Average Cursor Delay: {delay_s}",
            f"- Process CPU: {cpu_s}",
            f"- Process Memory (RAM): {m.rss_mb:.1f} MB",
            f"- Threads: {m.thread_count} | OS Handles: {m.handle_count}",
            "",
            "=== Recent Problems ===",
        ]
    )
    if not snapshot.recent_problems:
        lines.append("- None recorded.")
    else:
        for p in snapshot.recent_problems:
            lines.append(f"- [{p.timestamp}] [{p.severity}] {p.component}: {sanitize_text_no_pii(p.summary)}")
            lines.append(f"    How to fix: {sanitize_text_no_pii(p.fix_tip)}")

    return sanitize_text_no_pii("\n".join(lines)) + "\n"
