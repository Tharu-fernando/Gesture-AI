"""Central reactive state, multimodal fusion coordinator, and Qt signal bus for GestureVoice."""

from __future__ import annotations

import logging
import re
import threading
import time

from PySide6.QtCore import QObject, QTimer, Signal

logger = logging.getLogger(__name__)

from gesturevoice.models import (
    INTENT_VOICE_MAPPINGS,
    ActivityEvent,
    AppSettings,
    CommandMapping,
    default_mappings,
)
from gesturevoice.services.ai_answer import (
    AIAnswerError,
    active_ai_provider,
    ask_ai,
    load_saved_deepseek_key,
    load_saved_key,
    save_deepseek_key,
    save_key,
)
from gesturevoice.services.auto_framing_engine import AutoFramingStatus
from gesturevoice.services.background_engine import BackgroundStatus
from gesturevoice.services.gesture_engine import HandTrackingResult
from gesturevoice.services.invisibility_engine import InvisibilityStatus
from gesturevoice.services.smart_assistant import (
    AssistantPlan,
    YouTubeResolution,
    answer_question_free,
    plan_with_ai,
    resolve_youtube_target,
)
from gesturevoice.services.credential_store import (
    ONLINE_SPEECH_CRED_TARGET,
    delete_secret,
    has_secret,
    save_secret,
)
from gesturevoice.services.settings_store import (
    load_mappings,
    load_settings_with_meta,
    save_mappings,
    save_settings,
)
from gesturevoice.services.speech_engines import ONLINE_BACKUP_PROVIDER
from gesturevoice.services.speech_output import SpeechOutput
from gesturevoice.services.system_executor import SystemExecutor, UIPI_BLOCKED_MESSAGE
from gesturevoice.services.virtual_camera import VirtualCamStatus, is_obs_virtualcam_installed
from gesturevoice.services.virtual_microphone import VirtualMicStatus, is_virtual_audio_driver_installed
from gesturevoice.services.voice_intents import (
    SITE_SEARCH,
    WEBSITES,
    VoiceIntent,
    catch_all_search,
    grammar_phrases,
    is_filler,
    looks_like_question,
    parse_open_app,
    parse_voice_intent,
)

_INTENT_TO_MAPPING = {
    "search": "v_web_search",
    "open_site": "v_open_website",
    "browser": "v_browser_nav",
    "edit": "v_edit_cmds",
    "ai_ask": "v_ask_ai",
    "youtube_smart": "v_youtube_smart",
    "youtube_channel": "v_youtube_smart",
    "youtube_play": "v_youtube_smart",
    "open_folder": "v_system_smart",
    "system": "v_system_smart",
    "type_text": "v_system_smart",
    "question": "v_smart_qa",
}


class AppController(QObject):
    """Coordinates live Camera/Gesture AI, Microphone/Voice AI, OS Execution, Dashboard & HUD."""

    # Modality & lifecycle signals
    camera_enabled_changed = Signal(bool)
    camera_status_changed = Signal(str, bool)          # (status_text, is_live)
    hand_tracker_status_changed = Signal(str, bool, str)  # (engine_name, is_fallback, error_reason)
    hand_tracker_retry_requested = Signal()            # triggers CameraWorker MediaPipe reload
    unified_status_changed = Signal()                  # single shared status update for topbar/sidebar/HUD/diagnostics
    voice_status_changed = Signal(str, bool)           # (status_text, is_live)
    voice_listening_state_changed = Signal(str, str)   # (state_key, display_label)
    voice_engine_indicator_changed = Signal(str, bool) # (honest_engine_text, is_online_armed)
    offline_model_reload_requested = Signal(str)       # (language_name)
    ptt_hotkey_status_changed = Signal(bool, str)      # (registered_ok, status_or_error)
    gesture_enabled_changed = Signal(bool)
    gesture_paused_changed = Signal(bool)
    voice_enabled_changed = Signal(bool)
    os_control_enabled_changed = Signal(bool)
    draw_mode_changed = Signal(bool)                   # True while Paint Draw Mode gestures are active
    invisibility_changed = Signal(bool)                # True while Option A invisibility cloak is active
    invisibility_status_changed = Signal(object)       # InvisibilityStatus per frame
    background_capture_requested = Signal(float)       # countdown seconds for empty-room capture
    background_config_requested = Signal(dict)         # AI Background Replacement config -> CameraWorker
    background_status_changed = Signal(object)         # BackgroundStatus from camera thread
    auto_framing_config_requested = Signal(dict)       # AI Auto Framing config -> CameraWorker
    auto_framing_status_changed = Signal(object)       # AutoFramingStatus from camera thread
    virtual_cam_requested = Signal(bool)               # True -> start OBS Virtual Camera output
    virtual_cam_status_changed = Signal(bool, str)     # (active, message)
    virtual_cam_telemetry_changed = Signal(object)     # VirtualCamStatus (state/fps/res/error)
    virtual_mic_status_changed = Signal(object)        # VirtualMicStatus (state/device/error)
    stream_popout_requested = Signal()                 # open clean HUD-free stream pop-out window

    # Live AI detection & execution signals
    hand_tracked = Signal(object)                      # HandTrackingResult
    gesture_detected = Signal(str, str, float)         # (gesture_id, label, confidence)
    gesture_action_executed = Signal(str, str)         # (gesture_id, action_summary) — ONLY after real action!
    voice_command_detected = Signal(str, str, float)   # (transcript, action, confidence)
    system_stopped = Signal()
    hud_state_changed = Signal()                       # Emitted when HUD live state changes
    uipi_warning_changed = Signal(str)                 # Non-empty when foreground app is elevated (UIPI)
    screenshot_flash = Signal()
    ai_answer_ready = Signal(int, str, str, bool)              # (request_id, question, answer, ok)
    youtube_resolved = Signal(int, str, object, float, str)    # (request_id, spoken, YouTubeResolution, conf, backend)
    smart_plan_ready = Signal(int, str, object, float, str)    # (request_id, spoken, AssistantPlan, conf, backend)

    # Data & configuration signals
    activity_logged = Signal(object)                   # ActivityEvent
    mappings_changed = Signal()
    settings_changed = Signal(object)                  # AppSettings
    hud_mode_requested = Signal(bool)                  # True -> mini HUD, False -> main dashboard

    def __init__(self, parent: QObject | None = None, settings_path=None) -> None:
        super().__init__(parent)
        self._settings_path = settings_path
        self.settings, self._migrated_from_google = load_settings_with_meta(self._settings_path)
        if self._migrated_from_google:
            save_settings(self.settings, self._settings_path)
        self.mappings: list[CommandMapping] = load_mappings(self._settings_path)
        self.events: list[ActivityEvent] = []
        self.executor = SystemExecutor()
        self.speech = SpeechOutput(rate=self.settings.speech_rate)
        self._ai_key: str = load_saved_key()
        self._deepseek_key: str = load_saved_deepseek_key()
        self._ai_request_id: int = 0
        self.ai_answer_ready.connect(self._on_ai_answer)
        self.youtube_resolved.connect(self._on_youtube_resolved)
        self.smart_plan_ready.connect(self._on_smart_plan_ready)

        self._camera_enabled: bool = True
        self._camera_live: bool = False
        self._voice_live: bool = False
        self._gesture_enabled: bool = True
        self._gesture_paused: bool = False
        self._voice_enabled: bool = True
        self._os_control_enabled: bool = True          # Real OS mouse/scroll/apps/screenshot execution
        self._speech_active: bool = False
        self._gesture_busy: bool = False
        self._gesture_busy_until: float = 0.0
        self._last_voice_dedup: tuple[str, float] = ("", 0.0)
        self._invisible: bool = False
        self._has_clean_bg: bool = False
        self._bg_status: BackgroundStatus = BackgroundStatus()
        self._af_status: AutoFramingStatus = AutoFramingStatus()
        self._virtual_cam_active: bool = False
        self._virtual_cam_status: VirtualCamStatus = VirtualCamStatus(
            backend_available=is_obs_virtualcam_installed()
        )
        self._virtual_mic_status: VirtualMicStatus = VirtualMicStatus(
            driver_available=is_virtual_audio_driver_installed()
        )

        self._last_gesture: str = "Idle"
        self._hand_present: bool = False
        self._hud_live_action: str = ""
        self._hud_live_action_ts: float = 0.0
        self._uipi_warning: str = ""
        self._camera_status_text: str = "Starting..."
        self._voice_status_text: str = "Starting..."
        self._camera_started_ts: float = time.perf_counter()
        self._voice_started_ts: float = time.perf_counter()
        self._camera_too_dark: bool = False
        self._voice_state_key, self._voice_state_label = self._compute_idle_voice_state()
        self._voice_engine_indicator, self._voice_online_armed = self._compute_voice_engine_indicator()
        self._last_voice: str = self._voice_state_label
        self._ptt_hotkey_ok: bool = True
        self._ptt_hotkey_message: str = ""
        self._command_count: int = 0
        self._vision_engine_name: str = "Starting..."
        self._hand_tracker_fallback: bool = False
        self._hand_tracker_error: str = ""

        # Rate-limit continuous cursor log spam while still executing every frame smoothly
        self._last_move_log_ts: float = 0.0
        self._last_scroll_log_ts: float = 0.0
        self._last_draw_log_ts: float = 0.0

        # Draw Mode: on when Settings say "Always on", or "Auto" while MS Paint is the active window
        self._draw_mode_active: bool = False
        self._draw_timer = QTimer(self)
        self._draw_timer.setInterval(400)
        self._draw_timer.timeout.connect(self._refresh_draw_mode)
        self._draw_timer.start()

    # --- Properties ---

    @property
    def camera_enabled(self) -> bool:
        return self._camera_enabled

    @property
    def camera_live(self) -> bool:
        return self._camera_live

    @property
    def voice_live(self) -> bool:
        return self._voice_live

    @property
    def gesture_enabled(self) -> bool:
        return self._gesture_enabled

    @property
    def gesture_paused(self) -> bool:
        return self._gesture_paused

    @property
    def voice_enabled(self) -> bool:
        return self._voice_enabled

    @property
    def os_control_enabled(self) -> bool:
        return self._os_control_enabled

    @property
    def draw_mode_active(self) -> bool:
        return self._draw_mode_active

    @property
    def vision_engine_name(self) -> str:
        return self._vision_engine_name

    @property
    def hand_tracker_fallback(self) -> bool:
        return self._hand_tracker_fallback

    @property
    def hand_tracker_error(self) -> str:
        return self._hand_tracker_error

    @property
    def camera_too_dark(self) -> bool:
        return self._camera_too_dark

    @property
    def voice_status_text(self) -> str:
        return self._voice_status_text

    def request_hand_tracker_retry(self) -> None:
        """Ask the camera worker to reload MediaPipe HandLandmarker."""
        self._vision_engine_name = "Starting..."
        self._hand_tracker_error = ""
        self.hand_tracker_retry_requested.emit()
        self.unified_status_changed.emit()

    def update_hand_tracker_status(self, engine_name: str, is_fallback: bool, error_msg: str = "") -> None:
        self._vision_engine_name = engine_name or "Starting..."
        self._hand_tracker_fallback = bool(is_fallback)
        self._hand_tracker_error = (error_msg or "").strip()
        self.hand_tracker_status_changed.emit(self._vision_engine_name, self._hand_tracker_fallback, self._hand_tracker_error)
        self.unified_status_changed.emit()

    @property
    def last_gesture(self) -> str:
        return self._last_gesture

    @property
    def last_voice(self) -> str:
        return self._last_voice

    @property
    def voice_state_key(self) -> str:
        return self._voice_state_key

    @property
    def voice_state_label(self) -> str:
        return self._voice_state_label

    @property
    def ptt_hotkey_message(self) -> str:
        return self._ptt_hotkey_message

    @property
    def voice_engine_indicator(self) -> str:
        return self._voice_engine_indicator

    @property
    def voice_online_armed(self) -> bool:
        return self._voice_online_armed

    @property
    def needs_offline_migration_notice(self) -> bool:
        return bool(self._migrated_from_google and not self.settings.offline_migration_notice_shown)

    def mark_offline_migration_notice_shown(self) -> None:
        self._migrated_from_google = False
        self.settings.offline_migration_notice_shown = True
        save_settings(self.settings, self._settings_path)

    @property
    def online_speech_key_saved(self) -> bool:
        return has_secret(ONLINE_SPEECH_CRED_TARGET)

    def set_online_speech_key(self, api_key: str) -> bool:
        cleaned = (api_key or "").strip()
        if cleaned:
            ok = save_secret(ONLINE_SPEECH_CRED_TARGET, cleaned)
            if not ok:
                return False
        else:
            delete_secret(ONLINE_SPEECH_CRED_TARGET)
            if self.settings.voice_engine_mode == "offline_then_online_backup":
                self.settings.voice_engine_mode = "offline_private"
                save_settings(self.settings, self._settings_path)
        self._voice_engine_indicator, self._voice_online_armed = self._compute_voice_engine_indicator()
        self.voice_engine_indicator_changed.emit(self._voice_engine_indicator, self._voice_online_armed)
        self.settings_changed.emit(self.settings)
        return True

    def _compute_voice_engine_indicator(self) -> tuple[str, bool]:
        if (
            self.settings.voice_engine_mode == "offline_then_online_backup"
            and self.settings.online_backup_consented
            and self.online_speech_key_saved
        ):
            provider = self.settings.online_backup_provider or ONLINE_BACKUP_PROVIDER
            return f"Online - audio is sent to {provider}", True
        return "Offline - audio stays on this PC", False

    def update_voice_engine_indicator(self, text: str, is_online: bool) -> None:
        self._voice_engine_indicator = text
        self._voice_online_armed = bool(is_online)
        self.voice_engine_indicator_changed.emit(text, bool(is_online))

    def notify_offline_model_downloaded(self, language: str) -> None:
        self.offline_model_reload_requested.emit(language)
        self.log_event(
            ActivityEvent.create(
                modality="voice",
                trigger="Offline Voice Model",
                action=f"Downloaded and verified offline speech model for {language}",
                confidence=1.0,
                status="executed",
            )
        )

    def _compute_idle_voice_state(self) -> tuple[str, str]:
        if not self._voice_enabled:
            return "muted", "Muted"
        mode = self.settings.voice_activation_mode
        if mode == "push_to_talk":
            return "ptt_idle", f"Hold {self.settings.ptt_hotkey} to speak"
        if mode == "wake_word":
            return "wake_waiting", "Waiting for wake word"
        return "listening", "Listening"

    def update_voice_listening_state(self, state_key: str, label: str) -> None:
        self._voice_state_key = state_key
        self._voice_state_label = label
        self.voice_listening_state_changed.emit(state_key, label)

    def handle_ptt_hotkey_status(self, ok: bool, message: str) -> None:
        self._ptt_hotkey_ok = bool(ok)
        self._ptt_hotkey_message = message
        self.ptt_hotkey_status_changed.emit(bool(ok), message)
        if not ok and message:
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger="Push-to-Talk Hotkey",
                    action=message,
                    confidence=1.0,
                    status="paused",
                )
            )

    @property
    def command_count(self) -> int:
        return self._command_count

    # --- State mutations ---

    def set_camera_enabled(self, enabled: bool) -> None:
        if self._camera_enabled == enabled:
            return
        self._camera_enabled = enabled
        if enabled:
            self._camera_started_ts = time.perf_counter()
            self._camera_status_text = "Starting..."
        else:
            self._camera_too_dark = False
        self.camera_enabled_changed.emit(enabled)
        self.unified_status_changed.emit()
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="Camera Toggle",
                action="Webcam feed started" if enabled else "Webcam feed stopped",
                confidence=1.0,
                status="info",
            )
        )

    def update_camera_status(self, text: str, is_live: bool) -> None:
        self._camera_status_text = text
        self._camera_live = is_live
        if not is_live:
            low = (text or "").lower()
            if "connecting" in low or "starting" in low:
                self._camera_started_ts = time.perf_counter()
            self._hand_present = False
            self._camera_too_dark = False
            self._hud_live_action = ""
            # Safety: immediately release any held mouse button if camera disconnects or turns off
            self.executor.release_all_mouse_buttons()
        self.camera_status_changed.emit(text, is_live)
        self.hud_state_changed.emit()
        self.unified_status_changed.emit()

    @property
    def uipi_warning(self) -> str:
        return self._uipi_warning

    @property
    def hud_state_label(self) -> str:
        """Truthful single-source HUD state matching unified system status."""
        if not self._camera_enabled:
            return "Camera lost"
        if not self._camera_live:
            from gesturevoice.services.health_monitor import evaluate_unified_status

            cam_comp = evaluate_unified_status(self).component("Camera")
            if cam_comp is not None and cam_comp.level == "Starting":
                return "Starting..."
            return "Camera lost"
        if not self._gesture_enabled or self._gesture_paused:
            return "Paused"
        if not self._os_control_enabled:
            return "Preview"
        if self._uipi_warning:
            return self._uipi_warning
        if self.executor.dragging or self.executor.pen_down:
            return "Drag"
        if self._camera_too_dark and not self._hand_present:
            return "Too dark"
        if not self._hand_present:
            return "No hand"
        now = time.perf_counter()
        if self._hud_live_action and (now - self._hud_live_action_ts) < 0.45:
            return self._hud_live_action
        return "Ready"

    def update_voice_status(self, text: str, is_live: bool) -> None:
        self._voice_status_text = text
        self._voice_live = is_live
        if not is_live:
            low = (text or "").lower()
            if "starting" in low or "connecting" in low:
                self._voice_started_ts = time.perf_counter()
        self.voice_status_changed.emit(text, is_live)
        self.unified_status_changed.emit()

    def set_speech_active(self, active: bool) -> None:
        self._speech_active = active

    def _refresh_draw_mode(self) -> None:
        mode = self.settings.draw_mode.lower()
        if mode.startswith("always"):
            active = True
        elif mode.startswith("off"):
            active = False
        else:
            active = self.executor.is_paint_foreground()
        if active == self._draw_mode_active:
            return
        self._draw_mode_active = active
        if not active:
            self.executor.pen_release()
        self.draw_mode_changed.emit(active)
        self.log_event(
            ActivityEvent.create(
                modality="gesture",
                trigger="Draw Mode",
                action="Draw Mode ON — pinch & hold to draw, 3 fingers = undo" if active else "Draw Mode OFF",
                confidence=1.0,
                status="info",
            )
        )

    def set_os_control_enabled(self, enabled: bool) -> None:
        if self._os_control_enabled == enabled:
            return
        self._os_control_enabled = enabled
        self.os_control_enabled_changed.emit(enabled)
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="OS Control Mode",
                action="LIVE system control enabled" if enabled else "Safe Preview mode (OS actions simulated)",
                confidence=1.0,
                status="executed" if enabled else "paused",
            )
        )

    def set_gesture_enabled(self, enabled: bool) -> None:
        if self._gesture_enabled == enabled:
            return
        self._gesture_enabled = enabled
        if not enabled:
            self.executor.release_all_mouse_buttons()
            self._last_gesture = "Disabled"
        elif self._gesture_paused:
            self._last_gesture = "Paused"
        else:
            self._last_gesture = "Ready"
        self.gesture_enabled_changed.emit(enabled)
        self.log_event(
            ActivityEvent.create(
                modality="gesture",
                trigger="Gesture Engine",
                action="Hand recognition enabled" if enabled else "Hand recognition disabled",
                confidence=1.0,
                status="info" if enabled else "paused",
            )
        )

    def set_gesture_paused(self, paused: bool, source: str = "UI") -> None:
        if self._gesture_paused == paused:
            return
        self._gesture_paused = paused
        if paused:
            self.executor.release_all_mouse_buttons()
        self._last_gesture = "Paused (Open Palm)" if paused else "Resumed"
        self.gesture_paused_changed.emit(paused)
        self.log_event(
            ActivityEvent.create(
                modality="gesture",
                trigger=source,
                action="Gesture control paused" if paused else "Gesture control resumed",
                confidence=0.98,
                status="paused" if paused else "executed",
            )
        )

    def set_voice_enabled(self, enabled: bool) -> None:
        if self._voice_enabled == enabled:
            return
        self._voice_enabled = enabled
        key, lbl = self._compute_idle_voice_state()
        self._last_voice = lbl
        self.update_voice_listening_state(key, lbl)
        self.voice_enabled_changed.emit(enabled)
        self.log_event(
            ActivityEvent.create(
                modality="voice",
                trigger="Voice Engine",
                action="Microphone listening active" if enabled else "Microphone muted",
                confidence=1.0,
                status="info" if enabled else "paused",
            )
        )

    # --- Option A Empty-Room Invisibility Controls ---

    @property
    def invisible(self) -> bool:
        return self._invisible

    @property
    def has_clean_background(self) -> bool:
        return self._has_clean_bg

    @property
    def virtual_cam_active(self) -> bool:
        return self._virtual_cam_active

    @property
    def background_status(self) -> BackgroundStatus:
        return self._bg_status

    @property
    def auto_framing_status(self) -> AutoFramingStatus:
        return self._af_status

    def configure_auto_framing(self, **kwargs) -> None:
        """Update and persist AI Auto Framing settings (strictly OFF by default until user enables)."""
        if "enabled" in kwargs:
            self.settings.af_enabled = bool(kwargs["enabled"])
        if "mode" in kwargs:
            m = str(kwargs["mode"])
            if m in ("manual", "smart", "single", "group"):
                self.settings.af_mode = m
                if m == "manual":
                    self.settings.af_enabled = False
                elif "enabled" not in kwargs:
                    self.settings.af_enabled = True
        if "face_centering" in kwargs:
            self.settings.af_face_centering = bool(kwargs["face_centering"])
        if "max_zoom" in kwargs:
            self.settings.af_max_zoom = max(1.0, min(2.2, float(kwargs["max_zoom"])))
        if kwargs.get("reset"):
            self.settings.af_enabled = False
            self.settings.af_mode = "manual"
        save_settings(self.settings, self._settings_path)

        self.auto_framing_config_requested.emit(dict(kwargs))
        summary = ", ".join(f"{k}={v}" for k, v in kwargs.items())
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="AI Auto Framing",
                action=f"Updated Auto Framing ({summary})",
                confidence=1.0,
                status="executed",
            )
        )

    def saved_auto_framing_config(self) -> dict:
        """Return persisted Auto Framing config to restore on camera/app start."""
        s = self.settings
        return {
            "enabled": bool(s.af_enabled),
            "mode": s.af_mode if s.af_enabled else "manual",
            "face_centering": bool(s.af_face_centering),
            "max_zoom": max(1.0, min(2.2, float(s.af_max_zoom))),
        }

    def handle_auto_framing_status(self, status: AutoFramingStatus) -> None:
        self._af_status = status
        self.auto_framing_status_changed.emit(status)

    def set_background_effect(
        self,
        mode: str,
        blur_strength: str = "medium",
        source_path: str = "",
        remove_bg_color: tuple[int, int, int] | None = None,
    ) -> None:
        """Apply an AI Background Replacement mode (automatically disables Invisibility Cloak to avoid conflicts)."""
        if mode != "none" and self._invisible:
            self.set_invisible(False, source="AI Background Studio")
        self.settings.bg_mode = mode
        if mode == "blur":
            self.settings.bg_blur_strength = blur_strength
            self.settings.bg_source_path = ""
        elif mode in ("image", "video"):
            self.settings.bg_source_path = str(source_path)
        elif mode == "remove":
            self.settings.bg_source_path = ""
            if remove_bg_color is not None and len(remove_bg_color) == 3:
                self.settings.bg_remove_r = int(remove_bg_color[0])
                self.settings.bg_remove_g = int(remove_bg_color[1])
                self.settings.bg_remove_b = int(remove_bg_color[2])
        else:
            self.settings.bg_source_path = ""
        save_settings(self.settings)

        self.background_config_requested.emit(
            {
                "action": "set_mode",
                "mode": mode,
                "blur_strength": blur_strength,
                "source_path": source_path,
                "remove_bg_color": remove_bg_color,
            }
        )
        label = {
            "none": "Reset to original webcam background",
            "blur": f"Applied AI Background Blur ({blur_strength})",
            "image": f"Applied Custom Image Background ({source_path})",
            "video": f"Applied Custom Video Background ({source_path})",
            "remove": "Applied AI Background Removal",
        }.get(mode, f"Background mode: {mode}")
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="AI Background Studio",
                action=label,
                confidence=1.0,
                status="executed",
            )
        )

    def set_background_natural_match(
        self,
        enabled: bool | None = None,
        strength_pct: int | None = None,
        *,
        persist: bool = True,
    ) -> None:
        """Toggle or tune Natural Match (optionally without persisting for temporary Before/After preview)."""
        eff_enabled = self.settings.bg_natural_match if enabled is None else bool(enabled)
        eff_pct = self.settings.bg_natural_match_strength if strength_pct is None else max(0, min(100, int(strength_pct)))
        if persist:
            self.settings.bg_natural_match = eff_enabled
            self.settings.bg_natural_match_strength = eff_pct
            save_settings(self.settings)
        self.background_config_requested.emit(
            {
                "action": "set_relight",
                "enabled": eff_enabled,
                "strength": eff_pct / 100.0,
            }
        )

    def set_background_advanced(
        self,
        *,
        match_soften: bool | None = None,
        match_noise: bool | None = None,
        edge_refine: bool | None = None,
        decontaminate: bool | None = None,
        auto_quality_scaling: bool | None = None,
    ) -> None:
        """Update and persist Advanced background quality options."""
        if match_soften is not None:
            self.settings.bg_match_soften = bool(match_soften)
        if match_noise is not None:
            self.settings.bg_match_noise = bool(match_noise)
        if edge_refine is not None:
            self.settings.bg_edge_refine = bool(edge_refine)
        if decontaminate is not None:
            self.settings.bg_decontaminate = bool(decontaminate)
        if auto_quality_scaling is not None:
            self.settings.bg_auto_quality = bool(auto_quality_scaling)
        save_settings(self.settings)
        self.background_config_requested.emit(
            {
                "action": "set_advanced",
                "match_soften": self.settings.bg_match_soften,
                "match_noise": self.settings.bg_match_noise,
                "edge_refine": self.settings.bg_edge_refine,
                "decontaminate": self.settings.bg_decontaminate,
                "auto_quality_scaling": self.settings.bg_auto_quality,
            }
        )

    def saved_background_configs(self) -> list[dict]:
        """Return ordered config commands to restore all persisted background settings on camera/app start."""
        s = self.settings
        cmds: list[dict] = [
            {
                "action": "set_advanced",
                "match_soften": s.bg_match_soften,
                "match_noise": s.bg_match_noise,
                "edge_refine": s.bg_edge_refine,
                "decontaminate": s.bg_decontaminate,
                "auto_quality_scaling": s.bg_auto_quality,
            },
            {
                "action": "set_relight",
                "enabled": s.bg_natural_match,
                "strength": max(0, min(100, int(s.bg_natural_match_strength))) / 100.0,
            },
        ]
        if s.bg_mode in ("blur", "image", "video", "remove"):
            if s.bg_mode in ("image", "video") and not s.bg_source_path:
                return cmds
            cmds.append(
                {
                    "action": "set_mode",
                    "mode": s.bg_mode,
                    "blur_strength": s.bg_blur_strength,
                    "source_path": s.bg_source_path,
                    "remove_bg_color": (s.bg_remove_r, s.bg_remove_g, s.bg_remove_b),
                }
            )
        return cmds

    def set_background_video_paused(self, paused: bool) -> None:
        self.background_config_requested.emit({"action": "video_pause", "paused": bool(paused)})

    def toggle_background_video_pause(self) -> None:
        self.background_config_requested.emit({"action": "video_toggle_pause"})

    def reset_background_effect(self) -> None:
        self.settings.bg_mode = "none"
        self.settings.bg_source_path = ""
        save_settings(self.settings)
        self.background_config_requested.emit({"action": "reset"})
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="AI Background Studio",
                action="Reset to original webcam background",
                confidence=1.0,
                status="info",
            )
        )

    def handle_background_status(self, status: BackgroundStatus) -> None:
        prev_err = self._bg_status.error
        self._bg_status = status
        self.background_status_changed.emit(status)
        if status.error and status.error != prev_err:
            self.log_event(
                ActivityEvent.create(
                    modality="system",
                    trigger="AI Background Studio",
                    action=status.error,
                    confidence=1.0,
                    status="paused",
                )
            )

    def set_virtual_cam_enabled(self, enabled: bool) -> None:
        if enabled:
            st = VirtualCamStatus(
                state="starting",
                active=False,
                backend_available=is_obs_virtualcam_installed(),
                message="Virtual Cam: STARTING",
            )
            self._virtual_cam_status = st
            self.virtual_cam_telemetry_changed.emit(st)
        self.virtual_cam_requested.emit(bool(enabled))

    @property
    def virtual_cam_status(self) -> VirtualCamStatus:
        return self._virtual_cam_status

    @property
    def virtual_mic_status(self) -> VirtualMicStatus:
        return self._virtual_mic_status

    def handle_virtual_mic_status(self, status: VirtualMicStatus) -> None:
        self._virtual_mic_status = status
        self.virtual_mic_status_changed.emit(status)
        if status.state in ("live", "error"):
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger="Virtual Microphone",
                    action=status.message,
                    confidence=1.0,
                    status="executed" if status.active else "paused",
                )
            )

    def handle_virtual_cam_telemetry(self, status: VirtualCamStatus) -> None:
        self._virtual_cam_status = status
        self._virtual_cam_active = status.active
        self.virtual_cam_telemetry_changed.emit(status)

    def handle_virtual_cam_status(self, active: bool, message: str) -> None:
        was = self._virtual_cam_active
        self._virtual_cam_active = active
        self.virtual_cam_status_changed.emit(active, message)
        if active != was or (not active and "already in use" in message.lower()):
            self.log_event(
                ActivityEvent.create(
                    modality="system",
                    trigger="Virtual Camera",
                    action=message,
                    confidence=1.0,
                    status="executed" if active else "info",
                )
            )

    def open_stream_popout(self) -> None:
        self.stream_popout_requested.emit()
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="Stream Pop-Out",
                action="Opened clean HUD-free Stream Pop-Out window for Discord / OBS",
                confidence=1.0,
                status="info",
            )
        )

    def request_background_capture(self, countdown_s: float = 3.0) -> None:
        """Start a 3-second countdown to snapshot the empty room background."""
        self.background_capture_requested.emit(countdown_s)
        self._speak_feedback("Step out of the camera for three seconds to capture your empty room.")
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="Capture Background",
                action=f"Step aside — capturing clean empty-room background in {int(countdown_s)}s...",
                confidence=1.0,
                status="info",
            )
        )

    def set_invisible(self, enabled: bool, source: str = "UI") -> None:
        enabled = bool(enabled)
        if self._invisible == enabled:
            return
        self._invisible = enabled
        self.invisibility_changed.emit(enabled)
        if enabled:
            if self._bg_status.mode != "none":
                msg = "Invisibility cloak active (keeping your active AI background)"
                spoken = "Invisibility mode on."
            elif self._has_clean_bg:
                msg = "Invisibility cloak active (empty-room background)"
                spoken = "Invisibility mode on."
            else:
                msg = "Invisibility cloak active (click Capture BG & step aside 3s for pure empty room)"
                spoken = "Invisibility mode on. Click Capture Background and step aside for full room invisibility."
        else:
            msg = "Invisibility cloak off — visible on camera"
            spoken = "You are visible again."
        self._last_gesture = "Invisible Mode ON" if enabled else "Visible"
        self._command_count += 1
        self._speak_feedback(spoken)
        self.gesture_detected.emit("g_both_hands_vanish", "Both Hands • Invisibility", 0.98)
        self.log_event(
            ActivityEvent.create(
                modality="gesture" if "hand" in source.lower() else "system",
                trigger=source,
                action=msg,
                confidence=0.98,
                status="executed",
            )
        )

    def toggle_invisibility(self, source: str = "Both Hands") -> bool:
        self.set_invisible(not self._invisible, source=source)
        return self._invisible

    def handle_invisibility_status(self, status: InvisibilityStatus) -> None:
        self._has_clean_bg = status.has_background
        self.invisibility_status_changed.emit(status)
        if status.capture_error:
            self._speak_feedback(status.capture_error)
            self.log_event(
                ActivityEvent.create(
                    modality="system",
                    trigger="Background Capture",
                    action=status.capture_error,
                    confidence=1.0,
                    status="paused",
                )
            )
        elif status.just_captured:
            self._speak_feedback("Empty room background captured. Raise both hands anytime to disappear.")
            self.log_event(
                ActivityEvent.create(
                    modality="system",
                    trigger="Background Ready",
                    action="BG Ready ✓ — empty-room background captured (raise both hands to vanish)",
                    confidence=1.0,
                    status="executed",
                )
            )

    # --- Live AI Hand Tracking Pipeline (Fast Thread + UI Sync) ---

    def _is_mapping_enabled(self, gesture_id: str) -> bool:
        lookup = "g_index_move" if gesture_id == "g_draw_hover" else gesture_id
        m = self.find_mapping(lookup)
        return bool(m and m.enabled)

    def execute_fast_hand_action(self, result: HandTrackingResult) -> None:
        """Low-latency direct OS dispatch called on the FastHandTracker thread (bypasses Qt UI lag)."""
        try:
            # Safety: ALWAYS release drag / Paint pen if hand lost, paused, disabled, or drag ended
            if result.drag_event == "end":
                self.executor.mouse_up_left()
            if self.executor.dragging and (
                not self._gesture_enabled
                or self._gesture_paused
                or not self._os_control_enabled
                or (not result.hand_present and not result.tracking_lost_grace)
            ):
                self.executor.mouse_up_left()
            if self.executor.pen_down and not (
                result.hand_present
                and result.gesture_id == "g_draw_pen"
                and self._gesture_enabled
                and not self._gesture_paused
                and self._draw_mode_active
                and self._os_control_enabled
            ):
                self.executor.pen_release()

            if not self._gesture_enabled or not self._os_control_enabled:
                return
            if not result.hand_present or not result.gesture_id:
                return
            if self._speech_active and "Voice Priority" in self.settings.fusion_mode:
                return

            gid = result.gesture_id
            # Both hands & Open Palm toggle state on the UI thread (they don't move the mouse)
            if gid in ("g_both_hands_vanish", "g_open_palm", "g_fist_clutch"):
                return
            if self._gesture_paused:
                return
            if gid == "g_draw_pen" and not self._is_mapping_enabled("g_draw_pen"):
                gid = "g_draw_hover"
            if not self._is_mapping_enabled(gid):
                return

            # Windows UIPI privilege check: never report false success when foreground app is elevated
            if self.executor.is_foreground_blocked_by_uipi():
                self.executor.release_all_mouse_buttons()
                setattr(result, "_fast_executed", True)
                setattr(result, "_fast_did_act", False)
                setattr(result, "_fast_action_msg", UIPI_BLOCKED_MESSAGE)
                setattr(result, "_fast_uipi_blocked", True)
                return

            action_msg = ""
            executed = False

            if gid == "g_index_move" and result.cursor_delta_px is not None:
                dx, dy = result.cursor_delta_px
                if abs(dx) >= 0.25 or abs(dy) >= 0.25:
                    px, py = self.executor.move_cursor_by_delta(dx, dy, drag=False)
                    action_msg = f"Moved cursor → ({px}, {py})"
                    executed = True
            elif gid == "g_pinch_drag":
                if result.drag_event == "start":
                    action_msg = self.executor.mouse_down_left()
                    executed = bool(action_msg) and action_msg != UIPI_BLOCKED_MESSAGE
                elif result.drag_event == "move" and result.cursor_delta_px is not None:
                    dx, dy = result.cursor_delta_px
                    if abs(dx) >= 0.25 or abs(dy) >= 0.25:
                        px, py = self.executor.move_cursor_by_delta(dx, dy, drag=True)
                        action_msg = f"Dragging → ({px}, {py})"
                        executed = True
                elif result.drag_event == "end":
                    action_msg = "Dropped"
                    executed = True
            elif gid == "g_pinch_click" and result.discrete_trigger:
                action_msg = self.executor.click_mouse()
                executed = action_msg != UIPI_BLOCKED_MESSAGE
            elif gid == "g_double_click" and result.discrete_trigger:
                action_msg = self.executor.double_click_mouse()
                executed = action_msg != UIPI_BLOCKED_MESSAGE
            elif gid == "g_right_click" and result.discrete_trigger:
                action_msg = self.executor.right_click_mouse()
                executed = action_msg != UIPI_BLOCKED_MESSAGE
            elif gid == "g_two_fingers_up" and (result.scroll_wheel_units != 0 or result.scroll_delta != 0):
                if result.scroll_wheel_units != 0:
                    action_msg = self.executor.scroll_smooth(result.scroll_wheel_units)
                else:
                    action_msg = self.executor.scroll(result.scroll_delta)
                executed = bool(action_msg) and action_msg != UIPI_BLOCKED_MESSAGE
            elif gid == "g_two_fingers_side" and result.hscroll_delta != 0:
                ticks = -result.hscroll_delta if self.settings.natural_swipe else result.hscroll_delta
                action_msg = self.executor.hscroll(ticks)
                executed = bool(action_msg) and action_msg != UIPI_BLOCKED_MESSAGE
            elif gid in ("g_draw_hover", "g_draw_pen") and result.pointer_xy is not None:
                nx, ny = result.pointer_xy
                self.executor.drag_cursor_normalized(nx, ny)
                if gid == "g_draw_pen":
                    action_msg = self.executor.pen_press() or "Drawing"
                else:
                    action_msg = self.executor.pen_release()
                executed = True
            elif gid == "g_draw_undo" and result.discrete_trigger:
                action_msg = self.executor.edit_action("undo")
                executed = True

            # Attach metadata on this single-consumer result instance so UI thread won't double-execute
            setattr(result, "_fast_executed", True)
            setattr(result, "_fast_did_act", executed)
            setattr(result, "_fast_action_msg", action_msg)
            setattr(result, "_fast_uipi_blocked", action_msg == UIPI_BLOCKED_MESSAGE)
        except Exception as exc:
            logger.warning("Fast hand action error (released inputs safely): %s", exc)
            self.executor.release_all_mouse_buttons()
            raise

    def handle_hand_tracking(self, result: HandTrackingResult) -> None:
        """Receive per-frame hand tracking output on the UI thread for KPIs, guide cards & logs."""
        prev_eng = self._vision_engine_name
        self._vision_engine_name = result.engine_name
        prev_dark = self._camera_too_dark
        self._camera_too_dark = bool(result.frame_too_dark)
        if prev_eng != self._vision_engine_name or prev_dark != self._camera_too_dark:
            self.unified_status_changed.emit()
        prev_hand = self._hand_present
        self._hand_present = bool(result.hand_present)
        uipi_blocked = bool(getattr(result, "_fast_uipi_blocked", False))
        new_uipi = UIPI_BLOCKED_MESSAGE if uipi_blocked else ""
        if new_uipi != self._uipi_warning:
            self._uipi_warning = new_uipi
            self.uipi_warning_changed.emit(new_uipi)
            self.hud_state_changed.emit()

        # Update concise truthful live HUD action badge
        prev_action = self._hud_live_action
        if result.hand_present and result.gesture_id and not uipi_blocked:
            gid_now = result.gesture_id
            if gid_now == "g_pinch_drag" or self.executor.dragging:
                self._hud_live_action = "Drag"
                self._hud_live_action_ts = time.perf_counter()
            elif gid_now in ("g_pinch_click", "g_double_click", "g_right_click") and result.discrete_trigger:
                self._hud_live_action = "Click"
                self._hud_live_action_ts = time.perf_counter()
            elif gid_now in ("g_two_fingers_up", "g_two_fingers_side") and (
                result.scroll_wheel_units != 0 or result.scroll_delta != 0 or result.hscroll_delta != 0
            ):
                self._hud_live_action = "Scroll"
                self._hud_live_action_ts = time.perf_counter()
            elif gid_now == "g_index_move" and result.cursor_delta_px is not None:
                dx, dy = result.cursor_delta_px
                if abs(dx) >= 0.25 or abs(dy) >= 0.25:
                    self._hud_live_action = "Moving"
                    self._hud_live_action_ts = time.perf_counter()
        elif not result.hand_present:
            self._hud_live_action = ""

        if prev_hand != self._hand_present or prev_action != self._hud_live_action:
            self.hud_state_changed.emit()

        self.hand_tracked.emit(result)

        fast_done = bool(getattr(result, "_fast_executed", False))
        fast_did_act = bool(getattr(result, "_fast_did_act", False))
        fast_msg = str(getattr(result, "_fast_action_msg", ""))

        # Safety release fallback when called directly without fast callback
        if not fast_done:
            if result.drag_event == "end" or (
                self.executor.dragging
                and (not result.hand_present and not result.tracking_lost_grace or self._gesture_paused or not self._gesture_enabled)
            ):
                self.executor.mouse_up_left()
            if self.executor.pen_down and not (
                result.hand_present
                and result.gesture_id == "g_draw_pen"
                and self._gesture_enabled
                and not self._gesture_paused
                and self._draw_mode_active
                and self._os_control_enabled
            ):
                self.executor.pen_release()

        if not self._gesture_enabled or not result.hand_present or not result.gesture_id:
            self._gesture_busy = False
            self._gesture_busy_until = 0.0
            return

        if self._speech_active and "Voice Priority" in self.settings.fusion_mode:
            return

        gid = result.gesture_id
        if gid == "g_fist_clutch":
            self._gesture_busy = False
            self._gesture_busy_until = 0.0
            self._last_gesture = "Fist • Cursor Stopped (Reposition)"
            return

        if gid == "g_draw_pen":
            pen_map = self.find_mapping("g_draw_pen")
            if pen_map is None or not pen_map.enabled:
                gid = "g_draw_hover"
        mapping = self.find_mapping("g_index_move" if gid == "g_draw_hover" else gid)
        if mapping is None or not mapping.enabled:
            return

        # 0. Both Hands Raised -> toggle Option A Invisibility Cloak (works even when paused or invisible!)
        if gid == "g_both_hands_vanish":
            if result.discrete_trigger:
                self.toggle_invisibility(source="Both Hands Raised")
            return

        # 1. Open Palm -> Pause / Resume
        if gid == "g_open_palm":
            if result.discrete_trigger:
                self.trigger_gesture("g_open_palm", result.confidence, from_live_camera=True)
            return

        if self._gesture_paused:
            self._gesture_busy = False
            return

        # 2. Click / Double-Click / Right-Click / Draw Undo
        if gid in ("g_pinch_click", "g_double_click", "g_right_click", "g_draw_undo"):
            if result.discrete_trigger:
                if fast_done:
                    action_msg = fast_msg or f"[Preview] {mapping.action}"
                    self._last_gesture = f"{mapping.trigger} → {mapping.action}"
                    self._command_count += 1
                    self.gesture_detected.emit(gid, mapping.trigger, result.confidence)
                    if fast_did_act:
                        self.gesture_action_executed.emit(gid, action_msg)
                    self.log_event(
                        ActivityEvent.create(
                            modality="gesture",
                            trigger=mapping.trigger,
                            action=action_msg,
                            confidence=result.confidence,
                            status="executed",
                        )
                    )
                else:
                    self.trigger_gesture(gid, result.confidence, from_live_camera=True)
            return

        # 2b. Pinch Drag & Drop
        if gid == "g_pinch_drag":
            self._gesture_busy = result.drag_event in ("start", "move")
            if not fast_done and self._os_control_enabled:
                if result.drag_event == "start":
                    fast_msg = self.executor.mouse_down_left()
                    fast_did_act = True
                elif result.drag_event == "move" and result.cursor_delta_px is not None:
                    px, py = self.executor.move_cursor_by_delta(*result.cursor_delta_px, drag=True)
                    fast_msg = f"Dragging → ({px}, {py})"
                    fast_did_act = True
                elif result.drag_event == "end":
                    fast_msg = self.executor.mouse_up_left() or "Dropped"
                    fast_did_act = True
            if result.drag_event in ("start", "end"):
                self._last_gesture = "Dragging item" if result.drag_event == "start" else "Dropped item"
                self._command_count += 1
                self.gesture_detected.emit("g_pinch_click", result.gesture_label, result.confidence)
                if fast_did_act or not self._os_control_enabled:
                    self.gesture_action_executed.emit("g_pinch_click", fast_msg or self._last_gesture)
                self.log_event(
                    ActivityEvent.create(
                        modality="gesture",
                        trigger="Pinch Drag",
                        action=fast_msg or self._last_gesture,
                        confidence=result.confidence,
                        status="executed",
                    )
                )
            return

        # 3. Two Fingers Scroll
        if gid == "g_two_fingers_up":
            self._gesture_busy = True
            if result.scroll_wheel_units != 0 or result.scroll_delta != 0:
                direction_up = (result.scroll_wheel_units > 0) if result.scroll_wheel_units != 0 else (result.scroll_delta > 0)
                self._last_gesture = "Two Fingers → Scroll up" if direction_up else "Two Fingers → Scroll down"
                if fast_done:
                    action_msg = fast_msg or ("[Preview] Scroll up" if direction_up else "[Preview] Scroll down")
                elif self._os_control_enabled:
                    action_msg = (
                        self.executor.scroll_smooth(result.scroll_wheel_units)
                        if result.scroll_wheel_units != 0
                        else self.executor.scroll(result.scroll_delta)
                    )
                    fast_did_act = True
                else:
                    action_msg = "[Preview] Scroll up" if direction_up else "[Preview] Scroll down"

                if fast_did_act:
                    self.gesture_action_executed.emit("g_two_fingers_up", action_msg)

                now = time.perf_counter()
                if now - self._last_scroll_log_ts > 0.75:
                    self._last_scroll_log_ts = now
                    self._command_count += 1
                    self.gesture_detected.emit("g_two_fingers_up", result.gesture_label, result.confidence)
                    self.log_event(
                        ActivityEvent.create(
                            modality="gesture",
                            trigger="Two Fingers",
                            action=action_msg,
                            confidence=result.confidence,
                            status="executed",
                        )
                    )
            return

        # 3b. Two Fingers Sideways Swipe (horizontal scroll)
        if gid == "g_two_fingers_side":
            self._gesture_busy = True
            if result.hscroll_delta != 0:
                ticks = -result.hscroll_delta if self.settings.natural_swipe else result.hscroll_delta
                direction = "right" if ticks > 0 else "left"
                self._last_gesture = f"Two Fingers Swipe → Scroll {direction}"
                if fast_done:
                    action_msg = fast_msg or f"[Preview] Scroll {direction}"
                elif self._os_control_enabled:
                    action_msg = self.executor.hscroll(ticks)
                    fast_did_act = True
                else:
                    action_msg = f"[Preview] Scroll {direction}"
                if fast_did_act:
                    self.gesture_action_executed.emit("g_two_fingers_up", action_msg)
                now = time.perf_counter()
                if now - self._last_scroll_log_ts > 0.75:
                    self._last_scroll_log_ts = now
                    self._command_count += 1
                    self.gesture_detected.emit("g_two_fingers_side", result.gesture_label, result.confidence)
                    self.log_event(
                        ActivityEvent.create(
                            modality="gesture",
                            trigger="Two Fingers Swipe",
                            action=action_msg,
                            confidence=result.confidence,
                            status="executed",
                        )
                    )
            return

        # 3c. Draw Mode: pen hover / pinch-and-hold drawing in MS Paint
        if gid in ("g_draw_hover", "g_draw_pen") and result.pointer_xy is not None:
            self._gesture_busy = True
            drawing = gid == "g_draw_pen"
            note = fast_msg
            if not fast_done and self._os_control_enabled:
                nx, ny = result.pointer_xy
                self.executor.drag_cursor_normalized(nx, ny)
                note = self.executor.pen_press() if drawing else self.executor.pen_release()
            elif not self._os_control_enabled and drawing:
                note = "[Preview] Pen down (drawing)"
            self._last_gesture = "Draw Mode → Drawing" if drawing else "Draw Mode → Pen up"
            now = time.perf_counter()
            if note or now - self._last_draw_log_ts > 2.5:
                self._last_draw_log_ts = now
                if note:
                    self._command_count += 1
                    self.gesture_detected.emit(gid, result.gesture_label, result.confidence)
                    self.log_event(
                        ActivityEvent.create(
                            modality="gesture",
                            trigger="Draw Mode",
                            action=note,
                            confidence=result.confidence,
                            status="executed",
                        )
                    )
            return

        # 4. Index Finger (Touchpad-style relative cursor control)
        if gid == "g_index_move":
            pos_note = fast_msg
            did_move = fast_did_act
            if not fast_done:
                if result.cursor_delta_px is not None:
                    dx, dy = result.cursor_delta_px
                    if abs(dx) >= 0.25 or abs(dy) >= 0.25:
                        if self._os_control_enabled:
                            px, py = self.executor.move_cursor_by_delta(dx, dy, drag=False)
                            pos_note = f"Moved cursor → ({px}, {py})"
                            did_move = True
                        else:
                            pos_note = f"[Preview] Cursor delta ({dx:+.0f}, {dy:+.0f})"
                elif result.pointer_xy is not None and self._os_control_enabled:
                    px, py = self.executor.move_cursor_normalized(*result.pointer_xy)
                    pos_note = f"Moved cursor → ({px}, {py})"
                    did_move = True

            self._last_gesture = "Index Finger → Moving cursor"
            if did_move:
                self._gesture_busy = True
                self._gesture_busy_until = time.perf_counter() + 0.45
                self.gesture_action_executed.emit("g_index_move", pos_note)
                now = time.perf_counter()
                if now - self._last_move_log_ts > 2.2:
                    self._last_move_log_ts = now
                    self._command_count += 1
                    self.gesture_detected.emit("g_index_move", "Index Finger", result.confidence)
                    self.log_event(
                        ActivityEvent.create(
                            modality="gesture",
                            trigger="Index Finger",
                            action=pos_note,
                            confidence=result.confidence,
                            status="executed",
                        )
                    )
            return

        self._gesture_busy = False

    # --- Discrete Gesture & Voice Triggers (Live Camera + Safe Developer Simulator) ---

    def trigger_gesture(
        self,
        gesture_id: str,
        confidence: float = 0.96,
        from_live_camera: bool = False,
        simulate_only: bool = False,
    ) -> None:
        """Process a detected (or safely simulated) hand gesture.

        When `simulate_only=True` (Developer page), NEVER runs real Windows mouse actions.
        """
        mapping = self.find_mapping(gesture_id)
        if not mapping:
            return

        if not self._gesture_enabled:
            self.log_event(
                ActivityEvent.create(
                    modality="gesture",
                    trigger=mapping.trigger,
                    action="Ignored (Gesture engine is turned off)",
                    confidence=confidence,
                    status="paused",
                )
            )
            return

        if not mapping.enabled:
            self.log_event(
                ActivityEvent.create(
                    modality="gesture",
                    trigger=mapping.trigger,
                    action="Ignored (Mapping disabled in Commands)",
                    confidence=confidence,
                    status="paused",
                )
            )
            return

        if gesture_id == "g_open_palm":
            new_paused = not self._gesture_paused
            self._gesture_paused = new_paused
            if new_paused:
                self.executor.release_all_mouse_buttons()
            self._last_gesture = "Open Palm (Paused)" if new_paused else "Open Palm (Resumed)"
            self._command_count += 1
            self.gesture_paused_changed.emit(new_paused)
            self.gesture_detected.emit(gesture_id, mapping.trigger, confidence)
            if from_live_camera:
                self.gesture_action_executed.emit(
                    gesture_id, "Paused gesture control" if new_paused else "Resumed gesture control"
                )
            self.log_event(
                ActivityEvent.create(
                    modality="gesture",
                    trigger="Open Palm",
                    action="Paused gesture control" if new_paused else "Resumed gesture control",
                    confidence=confidence,
                    status="paused" if new_paused else "executed",
                )
            )
            return

        if self._gesture_paused:
            self.gesture_detected.emit("paused_blocked", mapping.trigger, confidence)
            self.log_event(
                ActivityEvent.create(
                    modality="gesture",
                    trigger=mapping.trigger,
                    action="Blocked — Hold Open Palm to resume",
                    confidence=confidence,
                    status="paused",
                )
            )
            return

        # Safe Developer simulation NEVER executes real Windows mouse moves/clicks/scrolls!
        action_result = f"[Simulated] {mapping.action}" if simulate_only else f"[Preview] {mapping.action}"
        did_real_action = False
        if self._os_control_enabled and not simulate_only:
            if gesture_id == "g_pinch_click":
                action_result = self.executor.click_mouse()
                did_real_action = True
            elif gesture_id == "g_double_click":
                action_result = self.executor.double_click_mouse()
                did_real_action = True
            elif gesture_id == "g_right_click":
                action_result = self.executor.right_click_mouse()
                did_real_action = True
            elif gesture_id == "g_two_fingers_up":
                action_result = self.executor.scroll(4)
                did_real_action = True
            elif gesture_id == "g_two_fingers_side":
                action_result = self.executor.hscroll(4)
                did_real_action = True
            elif gesture_id == "g_draw_undo":
                action_result = self.executor.edit_action("undo")
                did_real_action = True
            elif gesture_id == "g_index_move":
                action_result = "Cursor tracking ready (show index finger to webcam)" if not from_live_camera else mapping.action
            else:
                action_result = mapping.action

        self._last_gesture = f"{mapping.trigger} → {mapping.action}"
        self._command_count += 1
        self.gesture_detected.emit(gesture_id, mapping.trigger, confidence)
        if did_real_action and from_live_camera:
            self.gesture_action_executed.emit(gesture_id, action_result)
        self.log_event(
            ActivityEvent.create(
                modality="gesture",
                trigger=mapping.trigger,
                action=action_result,
                confidence=confidence,
                status="executed",
            )
        )

    def trigger_voice_command(
        self,
        transcript: str,
        confidence: float = 0.94,
        source_backend: str = "",
        simulate_only: bool = False,
    ) -> None:
        """Process a recognized (or safely simulated) voice command transcript."""
        cleaned = transcript.strip()
        if not cleaned:
            return
        if simulate_only:
            self._last_voice = f'"{cleaned}"'
            self._command_count += 1
            msg = f'[Simulated] Voice "{cleaned}"'
            self.voice_command_detected.emit(cleaned, msg, confidence)
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger=f'"{cleaned}" (Simulated)',
                    action=msg,
                    confidence=confidence,
                    status="info",
                )
            )
            return

        if not self._voice_enabled:
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger=f'"{cleaned}"',
                    action="Ignored (Voice engine is muted)",
                    confidence=confidence,
                    status="paused",
                )
            )
            return

        # Multimodal Fusion: Gesture Priority ignores voice ONLY while actively dragging/scrolling/moving
        now_t = time.perf_counter()
        if self._gesture_busy and (not self.executor.dragging) and (not self.executor.pen_down) and now_t >= self._gesture_busy_until:
            self._gesture_busy = False
        if (self._gesture_busy or self.executor.dragging or self.executor.pen_down) and "Gesture Priority" in self.settings.fusion_mode:
            return

        # While the assistant is talking, the microphone hears its voice too: ignore everything
        # from the mic except "stop" (typed commands have no backend tag and always go through).
        lower = cleaned.lower()
        is_stop_phrase = bool(re.search(r"\b(stop|cancel|quiet)\b", lower))
        if source_backend and self.speech.is_speaking() and not is_stop_phrase:
            return

        # Deduplicate rapid duplicate live-microphone commands so one spoken command runs ONCE
        # (never blocks "stop", and never blocks deliberate manual typed/Quick-Test clicks)
        if source_backend and not is_stop_phrase:
            dedup_key = re.sub(r"\s+", " ", lower).strip(" .!?")
            prev_key, prev_ts = self._last_voice_dedup
            if dedup_key and dedup_key == prev_key and (now_t - prev_ts) < 1.2:
                logger.info("Ignored duplicate live voice trigger within 1.2s window.")
                return
            self._last_voice_dedup = (dedup_key, now_t)

        # 0. User-added custom voice mappings take priority so generic app/web parsers never hijack them
        for m in self.mappings:
            if m.modality != "voice" or not m.enabled or not m.id.startswith("custom_"):
                continue
            phrase = m.trigger.lower().replace("say ", "").strip('"').strip("'")
            if phrase and re.search(rf"\b{re.escape(phrase)}\b", lower):
                self._execute_fixed_voice_mapping(m, cleaned, confidence, source_backend)
                return

        # 0b. Built-in fixed "open chrome" / "open paint" commands respect their own mapping toggle
        #     instead of being bypassed by the generic v_open_app launcher
        for fixed_id in ("v_open_chrome", "v_open_paint"):
            fm = self.find_mapping(fixed_id)
            if fm is None:
                continue
            fphrase = fm.trigger.lower().replace("say ", "").strip('"').strip("'")
            if fphrase and re.fullmatch(rf"(?:please\s+)?{re.escape(fphrase)}(?:\s+please)?", lower):
                if not fm.enabled:
                    self._last_voice = f'"{cleaned}"'
                    self.voice_command_detected.emit(cleaned, f"Ignored ({fm.trigger} is disabled)", confidence)
                    return
                self._execute_fixed_voice_mapping(fm, cleaned, confidence, source_backend)
                return

        # An installed app whose name matches exactly wins over its website ("open spotify" -> Spotify app)
        app_name = parse_open_app(cleaned)
        app_map = self.find_mapping("v_open_app")
        if app_name and app_map is not None and app_map.enabled and self._os_control_enabled:
            opened = self.executor.open_app(app_name, exact_only=True)
            if opened:
                self._command_count += 1
                self._speak_feedback(opened)
                self._log_catch_all(cleaned, opened, confidence, source_backend)
                return

        # Natural-language web search / website / browser / editing intents come first so that
        # e.g. "search for chrome extensions" is a search, not "Open Chrome".
        intent = parse_voice_intent(cleaned, self.settings.web_search_engine, self.settings.ai_assistant)
        if intent is not None:
            intent_map = self.find_mapping(_INTENT_TO_MAPPING[intent.kind])
            if intent_map is not None and intent_map.enabled:
                self._run_voice_intent(cleaned, intent, confidence, source_backend)
                return

        matched_mapping: CommandMapping | None = None
        for m in self.mappings:
            if m.modality != "voice" or not m.enabled or m.id in INTENT_VOICE_MAPPINGS:
                continue
            phrase = m.trigger.lower().replace("say ", "").strip('"').strip("'")
            # Whole-word match only. The old `lower in phrase` check let fragments like "a" or
            # "take" trigger "Take a screenshot".
            if phrase and re.search(rf"\b{re.escape(phrase)}\b", lower):
                matched_mapping = m
                break

        # Smart natural-speech keyword fallback (e.g. "open google chrome", "capture screen", "music").
        # Short phrases only: a longer sentence that merely contains "music" is a search, not a command.
        if matched_mapping is None and len(lower.split()) <= 4:
            keyword_map = [
                ("v_open_chrome", ("chrome", "browser")),
                ("v_screenshot", ("screenshot", "screen shot", "capture screen")),
                ("v_play_music", ("music", "spotify", "play song")),
                ("v_stop", ("stop", "cancel", "halt")),
            ]
            for mid, keywords in keyword_map:
                if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in keywords):
                    cand = self.find_mapping(mid)
                    if cand and cand.enabled:
                        matched_mapping = cand
                        break

        self._last_voice = f'"{cleaned}"'
        self._command_count += 1

        if matched_mapping is None and self._handle_unmapped(cleaned, confidence, source_backend):
            return

        if matched_mapping is None:
            self.voice_command_detected.emit(cleaned, "No mapped command", confidence)
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger=f'"{cleaned}"',
                    action="Unmapped voice phrase (add in Commands tab)",
                    confidence=confidence,
                    status="info",
                )
            )
            return

        self._execute_fixed_voice_mapping(matched_mapping, cleaned, confidence, source_backend, count_already_inc=True)

    def _execute_fixed_voice_mapping(
        self,
        matched_mapping: CommandMapping,
        cleaned: str,
        confidence: float,
        source_backend: str,
        *,
        count_already_inc: bool = False,
    ) -> None:
        if not count_already_inc:
            self._last_voice = f'"{cleaned}"'
            self._command_count += 1

        if matched_mapping.id == "v_stop":
            self.stop_all_operations()
            msg = "Stopped operations — gestures & voice paused until resumed"
            self.voice_command_detected.emit(cleaned, msg, confidence)
            return

        if matched_mapping.id == "v_screenshot":
            self.screenshot_flash.emit()

        if self._os_control_enabled:
            try:
                action_result = self.executor.execute_voice_action(matched_mapping.id, matched_mapping.action, cleaned)
            except Exception as exc:
                action_result = f"Execution error: {exc}"
        else:
            action_result = f"[Preview] {matched_mapping.action}"

        # Tell the user aloud what action was performed
        spoken_confirm = {
            "v_open_chrome": "Opening Google Chrome.",
            "v_screenshot": "Screenshot captured and saved.",
            "v_play_music": "Opening music player.",
            "v_open_paint": "Opening Microsoft Paint.",
        }.get(matched_mapping.id, action_result.replace("[Preview] ", ""))
        self._speak_feedback(spoken_confirm)

        tag = f" ({source_backend})" if source_backend else ""
        self.voice_command_detected.emit(cleaned, action_result, confidence)
        self.log_event(
            ActivityEvent.create(
                modality="voice",
                trigger=f'"{cleaned}"{tag}',
                action=action_result,
                confidence=confidence,
                status="executed",
            )
        )

    def _speak_feedback(self, text: str) -> None:
        """Speak a short confirmation aloud when action confirmations are enabled."""
        if not self.settings.speak_confirmations or not text.strip():
            return
        self.speech.set_rate(self.settings.speech_rate)
        self.speech.speak(text)

    def _run_voice_intent(
        self, spoken: str, intent: VoiceIntent, confidence: float, source_backend: str
    ) -> None:
        self._last_voice = f'"{spoken}"'
        self._command_count += 1

        # 1. Smart YouTube channel / video / search resolution (async so UI never stalls)
        if intent.kind in ("youtube_smart", "youtube_channel", "youtube_play"):
            yt_mode = {
                "youtube_smart": "smart",
                "youtube_channel": "channel",
                "youtube_play": "play",
            }[intent.kind]
            self._resolve_youtube_async(spoken, intent.query, yt_mode, confidence, source_backend)
            return

        # 2. Direct knowledge / utility question -> answer aloud (NO random Google search!)
        if intent.kind == "question":
            self._answer_question_async(spoken, intent.query, confidence, source_backend)
            return

        # Internal camera / invisibility / background / virtual-cam commands always run (even in OS Preview mode)
        if intent.kind == "system" and intent.action in (
            "capture_bg",
            "toggle_invisible",
            "invisible_on",
            "invisible_off",
            "vcam_on",
            "vcam_off",
            "open_stream",
            "bg_blur_low",
            "bg_blur_medium",
            "bg_blur_strong",
            "bg_remove",
            "bg_reset",
            "bg_video_pause",
            "bg_video_resume",
            "af_enable",
            "af_disable",
            "af_center_on",
            "af_center_off",
            "af_mode_group",
            "af_mode_single",
            "af_mode_smart",
            "audio_enh_on",
            "audio_enh_off",
        ):
            spoken_confirm = ""
            if intent.action == "capture_bg":
                self.request_background_capture(3.0)
                msg = "Capturing empty-room background in 3 seconds"
            elif intent.action == "toggle_invisible":
                self.toggle_invisibility(source="Voice Command")
                msg = "Toggled invisibility mode"
            elif intent.action == "invisible_on":
                self.set_invisible(True, source="Voice Command")
                msg = "Invisibility mode activated"
            elif intent.action == "invisible_off":
                self.set_invisible(False, source="Voice Command")
                msg = "Invisibility mode deactivated"
            elif intent.action == "vcam_on":
                self.set_virtual_cam_enabled(True)
                msg = "Starting OBS Virtual Camera output"
                spoken_confirm = "Starting virtual camera for Discord."
            elif intent.action == "vcam_off":
                self.set_virtual_cam_enabled(False)
                msg = "Stopped Virtual Camera output"
                spoken_confirm = "Virtual camera stopped."
            elif intent.action == "open_stream":
                self.open_stream_popout()
                msg = "Opened clean Stream Pop-Out window"
                spoken_confirm = "Opened the stream pop out window."
            elif intent.action == "bg_blur_low":
                self.set_background_effect("blur", blur_strength="low")
                msg = "Enabled low AI background blur"
                spoken_confirm = "Low background blur enabled."
            elif intent.action == "bg_blur_medium":
                self.set_background_effect("blur", blur_strength="medium")
                msg = "Enabled medium AI background blur"
                spoken_confirm = "Background blur enabled."
            elif intent.action == "bg_blur_strong":
                self.set_background_effect("blur", blur_strength="strong")
                msg = "Enabled strong AI background blur"
                spoken_confirm = "Strong background blur enabled."
            elif intent.action == "bg_remove":
                self.set_background_effect("remove")
                msg = "Enabled AI background removal"
                spoken_confirm = "Background removed."
            elif intent.action == "bg_reset":
                self.reset_background_effect()
                msg = "Reset to original camera background"
                spoken_confirm = "Original background restored."
            elif intent.action == "bg_video_pause":
                self.set_background_video_paused(True)
                msg = "Paused background video"
                spoken_confirm = "Background video paused."
            elif intent.action == "bg_video_resume":
                self.set_background_video_paused(False)
                msg = "Resumed background video"
                spoken_confirm = "Background video resumed."
            elif intent.action == "af_enable":
                self.configure_auto_framing(enabled=True)
                msg = "Enabled AI Auto Framing"
                spoken_confirm = "Auto framing enabled."
            elif intent.action == "af_disable":
                self.configure_auto_framing(enabled=False, mode="manual")
                msg = "Disabled AI Auto Framing"
                spoken_confirm = "Auto framing disabled."
            elif intent.action == "af_center_on":
                self.configure_auto_framing(enabled=True, face_centering=True)
                msg = "Enabled Face Centering"
                spoken_confirm = "Face centering enabled."
            elif intent.action == "af_center_off":
                self.configure_auto_framing(face_centering=False)
                msg = "Disabled Face Centering"
                spoken_confirm = "Face centering disabled."
            elif intent.action == "af_mode_group":
                self.configure_auto_framing(enabled=True, mode="group")
                msg = "Switched Auto Framing to Group Mode"
                spoken_confirm = "Group framing mode enabled."
            elif intent.action == "af_mode_single":
                self.configure_auto_framing(enabled=True, mode="single")
                msg = "Switched Auto Framing to Single Person Mode"
                spoken_confirm = "Single person framing mode enabled."
            elif intent.action == "af_mode_smart":
                self.configure_auto_framing(enabled=True, mode="smart")
                msg = "Switched Auto Framing to Smart Auto Mode"
                spoken_confirm = "Smart auto framing mode enabled."
            elif intent.action == "audio_enh_on":
                self.update_settings(audio_enhancement_enabled=True, audio_noise_suppression=True)
                msg = "Enabled microphone noise suppression"
                spoken_confirm = "Noise suppression enabled."
            else:
                self.update_settings(audio_enhancement_enabled=False)
                msg = "Disabled microphone noise suppression"
                spoken_confirm = "Noise suppression disabled."
            if spoken_confirm:
                self._speak_feedback(spoken_confirm)
            tag = f" ({source_backend})" if source_backend else ""
            self.voice_command_detected.emit(spoken, msg, confidence)
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger=f'"{spoken}"{tag}',
                    action=msg,
                    confidence=confidence,
                    status="executed",
                )
            )
            return

        mode = self.settings.ai_answer_mode.lower()
        speak_answer = intent.kind == "ai_ask" and "speak" in mode
        open_chat = intent.kind != "ai_ask" or "open chat" in mode
        if speak_answer:
            self._ask_ai_async(intent.query)

        spoken_confirm = ""
        if not open_chat:
            msg = f'Thinking: "{intent.query}" (answer will be spoken)'
        elif self._os_control_enabled:
            try:
                if intent.kind in ("search", "open_site", "ai_ask"):
                    submit_title = intent.engine if intent.kind == "ai_ask" and intent.engine in ("ChatGPT", "Claude") else ""
                    opened = self.executor.open_url(intent.url, self.settings.web_browser, submit_title)
                    msg = f"{intent.label} ({opened.lower()})"
                    spoken_confirm = intent.label if intent.kind != "ai_ask" else ""
                elif intent.kind == "browser":
                    msg = self.executor.browser_action(intent.action)
                    spoken_confirm = msg.replace("Browser: ", "")
                elif intent.kind == "open_folder":
                    msg = self.executor.open_folder(intent.action)
                    spoken_confirm = msg
                elif intent.kind == "system":
                    msg = self.executor.system_action(intent.action)
                    spoken_confirm = msg
                elif intent.kind == "type_text":
                    msg = self.executor.type_text(intent.query)
                    spoken_confirm = "Typed your text."
                else:
                    msg = self.executor.edit_action(intent.action)
                    spoken_confirm = intent.label
            except Exception as exc:
                msg = f"Execution error: {exc}"
        else:
            msg = f"[Preview] {intent.label}"
            spoken_confirm = intent.label

        if speak_answer and open_chat:
            msg += " — spoken answer coming"
        elif spoken_confirm:
            self._speak_feedback(spoken_confirm)

        tag = f" ({source_backend})" if source_backend else ""
        self.voice_command_detected.emit(spoken, msg, confidence)
        self.log_event(
            ActivityEvent.create(
                modality="voice",
                trigger=f'"{spoken}"{tag}',
                action=msg,
                confidence=confidence,
                status="executed",
            )
        )

    # --- Async Smart YouTube Resolution ---

    def _resolve_youtube_async(
        self, spoken: str, query: str, mode: str, confidence: float, source_backend: str
    ) -> None:
        self._ai_request_id += 1
        req_id = self._ai_request_id
        self.voice_command_detected.emit(spoken, f'Finding "{query}" on YouTube...', confidence)

        def _work() -> None:
            res = resolve_youtube_target(query, mode=mode)  # type: ignore[arg-type]
            self.youtube_resolved.emit(req_id, spoken, res, confidence, source_backend)

        threading.Thread(target=_work, name="YouTubeResolver", daemon=True).start()

    def _on_youtube_resolved(
        self, request_id: int, spoken: str, res: YouTubeResolution, confidence: float, source_backend: str
    ) -> None:
        if request_id != self._ai_request_id:
            return
        if self._os_control_enabled:
            try:
                opened = self.executor.open_url(res.url, self.settings.web_browser)
                msg = f"{res.log_label} ({opened.lower()})"
            except Exception as exc:
                msg = f"YouTube error: {exc}"
        else:
            msg = f"[Preview] {res.log_label}"

        self._speak_feedback(res.spoken_reply)
        self._log_catch_all(spoken, msg, confidence, source_backend)

    # --- Async Intelligent Question Answering (DeepSeek/Claude if key set, else Free Knowledge Engine) ---

    def _answer_question_async(self, spoken: str, question: str, confidence: float, source_backend: str) -> None:
        self._ai_request_id += 1
        req_id = self._ai_request_id
        provider = self.settings.ai_provider
        an_key, ds_key, city = self._ai_key, self._deepseek_key, self.settings.ai_city
        self.voice_command_detected.emit(spoken, f'Understanding "{question}"...', confidence)

        def _work() -> None:
            chosen = active_ai_provider(provider, anthropic_key=an_key, deepseek_key=ds_key)
            if chosen:
                try:
                    ans, _label = ask_ai(
                        question,
                        provider=provider,
                        anthropic_key=an_key,
                        deepseek_key=ds_key,
                        city=city,
                    )
                    self.ai_answer_ready.emit(req_id, question, ans, True)
                    return
                except AIAnswerError as exc:
                    # Fall back to free local knowledge before surfacing error
                    free_ans = answer_question_free(question, city=city)
                    if free_ans:
                        self.ai_answer_ready.emit(req_id, question, free_ans, True)
                        return
                    self.ai_answer_ready.emit(req_id, question, str(exc), False)
                    return
                except Exception:
                    pass

            # Zero-key free knowledge engine (Time / Date / Math / Live Weather / Wikipedia / DDG)
            free_ans = answer_question_free(question, city=city)
            if free_ans:
                self.ai_answer_ready.emit(req_id, question, free_ans, True)
                return

            self.ai_answer_ready.emit(
                req_id,
                question,
                "I couldn't find a direct answer for that. Add your DeepSeek or Anthropic API key in Settings for full AI answers.",
                False,
            )

        threading.Thread(target=_work, name="SmartQA", daemon=True).start()

    # --- Intelligent Handling for Free-Form Phrases without a Fixed Mapping ---

    def _handle_unmapped(self, spoken: str, confidence: float, source_backend: str) -> bool:
        """Understand free-form commands via App launch, Claude Planner, or Free Q&A — NO blind web spam."""
        if is_filler(spoken):
            return False

        # 1. Try launching an installed desktop app ("open spotify", "launch calculator")
        app_name = parse_open_app(spoken)
        app_map = self.find_mapping("v_open_app")
        if app_name and app_map is not None and app_map.enabled:
            if not self._os_control_enabled:
                msg = f"[Preview] Open app: {app_name}"
            else:
                msg = self.executor.open_app(app_name) or ""
            if msg:
                self._speak_feedback(msg.replace("[Preview] ", ""))
                self._log_catch_all(spoken, msg, confidence, source_backend)
                return True

        # 2. Debounce identical unrecognized phrases within 3.5s
        key = spoken.strip().lower()
        now = time.perf_counter()
        if key == getattr(self, "_last_catch_all", ("", 0.0))[0] and now - self._last_catch_all[1] < 3.5:
            return True
        self._last_catch_all = (key, now)

        # 3. If a DeepSeek or Anthropic API key is configured -> use AI Action Planner!
        if active_ai_provider(self.settings.ai_provider, self._ai_key, self._deepseek_key):
            self._plan_with_ai_async(spoken, confidence, source_backend)
            return True

        # 4. Without an API key: if it looks like a question/topic, answer aloud instead of opening Google!
        qa_map = self.find_mapping("v_smart_qa")
        if qa_map and qa_map.enabled and looks_like_question(spoken):
            self._answer_question_async(spoken, spoken, confidence, source_backend)
            return True

        # 5. Only fall back to catch-all Google web search if user explicitly enabled v_catch_all
        search_map = self.find_mapping("v_catch_all")
        if search_map is not None and search_map.enabled:
            intent = catch_all_search(spoken, self.settings.web_search_engine, self.settings.ai_city)
            if self._os_control_enabled:
                try:
                    opened = self.executor.open_url(intent.url, self.settings.web_browser)
                    msg = f"{intent.label} ({opened.lower()})"
                except Exception as exc:
                    msg = f"Execution error: {exc}"
            else:
                msg = f"[Preview] {intent.label}"
            self._speak_feedback(intent.label)
            self._log_catch_all(spoken, msg, confidence, source_backend)
            return True

        # 6. Otherwise give helpful spoken feedback instead of spamming random browser tabs
        msg = f'Not a recognized command: "{spoken}". Try saying "Search videos on YouTube about BroCode", "Open Chrome", or ask a question.'
        self._speak_feedback("I didn't understand that command. Please try rephrasing it.")
        self._log_catch_all(spoken, msg, confidence, source_backend)
        return True

    def _plan_with_ai_async(self, spoken: str, confidence: float, source_backend: str) -> None:
        self._ai_request_id += 1
        req_id = self._ai_request_id
        provider = self.settings.ai_provider
        an_key, ds_key, city = self._ai_key, self._deepseek_key, self.settings.ai_city
        self.voice_command_detected.emit(spoken, f'AI thinking: "{spoken}"...', confidence)

        def _work() -> None:
            plan = plan_with_ai(
                spoken,
                provider=provider,
                anthropic_key=an_key,
                deepseek_key=ds_key,
                city=city,
            )
            if plan is None:
                ans = answer_question_free(spoken, city=city)
                if ans:
                    plan = AssistantPlan(action_type="answer", spoken_reply=ans)
                else:
                    plan = AssistantPlan(
                        action_type="unclear",
                        spoken_reply="Sorry, I couldn't figure out what action you wanted for that.",
                    )
            self.smart_plan_ready.emit(req_id, spoken, plan, confidence, source_backend)

        threading.Thread(target=_work, name="AIPlanner", daemon=True).start()

    def _on_smart_plan_ready(
        self, request_id: int, spoken: str, plan: AssistantPlan, confidence: float, source_backend: str
    ) -> None:
        if request_id != self._ai_request_id:
            return
        atype = plan.action_type
        if atype in ("youtube_channel", "youtube_play", "youtube_search"):
            yt_mode = {"youtube_channel": "channel", "youtube_play": "play", "youtube_search": "search"}[atype]
            self._resolve_youtube_async(spoken, plan.query or plan.target or spoken, yt_mode, confidence, source_backend)
            return

        if atype == "answer":
            self._on_ai_answer(request_id, spoken, plan.spoken_reply or "I found no answer.", True)
            return

        if atype == "stop":
            self.stop_all_operations()
            return

        msg = plan.spoken_reply or f"Executed {atype}"
        if self._os_control_enabled:
            try:
                if atype == "open_app" and plan.target:
                    msg = self.executor.open_app(plan.target) or f"Could not find app {plan.target}"
                elif atype == "open_folder" and plan.target:
                    msg = self.executor.open_folder(plan.target)
                elif atype == "open_site" and plan.target:
                    site = WEBSITES.get(plan.target.lower())
                    url = site[1] if site else (plan.target if plan.target.startswith("http") else f"https://{plan.target}")
                    opened = self.executor.open_url(url, self.settings.web_browser)
                    msg = f"Opened {plan.target} ({opened.lower()})"
                elif atype == "site_search" and plan.query:
                    entry = SITE_SEARCH.get(plan.target.lower(), SITE_SEARCH["google"])
                    from urllib.parse import quote_plus

                    url = entry[1].format(q=quote_plus(plan.query))
                    opened = self.executor.open_url(url, self.settings.web_browser)
                    msg = f'Searched {entry[0]} for "{plan.query}" ({opened.lower()})'
                elif atype == "system" and plan.target:
                    msg = self.executor.system_action(plan.target)
                elif atype == "browser" and plan.target:
                    msg = self.executor.browser_action(plan.target)
                elif atype == "edit" and plan.target:
                    msg = self.executor.edit_action(plan.target)
                elif atype == "type_text" and plan.query:
                    msg = self.executor.type_text(plan.query)
            except Exception as exc:
                msg = f"Execution error: {exc}"
        else:
            msg = f"[Preview] {msg}"

        self._speak_feedback(plan.spoken_reply or msg.replace("[Preview] ", ""))
        self._log_catch_all(spoken, msg, confidence, source_backend)

    def _log_catch_all(self, spoken: str, msg: str, confidence: float, source_backend: str) -> None:
        self._last_voice = f'"{spoken}"'
        tag = f" ({source_backend})" if source_backend else ""
        self.voice_command_detected.emit(spoken, msg, confidence)
        self.log_event(
            ActivityEvent.create(
                modality="voice",
                trigger=f'"{spoken}"{tag}',
                action=msg,
                confidence=confidence,
                status="executed",
            )
        )

    # --- Spoken AI answers & API Keys ---

    @property
    def ai_key_saved(self) -> bool:
        return bool(self._ai_key)

    @property
    def deepseek_key_saved(self) -> bool:
        return bool(self._deepseek_key)

    def set_ai_key(self, key: str) -> None:
        self._ai_key = key.strip()
        save_key(self._ai_key)
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="AI Answers",
                action="Anthropic API key saved" if self._ai_key else "Anthropic API key removed",
                confidence=1.0,
                status="info",
            )
        )

    def set_deepseek_key(self, key: str) -> None:
        self._deepseek_key = key.strip()
        save_deepseek_key(self._deepseek_key)
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="DeepSeek AI",
                action="DeepSeek API key saved" if self._deepseek_key else "DeepSeek API key removed",
                confidence=1.0,
                status="info",
            )
        )

    def _ask_ai_async(self, question: str) -> None:
        self._ai_request_id += 1
        request_id = self._ai_request_id
        provider = self.settings.ai_provider
        an_key, ds_key, city = self._ai_key, self._deepseek_key, self.settings.ai_city

        def _work() -> None:
            try:
                answer, _label = ask_ai(
                    question,
                    provider=provider,
                    anthropic_key=an_key,
                    deepseek_key=ds_key,
                    city=city,
                )
                ok = True
            except AIAnswerError as exc:
                answer, ok = str(exc), False
            except Exception as exc:
                logger.warning("Unexpected AI Q&A error: %s", exc)
                answer, ok = "Sorry, something went wrong while getting the answer.", False
            self.ai_answer_ready.emit(request_id, question, answer, ok)

        threading.Thread(target=_work, name="AIAnswer", daemon=True).start()

    def _on_ai_answer(self, request_id: int, question: str, answer: str, ok: bool) -> None:
        if request_id != self._ai_request_id:
            return  # superseded by a newer question, or cancelled with "stop"
        self.speech.set_rate(self.settings.speech_rate)
        self.speech.speak(answer)
        self._last_voice = f"Answer: {answer[:60]}"
        self.voice_command_detected.emit(question, answer, 0.99 if ok else 0.5)
        self.log_event(
            ActivityEvent.create(
                modality="voice",
                trigger=f'Assistant answer to "{question}"',
                action=answer,
                confidence=0.99 if ok else 0.5,
                status="executed" if ok else "info",
            )
        )

    def _cancel_speech(self) -> None:
        self._ai_request_id += 1
        self.speech.stop()

    def shutdown(self) -> None:
        self._ai_request_id += 1
        self.executor.close()
        self.speech.close()

    def trigger_fusion_demo(self) -> None:
        """Demonstrate camera + voice working together simultaneously."""
        if not self._gesture_enabled:
            self.set_gesture_enabled(True)
        if self._gesture_paused:
            self.set_gesture_paused(False, source="Fusion Demo")
        if not self._voice_enabled:
            self.set_voice_enabled(True)

        self._last_gesture = "Index Finger → Cursor aimed"
        self._last_voice = '"Take a screenshot"'
        self._command_count += 1
        self.gesture_detected.emit("g_index_move", "Index Finger + Voice", 0.97)
        self.screenshot_flash.emit()

        if self._os_control_enabled:
            result_msg = self.executor.take_screenshot()
        else:
            result_msg = "[Preview] Captured targeted screen region"

        self.voice_command_detected.emit("Take a screenshot", result_msg, 0.96)
        self.log_event(
            ActivityEvent.create(
                modality="fusion",
                trigger='Index Finger + "Take a screenshot"',
                action=result_msg,
                confidence=0.96,
                status="executed",
            )
        )

    def stop_all_operations(self) -> None:
        """Emergency/manual stop: release ALL mouse buttons & keys, cancel timers, and PAUSE gestures & voice."""
        self._cancel_speech()
        self.executor.release_all_inputs()
        was_paused = self._gesture_paused
        self._gesture_paused = True
        self._gesture_busy = False
        self._gesture_busy_until = 0.0
        self._hud_live_action = ""
        self._last_gesture = "Paused (Stopped)"
        if not was_paused:
            self.gesture_paused_changed.emit(True)
        # Pause/mute voice until the user explicitly resumes
        if self._voice_enabled:
            self.set_voice_enabled(False)
        msg = self.executor.stop_operation() if self._os_control_enabled else "Halted operations & paused gestures + voice"
        self.system_stopped.emit()
        self.hud_state_changed.emit()
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="Stop Control",
                action=f"{msg} (gestures & voice paused until resumed)",
                confidence=1.0,
                status="stopped",
            )
        )

    # --- Mapping Helpers & CRUD ---

    def voice_command_phrases(self) -> list[str]:
        phrases: list[str] = []
        for m in self.mappings:
            if m.modality == "voice" and m.enabled and m.id not in INTENT_VOICE_MAPPINGS:
                p = m.trigger.replace("Say ", "").replace("say ", "").strip('"').strip("'")
                if p:
                    phrases.append(p)

        def _on(mid: str) -> bool:
            m = self.find_mapping(mid)
            return bool(m and m.enabled)

        # Fixed web/browser/edit phrases for voice command matching
        phrases.extend(
            grammar_phrases(
                include_sites=_on("v_open_website"),
                include_browser=_on("v_browser_nav"),
                include_edit=_on("v_edit_cmds"),
            )
        )
        return phrases

    def find_mapping(self, mapping_id: str) -> CommandMapping | None:
        for m in self.mappings:
            if m.id == mapping_id:
                return m
        return None

    def set_mapping_enabled(self, mapping_id: str, enabled: bool) -> None:
        m = self.find_mapping(mapping_id)
        if m and m.enabled != enabled:
            m.enabled = enabled
            save_mappings(self.mappings, self._settings_path)
            self.mappings_changed.emit()

    def add_mapping(self, mapping: CommandMapping) -> None:
        self.mappings.append(mapping)
        save_mappings(self.mappings, self._settings_path)
        self.mappings_changed.emit()
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="New Mapping",
                action=f"Added {mapping.modality} mapping: {mapping.trigger} → {mapping.action}",
                confidence=1.0,
                status="info",
            )
        )

    def delete_mapping(self, mapping_id: str) -> None:
        before = len(self.mappings)
        self.mappings = [m for m in self.mappings if m.id != mapping_id]
        if len(self.mappings) != before:
            save_mappings(self.mappings, self._settings_path)
            self.mappings_changed.emit()

    # --- Settings ---

    def update_settings(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if hasattr(self.settings, key):
                setattr(self.settings, key, value)
        # Keep legacy `wake_word_enabled` synced with the single `voice_activation_mode` source of truth
        if "voice_activation_mode" in kwargs:
            self.settings.wake_word_enabled = self.settings.voice_activation_mode == "wake_word"
        elif "wake_word_enabled" in kwargs:
            self.settings.voice_activation_mode = "wake_word" if self.settings.wake_word_enabled else "push_to_talk"
        # Enforce offline-by-default privacy rule: online backup requires both consent AND stored credentials
        if self.settings.voice_engine_mode == "offline_then_online_backup":
            if not self.settings.online_backup_consented or not self.online_speech_key_saved:
                self.settings.voice_engine_mode = "offline_private"
        save_settings(self.settings, self._settings_path)
        if any(k in kwargs for k in ("voice_activation_mode", "ptt_hotkey", "wake_word", "wake_word_enabled")):
            key, lbl = self._compute_idle_voice_state()
            self.update_voice_listening_state(key, lbl)
        if any(k in kwargs for k in ("voice_engine_mode", "online_backup_consented", "online_backup_provider")):
            ind_text, is_online = self._compute_voice_engine_indicator()
            self.update_voice_engine_indicator(ind_text, is_online)
        self.settings_changed.emit(self.settings)
        if "draw_mode" in kwargs:
            self._refresh_draw_mode()

    # --- Activity Log ---

    def log_event(self, event: ActivityEvent) -> None:
        self.events.insert(0, event)
        if len(self.events) > 100:
            self.events.pop()
        self.activity_logged.emit(event)

    def clear_events(self) -> None:
        self.events.clear()
