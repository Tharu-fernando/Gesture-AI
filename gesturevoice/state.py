"""Central reactive state, multimodal fusion coordinator, and Qt signal bus for GestureVoice."""

from __future__ import annotations

import re
import threading
import time

from PySide6.QtCore import QObject, QTimer, Signal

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
from gesturevoice.services.gesture_engine import HandTrackingResult
from gesturevoice.services.invisibility_engine import InvisibilityStatus
from gesturevoice.services.smart_assistant import (
    AssistantPlan,
    YouTubeResolution,
    answer_question_free,
    plan_with_ai,
    resolve_youtube_target,
)
from gesturevoice.services.speech_output import SpeechOutput
from gesturevoice.services.system_executor import SystemExecutor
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
    voice_status_changed = Signal(str, bool)           # (status_text, is_live)
    gesture_enabled_changed = Signal(bool)
    gesture_paused_changed = Signal(bool)
    voice_enabled_changed = Signal(bool)
    os_control_enabled_changed = Signal(bool)
    draw_mode_changed = Signal(bool)                   # True while Paint Draw Mode gestures are active
    invisibility_changed = Signal(bool)                # True while Option A invisibility cloak is active
    invisibility_status_changed = Signal(object)       # InvisibilityStatus per frame
    background_capture_requested = Signal(float)       # countdown seconds for empty-room capture
    virtual_cam_requested = Signal(bool)               # True -> start OBS Virtual Camera output
    virtual_cam_status_changed = Signal(bool, str)     # (active, message)
    stream_popout_requested = Signal()                 # open clean HUD-free stream pop-out window

    # Live AI detection & execution signals
    hand_tracked = Signal(object)                      # HandTrackingResult
    gesture_detected = Signal(str, str, float)         # (gesture_id, label, confidence)
    voice_command_detected = Signal(str, str, float)   # (transcript, action, confidence)
    system_stopped = Signal()
    screenshot_flash = Signal()
    ai_answer_ready = Signal(int, str, str, bool)              # (request_id, question, answer, ok)
    youtube_resolved = Signal(int, str, object, float, str)    # (request_id, spoken, YouTubeResolution, conf, backend)
    smart_plan_ready = Signal(int, str, object, float, str)    # (request_id, spoken, AssistantPlan, conf, backend)

    # Data & configuration signals
    activity_logged = Signal(object)                   # ActivityEvent
    mappings_changed = Signal()
    settings_changed = Signal(object)                  # AppSettings
    hud_mode_requested = Signal(bool)                  # True -> mini HUD, False -> main dashboard

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings = AppSettings()
        self.mappings: list[CommandMapping] = default_mappings()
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
        self._invisible: bool = False
        self._has_clean_bg: bool = False
        self._virtual_cam_active: bool = False

        self._last_gesture: str = "Idle"
        self._last_voice: str = "Listening..."
        self._command_count: int = 0
        self._vision_engine_name: str = "OpenCV Hand Tracker"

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
    def last_gesture(self) -> str:
        return self._last_gesture

    @property
    def last_voice(self) -> str:
        return self._last_voice

    @property
    def command_count(self) -> int:
        return self._command_count

    # --- State mutations ---

    def set_camera_enabled(self, enabled: bool) -> None:
        if self._camera_enabled == enabled:
            return
        self._camera_enabled = enabled
        self.camera_enabled_changed.emit(enabled)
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
        self._camera_live = is_live
        self.camera_status_changed.emit(text, is_live)

    def update_voice_status(self, text: str, is_live: bool) -> None:
        self._voice_live = is_live
        self.voice_status_changed.emit(text, is_live)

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
        self._last_voice = "Listening..." if enabled else "Muted"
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

    def set_virtual_cam_enabled(self, enabled: bool) -> None:
        self.virtual_cam_requested.emit(bool(enabled))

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
            if self._has_clean_bg:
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
        if status.just_captured:
            self._speak_feedback("Empty room background captured. Raise both hands anytime to disappear.")
            self.log_event(
                ActivityEvent.create(
                    modality="system",
                    trigger="Background Ready",
                    action="Empty-room background captured — raise both hands to vanish!",
                    confidence=1.0,
                    status="executed",
                )
            )

    # --- Live AI Hand Tracking Pipeline ---

    def handle_hand_tracking(self, result: HandTrackingResult) -> None:
        """Receive per-frame hand tracking output from CameraWorker and dispatch real OS control."""
        self._vision_engine_name = result.engine_name
        self.hand_tracked.emit(result)

        # Safety: lift the Paint pen the moment the pinch ends, the hand is lost, or control pauses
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
            return

        # Multimodal Fusion: Voice Priority pauses gesture execution while actively speaking
        if self._speech_active and "Voice Priority" in self.settings.fusion_mode:
            return

        gid = result.gesture_id
        if gid == "g_draw_pen":
            pen_map = self.find_mapping("g_draw_pen")
            if pen_map is None or not pen_map.enabled:
                gid = "g_draw_hover"  # drawing disabled -> pen just hovers
        mapping = self.find_mapping("g_index_move" if gid == "g_draw_hover" else gid)
        if mapping is None or not mapping.enabled:
            return

        # 0. Both Hands Raised -> toggle Option A Invisibility Cloak (works even when gestures paused or invisible!)
        if gid == "g_both_hands_vanish":
            if result.discrete_trigger:
                self.toggle_invisibility(source="Both Hands Raised")
            return

        # 1. Open Palm (debounced rising edge toggles Pause / Resume)
        if gid == "g_open_palm":
            if result.discrete_trigger:
                self.trigger_gesture("g_open_palm", result.confidence, from_live_camera=True)
            return

        if self._gesture_paused:
            self._gesture_busy = False
            return

        # 2. Thumb + Index Pinch (single click) or Double-Click (double-pinch / Thumb+Middle pinch)
        #    plus Draw Mode three-finger Undo
        if gid in ("g_pinch_click", "g_double_click", "g_draw_undo"):
            if result.discrete_trigger:
                self.trigger_gesture(gid, result.confidence, from_live_camera=True)
            return

        # 3. Two Fingers Scroll
        if gid == "g_two_fingers_up":
            self._gesture_busy = True
            if result.scroll_delta != 0:
                self._last_gesture = "Two Fingers → Scroll up" if result.scroll_delta > 0 else "Two Fingers → Scroll down"
                if self._os_control_enabled:
                    action_msg = self.executor.scroll(result.scroll_delta)
                else:
                    action_msg = "[Preview] Scroll up" if result.scroll_delta > 0 else "[Preview] Scroll down"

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
                if self._os_control_enabled:
                    action_msg = self.executor.hscroll(ticks)
                else:
                    action_msg = f"[Preview] Scroll {direction}"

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
            nx, ny = result.pointer_xy
            drawing = gid == "g_draw_pen"
            note = ""
            if self._os_control_enabled:
                self.executor.drag_cursor_normalized(nx, ny)
                if drawing:
                    note = self.executor.pen_press()
                else:
                    note = self.executor.pen_release()
            elif drawing:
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

        # 4. Index Finger (Continuous smooth cursor control)
        if gid == "g_index_move" and result.pointer_xy is not None:
            self._gesture_busy = True
            nx, ny = result.pointer_xy
            if self._os_control_enabled:
                px, py = self.executor.move_cursor_normalized(nx, ny)
                pos_note = f"Moved cursor → ({px}, {py})"
            else:
                pos_note = f"[Preview] Cursor → ({int(nx * 100)}%, {int(ny * 100)}%)"

            self._last_gesture = "Index Finger → Moving cursor"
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

    # --- Discrete Gesture & Voice Triggers (used by BOTH Live AI & Simulator) ---

    def trigger_gesture(
        self,
        gesture_id: str,
        confidence: float = 0.96,
        from_live_camera: bool = False,
    ) -> None:
        """Process a detected (or simulated) hand gesture."""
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
            self._last_gesture = "Open Palm (Paused)" if new_paused else "Open Palm (Resumed)"
            self._command_count += 1
            self.gesture_paused_changed.emit(new_paused)
            self.gesture_detected.emit(gesture_id, mapping.trigger, confidence)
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
                    action="Blocked — Show Open Palm or click Resume",
                    confidence=confidence,
                    status="paused",
                )
            )
            return

        # Execute real OS action when LIVE mode is enabled (for live camera or explicit user triggers)
        action_result = f"[Preview] {mapping.action}"
        if self._os_control_enabled:
            if gesture_id == "g_pinch_click":
                action_result = self.executor.click_mouse()
            elif gesture_id == "g_double_click":
                action_result = self.executor.double_click_mouse()
            elif gesture_id == "g_two_fingers_up":
                action_result = self.executor.scroll(4)
            elif gesture_id == "g_two_fingers_side":
                action_result = self.executor.hscroll(4)
            elif gesture_id == "g_draw_undo":
                action_result = self.executor.edit_action("undo")
            elif gesture_id == "g_index_move":
                action_result = "Cursor tracking ready (show index finger to webcam)" if not from_live_camera else mapping.action
            else:
                action_result = mapping.action

        self._last_gesture = f"{mapping.trigger} → {mapping.action}"
        self._command_count += 1
        self.gesture_detected.emit(gesture_id, mapping.trigger, confidence)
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
    ) -> None:
        """Process a recognized (or simulated) voice command transcript."""
        cleaned = transcript.strip()
        if not cleaned:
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

        # Multimodal Fusion: Gesture Priority ignores voice while actively scrolling/dragging
        if self._gesture_busy and "Gesture Priority" in self.settings.fusion_mode:
            return

        # While the assistant is talking, the microphone hears its voice too: ignore everything
        # from the mic except "stop" (typed commands have no backend tag and always go through).
        if source_backend and self.speech.is_speaking() and not re.search(r"\b(stop|cancel|quiet)\b", cleaned.lower()):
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

        lower = cleaned.lower()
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

        if matched_mapping.id == "v_stop":
            self._cancel_speech()
            self._last_gesture = "Stopped"
            msg = self.executor.stop_operation() if self._os_control_enabled else "[Preview] Stopped current operation"
            self.voice_command_detected.emit(cleaned, msg, confidence)
            self.system_stopped.emit()
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger=f'"{cleaned}"',
                    action=msg,
                    confidence=confidence,
                    status="stopped",
                )
            )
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
                    if intent.action == "capture_bg":
                        self.request_background_capture(3.0)
                        msg = "Capturing empty-room background in 3 seconds"
                        spoken_confirm = ""
                    elif intent.action == "toggle_invisible":
                        self.toggle_invisibility(source="Voice Command")
                        msg = "Toggled invisibility mode"
                        spoken_confirm = ""
                    elif intent.action == "invisible_on":
                        self.set_invisible(True, source="Voice Command")
                        msg = "Invisibility mode activated"
                        spoken_confirm = ""
                    elif intent.action == "invisible_off":
                        self.set_invisible(False, source="Voice Command")
                        msg = "Invisibility mode deactivated"
                        spoken_confirm = ""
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
                    else:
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
            except Exception:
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
        """Emergency/manual stop for active operations."""
        self._cancel_speech()
        self._last_gesture = "Idle (Stopped)"
        msg = self.executor.stop_operation() if self._os_control_enabled else "Halted active preview operations"
        self.system_stopped.emit()
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="Stop Control",
                action=msg,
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

        # Fixed web/browser/edit phrases for the offline SAPI grammar (free-form search needs Google Speech)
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
            self.mappings_changed.emit()

    def add_mapping(self, mapping: CommandMapping) -> None:
        self.mappings.append(mapping)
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
            self.mappings_changed.emit()

    # --- Settings ---

    def update_settings(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if hasattr(self.settings, key):
                setattr(self.settings, key, value)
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
