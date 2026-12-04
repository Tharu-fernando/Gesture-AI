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
from gesturevoice.services.ai_answer import AIAnswerError, ask_claude, has_credentials, load_saved_key, save_key
from gesturevoice.services.gesture_engine import HandTrackingResult
from gesturevoice.services.speech_output import SpeechOutput
from gesturevoice.services.system_executor import SystemExecutor
from gesturevoice.services.voice_intents import (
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

    # Live AI detection & execution signals
    hand_tracked = Signal(object)                      # HandTrackingResult
    gesture_detected = Signal(str, str, float)         # (gesture_id, label, confidence)
    voice_command_detected = Signal(str, str, float)   # (transcript, action, confidence)
    system_stopped = Signal()
    screenshot_flash = Signal()
    ai_answer_ready = Signal(int, str, str, bool)      # (request_id, question, answer, ok) from worker thread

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
        self._ai_request_id: int = 0
        self.ai_answer_ready.connect(self._on_ai_answer)

        self._camera_enabled: bool = True
        self._camera_live: bool = False
        self._voice_live: bool = False
        self._gesture_enabled: bool = True
        self._gesture_paused: bool = False
        self._voice_enabled: bool = True
        self._os_control_enabled: bool = True          # Real OS mouse/scroll/apps/screenshot execution
        self._speech_active: bool = False
        self._gesture_busy: bool = False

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

    def _run_voice_intent(
        self, spoken: str, intent: VoiceIntent, confidence: float, source_backend: str
    ) -> None:
        self._last_voice = f'"{spoken}"'
        self._command_count += 1

        mode = self.settings.ai_answer_mode.lower()
        speak_answer = intent.kind == "ai_ask" and "speak" in mode
        open_chat = intent.kind != "ai_ask" or "open chat" in mode
        if speak_answer:
            self._ask_ai_async(intent.query)

        if not open_chat:
            msg = f'Asking Claude: "{intent.query}" (answer will be spoken)'
        elif self._os_control_enabled:
            try:
                if intent.kind in ("search", "open_site", "ai_ask"):
                    # ChatGPT / Claude may only pre-fill the question: auto-press Enter once loaded
                    submit_title = intent.engine if intent.kind == "ai_ask" and intent.engine in ("ChatGPT", "Claude") else ""
                    opened = self.executor.open_url(intent.url, self.settings.web_browser, submit_title)
                    msg = f"{intent.label} ({opened.lower()})"
                elif intent.kind == "browser":
                    msg = self.executor.browser_action(intent.action)
                else:
                    msg = self.executor.edit_action(intent.action)
            except Exception as exc:
                msg = f"Execution error: {exc}"
        else:
            msg = f"[Preview] {intent.label}"
        if speak_answer and open_chat:
            msg += " — spoken answer coming from Claude"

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

    # --- Catch-all: any phrase without a mapping ---

    def _handle_unmapped(self, spoken: str, confidence: float, source_backend: str) -> bool:
        """'Open <app>' launches any installed app; anything else becomes a live web search."""
        if is_filler(spoken):
            return False

        app_name = parse_open_app(spoken)
        app_map = self.find_mapping("v_open_app")
        if app_name and app_map is not None and app_map.enabled:
            if not self._os_control_enabled:
                msg = f"[Preview] Open app: {app_name}"
            else:
                msg = self.executor.open_app(app_name) or ""
            if msg:
                self._log_catch_all(spoken, msg, confidence, source_backend)
                return True
            # No such app installed -> fall through and search the web for it

        search_map = self.find_mapping("v_catch_all")
        if search_map is None or not search_map.enabled:
            return False

        # Debounce: the same phrase twice within 4s (repeat recognitions) opens only one tab
        key = spoken.strip().lower()
        now = time.perf_counter()
        if key == getattr(self, "_last_catch_all", ("", 0.0))[0] and now - self._last_catch_all[1] < 4.0:
            return True
        self._last_catch_all = (key, now)

        intent = catch_all_search(spoken, self.settings.web_search_engine, self.settings.ai_city)
        if self._os_control_enabled:
            try:
                opened = self.executor.open_url(intent.url, self.settings.web_browser)
                msg = f"{intent.label} ({opened.lower()})"
            except Exception as exc:
                msg = f"Execution error: {exc}"
        else:
            msg = f"[Preview] {intent.label}"

        # Questions also get a spoken answer when an API key is available (silently skipped otherwise)
        if (
            looks_like_question(spoken)
            and "speak" in self.settings.ai_answer_mode.lower()
            and has_credentials(self._ai_key)
        ):
            self._ask_ai_async(spoken)
            msg += " — spoken answer coming from Claude"

        self._log_catch_all(spoken, msg, confidence, source_backend)
        return True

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

    # --- Spoken AI answers ---

    @property
    def ai_key_saved(self) -> bool:
        return bool(self._ai_key)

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

    def _ask_ai_async(self, question: str) -> None:
        self._ai_request_id += 1
        request_id = self._ai_request_id
        key, city = self._ai_key, self.settings.ai_city

        def _work() -> None:
            try:
                answer, ok = ask_claude(question, api_key=key, city=city), True
            except AIAnswerError as exc:
                answer, ok = str(exc), False
            except Exception:
                answer, ok = "Sorry, something went wrong while getting the answer.", False
            self.ai_answer_ready.emit(request_id, question, answer, ok)  # queued to the GUI thread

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
                trigger=f'Claude answer to "{question}"',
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
