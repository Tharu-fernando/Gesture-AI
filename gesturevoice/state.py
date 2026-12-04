"""Central reactive state and Qt signal bus for GestureVoice frontend.

Future AI backend modules (e.g., MediaPipe hand tracker, Whisper/SpeechRecognition,
PyAutoGUI executor) can emit into or subscribe to AppController without changing UI code.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from gesturevoice.models import ActivityEvent, AppSettings, CommandMapping, default_mappings


class AppController(QObject):
    """Coordinates state across Dashboard, Views, Camera, Voice, and Floating HUD."""

    # Modality & lifecycle signals
    camera_enabled_changed = Signal(bool)
    camera_status_changed = Signal(str, bool)      # (status_text, is_live)
    gesture_enabled_changed = Signal(bool)
    gesture_paused_changed = Signal(bool)
    voice_enabled_changed = Signal(bool)

    # Detection & execution signals (mocked now; ready for real AI backend later)
    gesture_detected = Signal(str, str, float)     # (gesture_id, label, confidence)
    voice_command_detected = Signal(str, str, float)  # (transcript, action, confidence)
    system_stopped = Signal()
    screenshot_flash = Signal()

    # Data & configuration signals
    activity_logged = Signal(object)               # ActivityEvent
    mappings_changed = Signal()
    settings_changed = Signal(object)              # AppSettings
    hud_mode_requested = Signal(bool)              # True -> show mini HUD, False -> main dashboard

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings = AppSettings()
        self.mappings: list[CommandMapping] = default_mappings()
        self.events: list[ActivityEvent] = []

        self._camera_enabled: bool = True
        self._camera_live: bool = False
        self._gesture_enabled: bool = True
        self._gesture_paused: bool = False
        self._voice_enabled: bool = True
        self._last_gesture: str = "Idle"
        self._last_voice: str = "Listening..."
        self._command_count: int = 0

    # --- Properties ---

    @property
    def camera_enabled(self) -> bool:
        return self._camera_enabled

    @property
    def camera_live(self) -> bool:
        return self._camera_live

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

    # --- Simulated / AI Trigger Entrypoints ---

    def trigger_gesture(self, gesture_id: str, confidence: float = 0.96) -> None:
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

        # Open Palm toggles pause/resume safely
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

        self._last_gesture = f"{mapping.trigger} → {mapping.action}"
        self._command_count += 1
        self.gesture_detected.emit(gesture_id, mapping.trigger, confidence)
        self.log_event(
            ActivityEvent.create(
                modality="gesture",
                trigger=mapping.trigger,
                action=f"[Simulated] {mapping.action}",
                confidence=confidence,
                status="executed",
            )
        )

    def trigger_voice_command(self, transcript: str, confidence: float = 0.94) -> None:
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

        lower = cleaned.lower()
        matched_mapping: CommandMapping | None = None
        for m in self.mappings:
            if m.modality != "voice" or not m.enabled:
                continue
            phrase = m.trigger.lower().replace("say ", "").strip('"').strip("'")
            if phrase in lower or lower in phrase:
                matched_mapping = m
                break

        self._last_voice = f'"{cleaned}"'
        self._command_count += 1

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
            self._last_gesture = "Stopped"
            self.voice_command_detected.emit(cleaned, matched_mapping.action, confidence)
            self.system_stopped.emit()
            self.log_event(
                ActivityEvent.create(
                    modality="voice",
                    trigger=f'"{cleaned}"',
                    action="[Simulated] Stopped current operation",
                    confidence=confidence,
                    status="stopped",
                )
            )
            return

        if matched_mapping.id == "v_screenshot":
            self.screenshot_flash.emit()

        self.voice_command_detected.emit(cleaned, matched_mapping.action, confidence)
        self.log_event(
            ActivityEvent.create(
                modality="voice",
                trigger=f'"{cleaned}"',
                action=f"[Simulated] {matched_mapping.action}",
                confidence=confidence,
                status="executed",
            )
        )

    def trigger_fusion_demo(self) -> None:
        """Simulate camera + voice working together simultaneously."""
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
        self.voice_command_detected.emit("Take a screenshot", "Fusion capture at cursor region", 0.95)
        self.screenshot_flash.emit()
        self.log_event(
            ActivityEvent.create(
                modality="fusion",
                trigger='Index Finger + "Take a screenshot"',
                action="[Simulated] Captured targeted screen region",
                confidence=0.96,
                status="executed",
            )
        )

    def stop_all_operations(self) -> None:
        """Emergency/manual stop for active simulated actions."""
        self._last_gesture = "Idle (Stopped)"
        self.system_stopped.emit()
        self.log_event(
            ActivityEvent.create(
                modality="system",
                trigger="Stop Control",
                action="Halted active operations",
                confidence=1.0,
                status="stopped",
            )
        )

    # --- Mapping CRUD ---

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

    # --- Activity Log ---

    def log_event(self, event: ActivityEvent) -> None:
        self.events.insert(0, event)
        if len(self.events) > 100:
            self.events.pop()
        self.activity_logged.emit(event)

    def clear_events(self) -> None:
        self.events.clear()
