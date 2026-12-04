"""Data models and default gesture/voice command mappings for GestureVoice."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

Modality = Literal["gesture", "voice", "fusion", "system"]


@dataclass
class CommandMapping:
    """Represents a mapped hand gesture or voice command and its computer action."""

    id: str
    modality: Literal["gesture", "voice"]
    trigger: str
    action: str
    description: str
    category: str = "General"
    enabled: bool = True
    hotkey_hint: str = ""


@dataclass
class ActivityEvent:
    """Single event entry shown in the live multimodal activity feed."""

    timestamp: str
    modality: Modality
    trigger: str
    action: str
    confidence: float = 0.96
    status: Literal["executed", "paused", "stopped", "info"] = "executed"

    @classmethod
    def create(
        cls,
        modality: Modality,
        trigger: str,
        action: str,
        confidence: float = 0.96,
        status: Literal["executed", "paused", "stopped", "info"] = "executed",
    ) -> "ActivityEvent":
        now = datetime.now().strftime("%H:%M:%S")
        return cls(
            timestamp=now,
            modality=modality,
            trigger=trigger,
            action=action,
            confidence=confidence,
            status=status,
        )


@dataclass
class AppSettings:
    """User-configurable frontend & AI backend settings."""

    camera_index: int = 0
    mirror_camera: bool = True
    show_overlay_hud: bool = True
    gesture_sensitivity: int = 75          # 1-100
    cursor_smoothing: int = 60             # 1-100
    mediapipe_model_path: str = ""
    voice_language: str = "English (US)"
    voice_engine_mode: str = "Auto (Google + Offline SAPI)"
    wake_word_enabled: bool = False
    wake_word: str = "Hey GestureVoice"
    voice_confidence_threshold: int = 70   # 1-100
    fusion_mode: str = "Simultaneous (Camera + Voice)"
    hud_opacity: int = 92                  # 50-100


def default_mappings() -> list[CommandMapping]:
    """Return the built-in GestureVoice gesture and voice command mappings."""
    return [
        # --- Hand Gestures ---
        CommandMapping(
            id="g_index_move",
            modality="gesture",
            trigger="Index Finger",
            action="Move mouse cursor",
            description="Track index fingertip to smoothly guide the pointer across the screen.",
            category="Cursor",
            enabled=True,
            hotkey_hint="1",
        ),
        CommandMapping(
            id="g_pinch_click",
            modality="gesture",
            trigger="Thumb + Index Pinch",
            action="Mouse click (pinch twice to open folders)",
            description="Pinch thumb and index finger once to click, or twice quickly to double-click Desktop/Explorer folders.",
            category="Cursor",
            enabled=True,
            hotkey_hint="2",
        ),
        CommandMapping(
            id="g_double_click",
            modality="gesture",
            trigger="Thumb + Middle Pinch",
            action="Double-click (Open folder / app)",
            description="Pinch thumb and middle finger together to immediately double-click and open Desktop or Explorer folders.",
            category="Cursor",
            enabled=True,
            hotkey_hint="",
        ),
        CommandMapping(
            id="g_two_fingers_up",
            modality="gesture",
            trigger="Two Fingers Upward",
            action="Scroll up",
            description="Raise and slide index and middle fingers upward to scroll the active window.",
            category="Navigation",
            enabled=True,
            hotkey_hint="3",
        ),
        CommandMapping(
            id="g_open_palm",
            modality="gesture",
            trigger="Open Palm",
            action="Pause / Resume gesture control",
            description="Hold an open palm facing the camera to safely pause or resume hand tracking.",
            category="Safety",
            enabled=True,
            hotkey_hint="4",
        ),
        # --- Voice Commands ---
        CommandMapping(
            id="v_open_chrome",
            modality="voice",
            trigger='Say "Open Chrome"',
            action="Opens Google Chrome",
            description="Launches or focuses the Google Chrome browser window.",
            category="Apps",
            enabled=True,
            hotkey_hint="5",
        ),
        CommandMapping(
            id="v_screenshot",
            modality="voice",
            trigger='Say "Take a screenshot"',
            action="Captures the screen",
            description="Captures the current desktop view and saves it to Pictures/Screenshots.",
            category="System",
            enabled=True,
            hotkey_hint="6",
        ),
        CommandMapping(
            id="v_play_music",
            modality="voice",
            trigger='Say "Play music"',
            action="Opens music player",
            description="Launches your default music player and resumes playback.",
            category="Media",
            enabled=True,
            hotkey_hint="7",
        ),
        CommandMapping(
            id="v_stop",
            modality="voice",
            trigger='Say "Stop"',
            action="Stops the current operation",
            description="Immediately halts the running gesture or voice-triggered operation.",
            category="Safety",
            enabled=True,
            hotkey_hint="8",
        ),
    ]
