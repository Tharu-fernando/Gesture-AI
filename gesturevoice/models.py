"""Data models and default gesture/voice command mappings for GestureVoice."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

Modality = Literal["gesture", "voice", "fusion", "system"]
VoiceActivationMode = Literal["push_to_talk", "wake_word", "always_listening"]
VALID_VOICE_ACTIVATION_MODES: tuple[str, ...] = ("push_to_talk", "wake_word", "always_listening")
VoiceEngineMode = Literal["offline_private", "offline_then_online_backup"]
VALID_VOICE_ENGINE_MODES: tuple[str, ...] = ("offline_private", "offline_then_online_backup")
DEFAULT_PTT_HOTKEY: str = "Ctrl+Alt+Space"
DEFAULT_STOP_HOTKEY: str = "Ctrl+Alt+X"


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
    cursor_speed: int = 65                 # 10-100 (touchpad-style cursor speed & acceleration)
    cursor_precision: int = 60             # 10-100 (micro-movement steadiness & standstill stability)
    pinch_sensitivity: int = 65            # 10-100 (pinch click/drag/right-click sensitivity)
    scroll_speed: int = 60                 # 10-100 (two-finger scroll velocity)
    mediapipe_model_path: str = ""
    voice_language: str = "English (US)"
    voice_engine_mode: VoiceEngineMode = "offline_private"       # Offline-first private default!
    online_backup_consented: bool = False                        # Must explicitly consent before any online backup
    online_backup_provider: str = "OpenAI Whisper API"           # Official API using user's own CredMan key
    offline_migration_notice_shown: bool = False                 # One-time notice after migrating off Google-first
    voice_activation_mode: VoiceActivationMode = "push_to_talk"  # Privacy-first default!
    ptt_hotkey: str = DEFAULT_PTT_HOTKEY
    stop_hotkey: str = DEFAULT_STOP_HOTKEY             # Global emergency stop hotkey (safe across all apps)
    hud_pos_x: int = -1                                # Saved Mini HUD X position (-1 = default top-right)
    hud_pos_y: int = -1                                # Saved Mini HUD Y position (-1 = default top-right)
    hud_expanded: bool = False                         # Compact pill by default with expand option
    wake_word_enabled: bool = False        # Legacy mirror of (voice_activation_mode == "wake_word")
    wake_word: str = "Hey GestureVoice"
    voice_confidence_threshold: int = 70   # 1-100
    fusion_mode: str = "Simultaneous (Camera + Voice)"
    hud_opacity: int = 92                  # 50-100
    small_hand_boost: bool = True          # zoomed re-detection for small / far hands
    natural_swipe: bool = False            # True: content follows the hand (touchscreen style)
    draw_mode: str = "Auto (when Paint is active)"   # | "Always on" | "Off"
    web_search_engine: str = "Google"
    web_browser: str = "Google Chrome"    # falls back to the system default if Chrome isn't installed
    ai_provider: str = "Auto (DeepSeek / Anthropic)"   # | "DeepSeek (deepseek-chat)" | "Anthropic (Claude)"
    ai_assistant: str = "DeepSeek"
    ai_answer_mode: str = "Speak answer only"          # | "Open chat + speak answer" | "Open chat only"
    ai_city: str = ""                                  # optional, improves weather / local answers
    speech_rate: int = 0                               # -10 (slow) .. 10 (fast) Windows voice speed
    speak_confirmations: bool = True                   # speak back what the assistant did after voice commands
    audio_enhancement_enabled: bool = True             # Master internal audio enhancement (Voice Commands/STT)
    audio_noise_suppression: bool = True               # Background noise removal & mic noise suppression
    audio_keyboard_reduction: bool = True              # Mechanical keyboard transient suppression + VAD guard
    audio_voice_clarity: bool = True                   # High-pass + speech presence EQ + soft limiter
    mic_device_name: str = ""                          # Empty = Auto (best WASAPI physical mic)
    virtual_mic_enabled: bool = False                  # Independent external Virtual Microphone output toggle
    virtual_audio_output_device: str = ""              # Virtual playback endpoint (e.g. VB-CABLE 'CABLE Input')
    # Persisted AI Background Studio & Natural Match settings (restored across camera & app restarts)
    bg_mode: str = "none"                              # "none" | "blur" | "image" | "video" | "remove"
    bg_blur_strength: str = "medium"                   # "low" | "medium" | "strong"
    bg_source_path: str = ""                           # Saved image/video background path
    bg_remove_r: int = 11                              # Fallback RGB for Remove BG mode
    bg_remove_g: int = 17
    bg_remove_b: int = 32
    bg_natural_match: bool = True                      # "Natural Match" switch (ON by default)
    bg_natural_match_strength: int = 65                # 0-100 Natural Match strength
    bg_match_soften: bool = True                       # Advanced: subtle BG micro-softening
    bg_match_noise: bool = True                        # Advanced: camera noise matching
    bg_edge_refine: bool = True                        # Advanced: full-res guided edge refinement
    bg_decontaminate: bool = True                      # Advanced: edge colour spill removal
    bg_auto_quality: bool = True                       # Advanced: auto lower quality on slow PC
    # Persisted AI Auto Framing settings (strictly OFF by default; restored on restart)
    af_enabled: bool = False
    af_mode: str = "manual"                            # "manual" | "smart" | "single" | "group"
    af_face_centering: bool = True
    af_max_zoom: float = 1.6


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
            trigger="Quick Double-Pinch",
            action="Double-click (Open folder / app)",
            description="Pinch thumb and index finger twice quickly to double-click and open Desktop or Explorer folders.",
            category="Cursor",
            enabled=True,
            hotkey_hint="",
        ),
        CommandMapping(
            id="g_right_click",
            modality="gesture",
            trigger="Thumb + Middle Pinch",
            action="Right-click (Context menu)",
            description="Pinch thumb and middle finger together for an instant right-click context menu.",
            category="Cursor",
            enabled=True,
            hotkey_hint="",
        ),
        CommandMapping(
            id="g_pinch_drag",
            modality="gesture",
            trigger="Pinch, Hold & Move",
            action="Drag and drop",
            description="Pinch thumb and index finger, hold while moving your hand to drag, and release to drop.",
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
            id="g_two_fingers_side",
            modality="gesture",
            trigger="Two Fingers Sideways Swipe",
            action="Scroll left / right",
            description="Hold index and middle fingers up and slide them left or right to scroll sideways "
            "(timelines, wide pages, image galleries). The first movement locks the direction.",
            category="Navigation",
            enabled=True,
            hotkey_hint="",
        ),
        CommandMapping(
            id="g_draw_pen",
            modality="gesture",
            trigger="Pinch & Hold (Draw Mode)",
            action="Draw in MS Paint (pen down)",
            description="In Draw Mode (auto when Paint is active): point to move the pen without drawing, "
            "pinch thumb + index and hold while moving to draw, open fingers to lift the pen.",
            category="Drawing",
            enabled=True,
            hotkey_hint="",
        ),
        CommandMapping(
            id="g_draw_undo",
            modality="gesture",
            trigger="Three Fingers Hold (Draw Mode)",
            action="Undo last stroke (Ctrl+Z)",
            description="In Draw Mode, hold index + middle + ring fingers up for ~0.4s to undo the last stroke.",
            category="Drawing",
            enabled=True,
            hotkey_hint="",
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
        CommandMapping(
            id="g_both_hands_vanish",
            modality="gesture",
            trigger="Both Hands Raised",
            action="Disappear / Reappear on camera (Invisibility Cloak)",
            description="Show both hands for ~0.45s to smoothly vanish into your captured empty-room background. "
            "Click 'Capture BG' first and step aside for 3 seconds for the cleanest invisibility effect.",
            category="Camera",
            enabled=True,
            hotkey_hint="",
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
        CommandMapping(
            id="v_web_search",
            modality="voice",
            trigger='Say "Search for …"',
            action="Searches the web in your browser",
            description='e.g. "Search for pizza near me", "Search YouTube for lo-fi music", "Google weather '
            'tomorrow", "Play cooking videos on YouTube". Engine & browser are set in Settings → Web.',
            category="Web",
            enabled=True,
        ),
        CommandMapping(
            id="v_open_website",
            modality="voice",
            trigger='Say "Open YouTube" / "Go to …"',
            action="Opens a website",
            description='e.g. "Open YouTube", "Go to GitHub", "Open Gmail", "Go to bbc.co.uk".',
            category="Web",
            enabled=True,
        ),
        CommandMapping(
            id="v_browser_nav",
            modality="voice",
            trigger='Say "Go back" / "New tab" / "Refresh"',
            action="Browses the active browser window",
            description='Go back, Go forward, Refresh, New tab, Close tab, Next tab, Previous tab, '
            'Scroll down / up, Go to top / bottom, Zoom in / out, Full screen.',
            category="Web",
            enabled=True,
        ),
        CommandMapping(
            id="v_ask_ai",
            modality="voice",
            trigger='Say "Ask ChatGPT …" / "… using ChatGPT"',
            action="Asks ChatGPT (or Claude / Perplexity / Copilot) and shows the answer",
            description='e.g. "Tell me today\'s weather using ChatGPT", "Ask ChatGPT for a pasta recipe", '
            '"Ask Claude to explain black holes", "Ask AI …" (uses the assistant chosen in Settings → Web).',
            category="Web",
            enabled=True,
        ),
        CommandMapping(
            id="v_open_app",
            modality="voice",
            trigger='Say "Open <any app>"',
            action="Launches any installed app",
            description='e.g. "Open Spotify", "Open Word", "Launch Calculator", "Open Settings" — found from '
            "your Start menu, no mapping needed. If no app matches, it searches the web instead.",
            category="Apps",
            enabled=True,
        ),
        CommandMapping(
            id="v_youtube_smart",
            modality="voice",
            trigger='Say "Search videos on YouTube about …"',
            action="Opens YouTube channel, plays video, or searches YouTube",
            description='Smart YouTube assistant: e.g. "Search videos on YouTube about BroCode" opens the Bro Code '
            'YouTube channel directly; "Play lo-fi music on YouTube" opens the top video directly.',
            category="Web",
            enabled=True,
        ),
        CommandMapping(
            id="v_system_smart",
            modality="voice",
            trigger='Say "Volume up" / "Open Downloads" / "Type …"',
            action="Controls volume, windows, folders & voice typing",
            description='Volume up/down, Mute, Next/Previous song, Minimize/Maximize/Close/Switch window, '
            'Show desktop, Open Downloads/Documents/Desktop folder, Type <text>.',
            category="System",
            enabled=True,
        ),
        CommandMapping(
            id="v_smart_qa",
            modality="voice",
            trigger='Ask any question (e.g. "What time is it", "Who is …")',
            action="Understands & answers aloud (no random web search)",
            description="Answers time, date, math, live weather, and general knowledge aloud using Claude AI "
            "(if API key is set) or free Wikipedia/DuckDuckGo/weather lookup.",
            category="AI",
            enabled=True,
        ),
        CommandMapping(
            id="v_catch_all",
            modality="voice",
            trigger="Say anything else (Catch-all web search)",
            action="Fallback Google search for unrecognized speech",
            description="Disabled by default so unrecognized speech does not open random browser tabs. "
            "Enable only if you want any unrecognized phrase sent to Google Search.",
            category="Web",
            enabled=False,
        ),
        CommandMapping(
            id="v_open_paint",
            modality="voice",
            trigger='Say "Open Paint"',
            action="Opens MS Paint (Draw Mode)",
            description="Launches Microsoft Paint; Draw Mode gestures switch on while Paint is the active window.",
            category="Drawing",
            enabled=True,
        ),
        CommandMapping(
            id="v_edit_cmds",
            modality="voice",
            trigger='Say "Undo" / "Bigger brush" / "Save drawing"',
            action="Editing & Paint shortcuts",
            description="Undo, Redo, Bigger brush, Smaller brush, Save drawing, Select all, Copy, Paste "
            "(sent to the active window).",
            category="Drawing",
            enabled=True,
        ),
    ]


# Voice mappings handled by the natural-language intent parser rather than a literal phrase
INTENT_VOICE_MAPPINGS = {
    "v_web_search",
    "v_open_website",
    "v_browser_nav",
    "v_edit_cmds",
    "v_ask_ai",
    "v_open_app",
    "v_youtube_smart",
    "v_system_smart",
    "v_smart_qa",
    "v_catch_all",
}
