"""Natural-language voice intent parser for intelligent desktop control, YouTube, web, and Q&A.

Turns natural human speech such as:
- "search videos on youtube about brocode" -> youtube_smart ("brocode" -> resolves Bro Code channel!)
- "open brocode youtube channel"           -> youtube_channel ("brocode")
- "play python tutorial on youtube"        -> youtube_play ("python tutorial")
- "open my downloads folder"               -> open_folder ("downloads")
- "turn up the volume" / "minimize window" -> system ("volume_up" / "minimize_window")
- "type hello world"                       -> type_text ("hello world")
- "what is the weather in colombo"         -> question (answered aloud, no random Google tab!)
into a structured `VoiceIntent` that `AppController` & `SystemExecutor` execute and confirm aloud.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

IntentKind = Literal[
    "search",
    "open_site",
    "browser",
    "edit",
    "ai_ask",
    "youtube_smart",
    "youtube_channel",
    "youtube_play",
    "open_folder",
    "system",
    "type_text",
    "question",
]

# AI assistants that accept a question in the URL and answer it straight away
AI_ASSISTANTS: dict[str, tuple[str, str]] = {
    "deepseek": ("DeepSeek", "https://chat.deepseek.com/"),
    "chatgpt": ("ChatGPT", "https://chatgpt.com/?q={q}"),
    "claude": ("Claude", "https://claude.ai/new?q={q}"),
    "perplexity": ("Perplexity", "https://www.perplexity.ai/search?q={q}"),
    "copilot": ("Copilot", "https://copilot.microsoft.com/?q={q}"),
}
_AI_NAMES = "|".join(AI_ASSISTANTS)

# Common speech-to-text spellings of "ChatGPT"
_CHATGPT_VARIANTS = re.compile(
    r"\b(?:chat|chad|chap|chart|charge|jet|chatty|check)\s*-?\s*(?:g\s*p\s*t|gbt|gpd|gpt|bt|pt|cpt|gtp)\b|\bchatgbt\b|\bchatgpd\b"
)

# Spoken website name -> (display name, URL)
WEBSITES: dict[str, tuple[str, str]] = {
    "youtube": ("YouTube", "https://www.youtube.com"),
    "google": ("Google", "https://www.google.com"),
    "gmail": ("Gmail", "https://mail.google.com"),
    "google drive": ("Google Drive", "https://drive.google.com"),
    "drive": ("Google Drive", "https://drive.google.com"),
    "google maps": ("Google Maps", "https://www.google.com/maps"),
    "maps": ("Google Maps", "https://www.google.com/maps"),
    "google docs": ("Google Docs", "https://docs.google.com"),
    "google translate": ("Google Translate", "https://translate.google.com"),
    "translate": ("Google Translate", "https://translate.google.com"),
    "github": ("GitHub", "https://github.com"),
    "stack overflow": ("Stack Overflow", "https://stackoverflow.com"),
    "stackoverflow": ("Stack Overflow", "https://stackoverflow.com"),
    "wikipedia": ("Wikipedia", "https://www.wikipedia.org"),
    "facebook": ("Facebook", "https://www.facebook.com"),
    "instagram": ("Instagram", "https://www.instagram.com"),
    "twitter": ("X (Twitter)", "https://x.com"),
    "x": ("X (Twitter)", "https://x.com"),
    "linkedin": ("LinkedIn", "https://www.linkedin.com"),
    "reddit": ("Reddit", "https://www.reddit.com"),
    "whatsapp": ("WhatsApp Web", "https://web.whatsapp.com"),
    "whatsapp web": ("WhatsApp Web", "https://web.whatsapp.com"),
    "netflix": ("Netflix", "https://www.netflix.com"),
    "amazon": ("Amazon", "https://www.amazon.com"),
    "spotify": ("Spotify Web", "https://open.spotify.com"),
    "outlook": ("Outlook", "https://outlook.live.com"),
    "chatgpt": ("ChatGPT", "https://chatgpt.com"),
    "chat gpt": ("ChatGPT", "https://chatgpt.com"),
    "deepseek": ("DeepSeek", "https://chat.deepseek.com"),
    "deep seek": ("DeepSeek", "https://chat.deepseek.com"),
    "claude": ("Claude", "https://claude.ai"),
    "news": ("Google News", "https://news.google.com"),
    "google news": ("Google News", "https://news.google.com"),
}

# Site-specific search URL templates ({q} = URL-encoded query)
SITE_SEARCH: dict[str, tuple[str, str]] = {
    "google": ("Google", "https://www.google.com/search?q={q}"),
    "bing": ("Bing", "https://www.bing.com/search?q={q}"),
    "duckduckgo": ("DuckDuckGo", "https://duckduckgo.com/?q={q}"),
    "duck duck go": ("DuckDuckGo", "https://duckduckgo.com/?q={q}"),
    "youtube": ("YouTube", "https://www.youtube.com/results?search_query={q}"),
    "wikipedia": ("Wikipedia", "https://en.wikipedia.org/w/index.php?search={q}"),
    "amazon": ("Amazon", "https://www.amazon.com/s?k={q}"),
    "github": ("GitHub", "https://github.com/search?q={q}"),
    "stack overflow": ("Stack Overflow", "https://stackoverflow.com/search?q={q}"),
    "stackoverflow": ("Stack Overflow", "https://stackoverflow.com/search?q={q}"),
    "reddit": ("Reddit", "https://www.reddit.com/search/?q={q}"),
    "maps": ("Google Maps", "https://www.google.com/maps/search/{q}"),
    "google maps": ("Google Maps", "https://www.google.com/maps/search/{q}"),
    "images": ("Google Images", "https://www.google.com/search?tbm=isch&q={q}"),
    "google images": ("Google Images", "https://www.google.com/search?tbm=isch&q={q}"),
    "news": ("Google News", "https://news.google.com/search?q={q}"),
    "spotify": ("Spotify", "https://open.spotify.com/search/{q}"),
}

SEARCH_ENGINES: dict[str, str] = {
    "Google": "https://www.google.com/search?q={q}",
    "Bing": "https://www.bing.com/search?q={q}",
    "DuckDuckGo": "https://duckduckgo.com/?q={q}",
    "YouTube": "https://www.youtube.com/results?search_query={q}",
}

BROWSER_COMMANDS: dict[str, str] = {
    "go back": "back",
    "back": "back",
    "previous page": "back",
    "go forward": "forward",
    "forward": "forward",
    "next page": "forward",
    "refresh": "refresh",
    "reload": "refresh",
    "refresh page": "refresh",
    "reload page": "refresh",
    "refresh the page": "refresh",
    "new tab": "new_tab",
    "open new tab": "new_tab",
    "open a new tab": "new_tab",
    "close tab": "close_tab",
    "close this tab": "close_tab",
    "close the tab": "close_tab",
    "next tab": "next_tab",
    "switch tab": "next_tab",
    "previous tab": "prev_tab",
    "last tab": "prev_tab",
    "scroll down": "page_down",
    "page down": "page_down",
    "scroll up": "page_up",
    "page up": "page_up",
    "go to top": "top",
    "top of page": "top",
    "go to bottom": "bottom",
    "bottom of page": "bottom",
    "zoom in": "zoom_in",
    "zoom out": "zoom_out",
    "reset zoom": "zoom_reset",
    "full screen": "fullscreen",
    "fullscreen": "fullscreen",
}

EDIT_COMMANDS: dict[str, str] = {
    "undo": "undo",
    "undo that": "undo",
    "redo": "redo",
    "redo that": "redo",
    "bigger brush": "brush_bigger",
    "thicker brush": "brush_bigger",
    "increase brush size": "brush_bigger",
    "smaller brush": "brush_smaller",
    "thinner brush": "brush_smaller",
    "decrease brush size": "brush_smaller",
    "save drawing": "save",
    "save file": "save",
    "save picture": "save",
    "select all": "select_all",
    "copy": "copy",
    "paste": "paste",
}

# Natural OS / Window / Volume / Media controls
SYSTEM_COMMANDS: dict[str, tuple[str, str]] = {
    "volume up": ("volume_up", "Turned volume up"),
    "increase volume": ("volume_up", "Turned volume up"),
    "increase the volume": ("volume_up", "Turned volume up"),
    "turn up volume": ("volume_up", "Turned volume up"),
    "turn up the volume": ("volume_up", "Turned volume up"),
    "make it louder": ("volume_up", "Turned volume up"),
    "louder": ("volume_up", "Turned volume up"),
    "volume down": ("volume_down", "Turned volume down"),
    "decrease volume": ("volume_down", "Turned volume down"),
    "decrease the volume": ("volume_down", "Turned volume down"),
    "turn down volume": ("volume_down", "Turned volume down"),
    "turn down the volume": ("volume_down", "Turned volume down"),
    "make it quieter": ("volume_down", "Turned volume down"),
    "quieter": ("volume_down", "Turned volume down"),
    "mute": ("mute", "Toggled mute"),
    "mute audio": ("mute", "Toggled mute"),
    "mute volume": ("mute", "Toggled mute"),
    "mute sound": ("mute", "Toggled mute"),
    "unmute": ("mute", "Toggled mute"),
    "pause music": ("pause_media", "Paused media playback"),
    "pause video": ("pause_media", "Paused media playback"),
    "resume music": ("pause_media", "Resumed media playback"),
    "next song": ("next_track", "Skipped to next track"),
    "next track": ("next_track", "Skipped to next track"),
    "previous song": ("prev_track", "Went to previous track"),
    "previous track": ("prev_track", "Went to previous track"),
    "minimize window": ("minimize_window", "Minimized the active window"),
    "minimize this window": ("minimize_window", "Minimized the active window"),
    "minimize": ("minimize_window", "Minimized the active window"),
    "maximize window": ("maximize_window", "Maximized the active window"),
    "maximize this window": ("maximize_window", "Maximized the active window"),
    "maximize": ("maximize_window", "Maximized the active window"),
    "close window": ("close_window", "Closed the active window"),
    "close this window": ("close_window", "Closed the active window"),
    "close app": ("close_window", "Closed the active window"),
    "switch window": ("switch_window", "Switched window"),
    "next window": ("switch_window", "Switched window"),
    "show desktop": ("show_desktop", "Showing desktop"),
    "go to desktop": ("show_desktop", "Showing desktop"),
    "minimize all windows": ("show_desktop", "Showing desktop"),
    "lock screen": ("lock_screen", "Locked the screen"),
    "lock my computer": ("lock_screen", "Locked the screen"),
    "lock pc": ("lock_screen", "Locked the screen"),
    "capture background": ("capture_bg", "Starting 3 second empty room background capture"),
    "capture the background": ("capture_bg", "Starting 3 second empty room background capture"),
    "capture empty background": ("capture_bg", "Starting 3 second empty room background capture"),
    "capture room background": ("capture_bg", "Starting 3 second empty room background capture"),
    "invisible mode": ("toggle_invisible", "Toggled invisibility mode"),
    "turn on invisible mode": ("invisible_on", "Activating invisibility cloak"),
    "enable invisible mode": ("invisible_on", "Activating invisibility cloak"),
    "make me invisible": ("invisible_on", "Activating invisibility cloak"),
    "disappear": ("invisible_on", "Activating invisibility cloak"),
    "turn off invisible mode": ("invisible_off", "Deactivating invisibility cloak"),
    "disable invisible mode": ("invisible_off", "Deactivating invisibility cloak"),
    "exit invisible mode": ("invisible_off", "Deactivating invisibility cloak"),
    "become visible": ("invisible_off", "Deactivating invisibility cloak"),
    "reappear": ("invisible_off", "Deactivating invisibility cloak"),
    "start virtual camera": ("vcam_on", "Starting Virtual Camera for Discord and video calls"),
    "enable virtual camera": ("vcam_on", "Starting Virtual Camera for Discord and video calls"),
    "stop virtual camera": ("vcam_off", "Stopped Virtual Camera"),
    "disable virtual camera": ("vcam_off", "Stopped Virtual Camera"),
    "open stream window": ("open_stream", "Opened clean Stream Pop-Out window"),
    "stream pop out": ("open_stream", "Opened clean Stream Pop-Out window"),
    "pop out stream": ("open_stream", "Opened clean Stream Pop-Out window"),
    "blur background": ("bg_blur_medium", "Enabled medium AI background blur"),
    "background blur": ("bg_blur_medium", "Enabled medium AI background blur"),
    "low blur": ("bg_blur_low", "Enabled low AI background blur"),
    "medium blur": ("bg_blur_medium", "Enabled medium AI background blur"),
    "strong blur": ("bg_blur_strong", "Enabled strong AI background blur"),
    "remove background": ("bg_remove", "Enabled AI background removal"),
    "reset background": ("bg_reset", "Reset to original camera background"),
    "original background": ("bg_reset", "Reset to original camera background"),
    "clear background": ("bg_reset", "Reset to original camera background"),
    "pause background video": ("bg_video_pause", "Paused background video"),
    "resume background video": ("bg_video_resume", "Resumed background video"),
    "enable auto framing": ("af_enable", "Enabled AI Auto Framing"),
    "turn on auto framing": ("af_enable", "Enabled AI Auto Framing"),
    "disable auto framing": ("af_disable", "Disabled AI Auto Framing"),
    "turn off auto framing": ("af_disable", "Disabled AI Auto Framing"),
    "enable face centering": ("af_center_on", "Enabled Face Centering"),
    "disable face centering": ("af_center_off", "Disabled Face Centering"),
    "enable group mode": ("af_mode_group", "Switched Auto Framing to Group Mode"),
    "enable single person mode": ("af_mode_single", "Switched Auto Framing to Single Person Mode"),
    "enable smart auto mode": ("af_mode_smart", "Switched Auto Framing to Smart Auto Mode"),
    "enable noise suppression": ("audio_enh_on", "Enabled microphone noise suppression"),
    "disable noise suppression": ("audio_enh_off", "Disabled microphone noise suppression"),
}

USER_FOLDERS: dict[str, str] = {
    "desktop": "Desktop",
    "downloads": "Downloads",
    "download": "Downloads",
    "documents": "Documents",
    "document": "Documents",
    "pictures": "Pictures",
    "photos": "Pictures",
    "music": "Music",
    "videos": "Videos",
    "screenshots": "Screenshots",
    "screenshot": "Screenshots",
}

SITE_GRAMMAR_NAMES = [
    "YouTube", "Google", "Gmail", "Google Drive", "Google Maps", "GitHub", "Stack Overflow",
    "Wikipedia", "Facebook", "Instagram", "LinkedIn", "Reddit", "WhatsApp", "Netflix",
    "Amazon", "Outlook", "ChatGPT", "Claude", "News",
]

_FILLER_PREFIX = re.compile(
    r"^(?:(?:please|hey|hi|hello|ok|okay|gesture\s*voice|assistant|"
    r"can you|could you|would you|will you|i want you to|i need you to|now)\s+)+"
)
_FILLER_SUFFIX = re.compile(r"(?:\s+(?:please|for me|right now|now|thanks|thank you))+$")


@dataclass
class VoiceIntent:
    kind: IntentKind
    url: str = ""          # for search / open_site / ai_ask
    label: str = ""        # human-readable description for the activity log
    action: str = ""       # for browser / edit / system / open_folder
    query: str = ""        # raw query, YouTube subject, typed text, or question
    engine: str = ""       # site/engine name used for search


def normalize(text: str) -> str:
    low = text.lower().strip()
    low = low.replace("’", "'")
    low = re.sub(r"[\"“”!?,]+", " ", low)
    low = _CHATGPT_VARIANTS.sub("chatgpt", low)
    low = re.sub(r"\bdeep\s*-?\s*seek\b", "deepseek", low)
    low = re.sub(r"\bco-?pilot\b", "copilot", low)
    low = re.sub(r"\byou\s+tube\b", "youtube", low)
    low = re.sub(r"\s+", " ", low).strip(" .")
    low = _FILLER_PREFIX.sub("", low)
    low = _FILLER_SUFFIX.sub("", low)
    return low.strip()


def _quote(q: str) -> str:
    from urllib.parse import quote_plus

    return quote_plus(q.strip())


def _site_search_url(site: str, query: str) -> tuple[str, str] | None:
    entry = SITE_SEARCH.get(site.strip())
    if entry is None:
        return None
    name, tmpl = entry
    return name, tmpl.format(q=_quote(query))


def _domain_from_speech(name: str) -> str | None:
    cand = re.sub(r"\s+dot\s+", ".", name.strip())
    cand = cand.replace(" ", "")
    if re.fullmatch(r"(?:https?://)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?", cand):
        return cand if cand.startswith("http") else f"https://{cand}"
    return None


def _ai_intent(assistant_key: str, question: str) -> VoiceIntent | None:
    question = question.strip(" .:-")
    question = re.sub(r"^(?:to|about|for|whether|if|that)\s+", "", question)
    if len(question) < 2:
        return None
    name, tmpl = AI_ASSISTANTS[assistant_key]
    return VoiceIntent(
        kind="ai_ask",
        url=tmpl.format(q=_quote(question)),
        query=question,
        engine=name,
        label=f'Asked {name}: "{question}"',
    )


def _parse_youtube_intent(t: str) -> VoiceIntent | None:
    """Understand ANY natural way of asking for YouTube channels, videos, or playback."""
    if "youtube" not in t:
        return None

    # 1. Pure "open youtube" / "go to youtube" -> let open_site handle it
    if re.fullmatch(r"(?:open|go\s+to|goto|launch|visit|show\s+me)\s+(?:the\s+)?youtube(?:\s+(?:website|site|app|homepage))?", t):
        return None

    # 2. Explicit channel request: "open brocode youtube channel" / "go to bro code channel on youtube"
    m = re.match(
        r"^(?:open|go\s+to|goto|show(?:\s+me)?|visit|find|search(?:\s+for)?)\s+(?:the\s+)?(.+?)\s+youtube\s+channel$",
        t,
    )
    if m and m.group(1).strip():
        q = m.group(1).strip()
        return VoiceIntent(kind="youtube_channel", query=q, engine="YouTube", label=f"Open YouTube channel: {q}")

    m = re.match(
        r"^(?:open|go\s+to|goto|show(?:\s+me)?|visit)\s+(?:the\s+)?youtube\s+channel\s+(?:of|for|called|named)?\s*(.+)$",
        t,
    )
    if m and m.group(1).strip():
        q = m.group(1).strip()
        return VoiceIntent(kind="youtube_channel", query=q, engine="YouTube", label=f"Open YouTube channel: {q}")

    # 3. Play / Watch video directly on YouTube:
    #    "play python tutorial on youtube" / "watch brocode on youtube" / "play on youtube lofi beats"
    m = re.match(r"^(?:play|watch)\s+(.+?)\s+(?:on|in|from)\s+youtube$", t)
    if m and m.group(1).strip():
        q = re.sub(r"^(?:a\s+|some\s+)?(?:videos?\s+(?:about|of|by|on|from)\s+)?", "", m.group(1).strip())
        if q:
            return VoiceIntent(kind="youtube_play", query=q, engine="YouTube", label=f'Play on YouTube: "{q}"')

    m = re.match(r"^(?:play|watch)\s+(?:on|in)\s+youtube\s+(?:about\s+|for\s+)?(.+)$", t)
    if m and m.group(1).strip():
        q = m.group(1).strip()
        return VoiceIntent(kind="youtube_play", query=q, engine="YouTube", label=f'Play on YouTube: "{q}"')

    # 4. Natural "search videos on youtube about brocode" / "find videos on youtube about X"
    #    / "search on youtube for X" / "search youtube about X" / "show me brocode videos on youtube"
    patterns = [
        r"^(?:search|find|look\s+up|show(?:\s+me)?|get(?:\s+me)?|open|go\s+to)\s+(?:for\s+)?(?:some\s+)?(?:videos?\s+)?(?:on|in)\s+youtube\s+(?:about|for|of|by|called|named|on)?\s*(.+)$",
        r"^(?:search|find|look\s+up|show(?:\s+me)?|open|go\s+to)\s+youtube\s+(?:videos?\s+)?(?:about|for|of|by|channel)?\s*(.+)$",
        r"^(?:search|find|look\s+up|show(?:\s+me)?|open|go\s+to)\s+(?:for\s+)?(.+?)\s+(?:videos?\s+)?(?:on|in)\s+youtube$",
        r"^youtube\s+(?:search|channel|videos?)?\s*(?:for|about|of)?\s*(.+)$",
    ]
    for pat in patterns:
        m = re.match(pat, t)
        if m:
            raw = m.group(1).strip()
            # Strip trailing/leading noise words like "videos about", "channel", "videos"
            raw = re.sub(r"^(?:videos?\s+(?:about|of|by|for|from)\s+|channel\s+(?:of|for)?\s*)", "", raw)
            raw = re.sub(r"\s+(?:videos?|channel)$", "", raw).strip()
            if raw:
                return VoiceIntent(
                    kind="youtube_smart",
                    query=raw,
                    engine="YouTube",
                    label=f'YouTube lookup: "{raw}"',
                )
    return None


def parse_voice_intent(
    text: str, default_engine: str = "Google", default_ai: str = "ChatGPT"
) -> VoiceIntent | None:
    """Return a structured intent for YouTube / OS / web / browser / edit / AI / Q&A speech."""
    t = normalize(text)
    if not t:
        return None

    # --- Explicit AI assistant questions ("ask chatgpt ...", "... using claude", "ask ai ...") ---
    m = re.match(rf"^(?:ask|tell|use)?\s*({_AI_NAMES})\s*(?:to\s+|about\s+|for\s+|and\s+)?(.+)$", t)
    if m and not re.match(r"^(?:open|go to|launch|visit)\b", t):
        return _ai_intent(m.group(1), m.group(2))
    m = re.match(rf"^(.+?)\s+(?:using|with|on|in|via|from|through|by)\s+({_AI_NAMES})$", t)
    if m:
        return _ai_intent(m.group(2), m.group(1))
    m = re.match(r"^ask\s+(?:the\s+)?(?:ai|assistant|a i)\s+(.+)$", t)
    if m:
        key = default_ai.strip().lower()
        return _ai_intent(key if key in AI_ASSISTANTS else "chatgpt", m.group(1))

    # --- Smart YouTube commands (checked BEFORE generic search so "search videos on youtube about brocode" works!) ---
    yt_intent = _parse_youtube_intent(t)
    if yt_intent is not None:
        return yt_intent

    # --- Exact system, browser, and edit commands ---
    if t in SYSTEM_COMMANDS:
        act, lbl = SYSTEM_COMMANDS[t]
        return VoiceIntent(kind="system", action=act, label=lbl)
    if t in BROWSER_COMMANDS:
        return VoiceIntent(kind="browser", action=BROWSER_COMMANDS[t], label=t.capitalize())
    if t in EDIT_COMMANDS:
        return VoiceIntent(kind="edit", action=EDIT_COMMANDS[t], label=t.capitalize())

    # --- Voice typing ("type hello world" / "write good morning") ---
    m = re.match(r"^(?:type|write|dictate)\s+(.+)$", t)
    if m and len(m.group(1).strip()) >= 1:
        # Preserve original case for typed text
        orig_m = re.search(r"(?:type|write|dictate)\s+(.+)$", text.strip(), flags=re.I)
        typed = (orig_m.group(1) if orig_m else m.group(1)).strip()
        return VoiceIntent(kind="type_text", query=typed, label=f'Typed "{typed}"')

    # --- User folders ("open downloads", "open my documents folder", "open desktop folder") ---
    m = re.match(r"^(?:open|show(?:\s+me)?|go\s+to)\s+(?:my\s+|the\s+)?([a-z]+)\s+folder$", t)
    if m and m.group(1) in USER_FOLDERS:
        folder = USER_FOLDERS[m.group(1)]
        return VoiceIntent(kind="open_folder", action=folder.lower(), label=f"Opened {folder} folder")
    m = re.match(r"^(?:open|show(?:\s+me)?)\s+(?:my\s+|the\s+)?(downloads|documents|pictures|screenshots)$", t)
    if m and m.group(1) in USER_FOLDERS:
        folder = USER_FOLDERS[m.group(1)]
        return VoiceIntent(kind="open_folder", action=folder.lower(), label=f"Opened {folder} folder")

    # --- Site-specific search: "search github for X" / "search on wikipedia about X" ---
    m = re.match(r"^(?:search|look up|find)\s+(?:on\s+|in\s+)?(.+?)\s+(?:for|about)\s+(.+)$", t)
    if m and m.group(1).strip() in SITE_SEARCH:
        site_key = m.group(1).strip()
        query = m.group(2).strip()
        if site_key == "youtube":
            return VoiceIntent(kind="youtube_smart", query=query, engine="YouTube", label=f'YouTube lookup: "{query}"')
        name, url = _site_search_url(site_key, query)  # type: ignore[misc]
        return VoiceIntent(kind="search", url=url, query=query, engine=name, label=f'Searched {name} for "{query}"')

    # --- Generic explicit search: "search for X [on site]" / "google X" / "look up X" ---
    m = re.match(
        r"^(?:search(?:\s+the\s+web|\s+online|\s+google)?(?:\s+for|\s+about)?|google(?:\s+for)?|look\s+up|find\s+me|find)\s+(.+)$",
        t,
    )
    if m:
        query = m.group(1).strip()
        site_m = re.match(r"^(.+?)\s+(?:on|in)\s+([a-z\s]+)$", query)
        if site_m and site_m.group(2).strip() in SITE_SEARCH:
            site_key = site_m.group(2).strip()
            sub_q = site_m.group(1).strip()
            if site_key == "youtube":
                return VoiceIntent(kind="youtube_smart", query=sub_q, engine="YouTube", label=f'YouTube lookup: "{sub_q}"')
            name, url = _site_search_url(site_key, sub_q)  # type: ignore[misc]
            return VoiceIntent(kind="search", url=url, query=sub_q, engine=name, label=f'Searched {name} for "{sub_q}"')
        if query:
            tmpl = SEARCH_ENGINES.get(default_engine, SEARCH_ENGINES["Google"])
            return VoiceIntent(
                kind="search",
                url=tmpl.format(q=_quote(query)),
                query=query,
                engine=default_engine,
                label=f'Searched {default_engine} for "{query}"',
            )

    # --- Open website ("open youtube", "go to github", "go to bbc.co.uk") ---
    m = re.match(
        r"^(?:open|go\s+to|goto|launch|visit|browse(?:\s+to)?|navigate\s+to|show\s+me|take\s+me\s+to)\s+(?:the\s+)?(.+?)"
        r"(?:\s+(?:website|web\s+site|site|page|homepage|home\s+page))?$",
        t,
    )
    if m:
        target = m.group(1).strip()
        if target in WEBSITES:
            name, url = WEBSITES[target]
            return VoiceIntent(kind="open_site", url=url, label=f"Opened {name}")
        domain = _domain_from_speech(target)
        if domain:
            return VoiceIntent(kind="open_site", url=domain, label=f"Opened {domain}")

    # --- Direct knowledge / utility question ("what time is it", "who is ...", "weather in ...", "calculate ...") ---
    if looks_like_question(text):
        return VoiceIntent(kind="question", query=text.strip(), label=f'Answered question: "{text.strip()}"')

    return None


def grammar_phrases(include_sites: bool = True, include_browser: bool = True, include_edit: bool = True) -> list[str]:
    """Fixed multi-word command phrases for voice intent matching."""
    phrases: list[str] = [
        "Volume up", "Volume down", "Mute audio", "Pause music", "Next song", "Previous song",
        "Minimize window", "Maximize window", "Close window", "Switch window", "Show desktop",
        "Open downloads", "Open documents", "Open pictures", "What time is it", "Today's date",
        "Capture background", "Capture empty background",
        "Invisible mode", "Make me invisible", "Become visible",
        "Start virtual camera", "Stop virtual camera", "Open stream window", "Stream pop out",
        "Blur background", "Low blur", "Medium blur", "Strong blur",
        "Remove background", "Reset background", "Original background",
        "Pause background video", "Resume background video",
        "Enable Auto Framing", "Disable Auto Framing",
        "Enable Face Centering", "Disable Face Centering",
        "Enable Group Mode", "Enable Single Person Mode", "Enable Smart Auto Mode",
        "Enable Noise Suppression", "Disable Noise Suppression",
    ]
    if include_sites:
        for name in SITE_GRAMMAR_NAMES:
            phrases.append(f"Open {name}")
            phrases.append(f"Go to {name}")
    if include_browser:
        phrases.extend(p.capitalize() for p in BROWSER_COMMANDS)
    if include_edit:
        phrases.extend(p.capitalize() for p in EDIT_COMMANDS)
    return [p for p in phrases if len(p.split()) >= 2]


_FILLER_PHRASES = {
    "ok", "okay", "yes", "yeah", "yep", "no", "nope", "hmm", "hm", "um", "uh", "uh huh", "ah", "oh",
    "hello", "hi", "hey", "bye", "goodbye", "thanks", "thank you", "thank you very much", "sorry",
    "what", "huh", "right", "alright", "all right", "cool", "nice", "wow", "good", "great", "fine",
    "wait", "one second", "hold on", "test", "testing", "mic test",
    "take", "open", "play", "search", "find", "show", "go", "launch", "start", "close", "click",
    "the", "a", "and", "so", "well", "please", "now", "again", "music", "screenshot", "chrome",
}

_OPEN_APP_RE = re.compile(r"^(?:open|launch|start|run)\s+(?:the\s+|my\s+)?(.+?)(?:\s+(?:app|application|program))?$")

_QUESTION_START = re.compile(
    r"^(?:what|what's|whats|who|who's|when|where|where's|why|how|how's|which|is|are|was|were|will|"
    r"can|could|should|do|does|did|tell me|explain|define|describe|calculate|compute|solve|"
    r"weather|today's|todays|current|latest)\b"
)


def is_filler(text: str) -> bool:
    t = normalize(text)
    return not t or t in _FILLER_PHRASES or len(re.sub(r"[^a-z0-9]", "", t)) < 3


def parse_open_app(text: str) -> str | None:
    """'open spotify' / 'launch the calculator app' -> 'spotify' / 'calculator'."""
    m = _OPEN_APP_RE.match(normalize(text))
    return m.group(1).strip() if m else None


def looks_like_question(text: str) -> bool:
    """True for information / calculation / time / weather requests that deserve a spoken answer."""
    t = normalize(text)
    return bool(_QUESTION_START.match(t)) or "weather" in t or t.endswith("?")


def catch_all_search(text: str, default_engine: str = "Google", city: str = "") -> VoiceIntent:
    """Optional catch-all web search (disabled by default in favor of intelligent Q&A)."""
    query = normalize(text)
    query = re.sub(r"^(?:show me|show|give me|i want to know|i want|i need|let me see)\s+", "", query) or normalize(text)
    if city.strip() and re.search(r"\b(weather|temperature|forecast|rain|near me|nearby)\b", query):
        if city.strip().lower() not in query:
            query = query.replace("near me", "").strip() + f" in {city.strip()}"
    tmpl = SEARCH_ENGINES.get(default_engine, SEARCH_ENGINES["Google"])
    return VoiceIntent(
        kind="search",
        url=tmpl.format(q=_quote(query)),
        query=query,
        engine=default_engine,
        label=f'Searched {default_engine} for "{query}"',
    )
