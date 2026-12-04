"""Natural-language voice intent parser for web search, website browsing, and editing shortcuts.

Turns free speech such as "search for pizza near me", "search YouTube for lo-fi music",
"open GitHub", "go to bbc.co.uk", "go back" or "undo" into a structured `VoiceIntent`
that `SystemExecutor` can run. Pure Python with no Qt / OS dependencies so it is easy to test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

IntentKind = Literal["search", "open_site", "browser", "edit", "ai_ask"]

# AI assistants that accept a question in the URL and answer it straight away
AI_ASSISTANTS: dict[str, tuple[str, str]] = {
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
    "claude": ("Claude", "https://claude.ai"),
    "news": ("Google News", "https://news.google.com"),
    "google news": ("Google News", "https://news.google.com"),
    "weather": ("Weather", "https://www.google.com/search?q=weather"),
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
    "reddit": ("Reddit", "https://www.reddit.com/search/?q={q}"),
    "maps": ("Google Maps", "https://www.google.com/maps/search/{q}"),
    "google maps": ("Google Maps", "https://www.google.com/maps/search/{q}"),
    "images": ("Google Images", "https://www.google.com/search?tbm=isch&q={q}"),
    "google images": ("Google Images", "https://www.google.com/search?tbm=isch&q={q}"),
    "news": ("Google News", "https://news.google.com/search?q={q}"),
    "spotify": ("Spotify", "https://open.spotify.com/search/{q}"),
}

# Default web search engines selectable in Settings
SEARCH_ENGINES: dict[str, str] = {
    "Google": "https://www.google.com/search?q={q}",
    "Bing": "https://www.bing.com/search?q={q}",
    "DuckDuckGo": "https://duckduckgo.com/?q={q}",
    "YouTube": "https://www.youtube.com/results?search_query={q}",
}

# Browser navigation voice phrases -> action key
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

# Editing / Paint voice phrases -> action key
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

# Phrases shown in Commands tab / used to build the offline SAPI grammar
SITE_GRAMMAR_NAMES = [
    "YouTube", "Google", "Gmail", "Google Drive", "Google Maps", "GitHub", "Stack Overflow",
    "Wikipedia", "Facebook", "Instagram", "LinkedIn", "Reddit", "WhatsApp", "Netflix",
    "Amazon", "Outlook", "ChatGPT", "Claude", "News", "Weather",
]

_FILLER_PREFIX = re.compile(r"^(?:(?:please|hey|ok|okay|can you|could you|would you|now)\s+)+")
_FILLER_SUFFIX = re.compile(r"(?:\s+(?:please|for me|now|thanks|thank you))+$")


@dataclass
class VoiceIntent:
    kind: IntentKind
    url: str = ""          # for search / open_site
    label: str = ""        # human-readable description for the activity log
    action: str = ""       # for browser / edit
    query: str = ""        # raw search query (search only)
    engine: str = ""       # site/engine name used for search ("" = default engine)


def normalize(text: str) -> str:
    low = text.lower().strip()
    low = low.replace("’", "'")
    low = re.sub(r"[\"“”!?,]+", " ", low)
    low = _CHATGPT_VARIANTS.sub("chatgpt", low)
    low = re.sub(r"\bco-?pilot\b", "copilot", low)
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
    """'bbc dot co dot uk' / 'example.com' -> 'bbc.co.uk' / 'example.com'."""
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
    return VoiceIntent(kind="ai_ask", url=tmpl.format(q=_quote(question)), query=question, engine=name,
                       label=f'Asked {name}: "{question}"')


def parse_voice_intent(
    text: str, default_engine: str = "Google", default_ai: str = "ChatGPT"
) -> VoiceIntent | None:
    """Return a structured intent for web / browser / edit / AI speech, or None if not recognized."""
    t = normalize(text)
    if not t:
        return None

    # --- AI assistant questions ---
    # "ask chatgpt what's the weather today" / "chatgpt, write a poem about rain"
    m = re.match(rf"^(?:ask|tell|use)?\s*({_AI_NAMES})\s*(?:to\s+|about\s+|for\s+|and\s+)?(.+)$", t)
    if m and not re.match(rf"^(?:open|go to|launch|visit)\b", t):
        return _ai_intent(m.group(1), m.group(2))
    # "tell me today's weather using chatgpt" / "write an email with claude"
    m = re.match(rf"^(.+?)\s+(?:using|with|on|in|via|from|through|by)\s+({_AI_NAMES})$", t)
    if m:
        return _ai_intent(m.group(2), m.group(1))
    # "ask ai ..." / "ask the assistant ..." -> default assistant from Settings
    m = re.match(r"^ask\s+(?:the\s+)?(?:ai|assistant|a i)\s+(.+)$", t)
    if m:
        key = default_ai.strip().lower()
        return _ai_intent(key if key in AI_ASSISTANTS else "chatgpt", m.group(1))

    # --- Exact browser navigation & editing phrases ---
    if t in BROWSER_COMMANDS:
        return VoiceIntent(kind="browser", action=BROWSER_COMMANDS[t], label=t.capitalize())
    if t in EDIT_COMMANDS:
        return VoiceIntent(kind="edit", action=EDIT_COMMANDS[t], label=t.capitalize())

    # --- "search youtube for X" / "search on youtube for X" ---
    m = re.match(r"^(?:search|look up|find)\s+(?:on\s+|in\s+)?(.+?)\s+for\s+(.+)$", t)
    if m and m.group(1) in SITE_SEARCH:
        name, url = _site_search_url(m.group(1), m.group(2))  # type: ignore[misc]
        return VoiceIntent(kind="search", url=url, query=m.group(2), engine=name,
                           label=f'Searched {name} for "{m.group(2)}"')

    # --- "play X on youtube" / "watch X on youtube" ---
    m = re.match(r"^(?:play|watch)\s+(.+?)\s+on\s+youtube$", t)
    if m:
        name, url = _site_search_url("youtube", m.group(1))  # type: ignore[misc]
        return VoiceIntent(kind="search", url=url, query=m.group(1), engine=name,
                           label=f'Searched YouTube for "{m.group(1)}"')

    # --- "search for X [on site]" / "google X" / "look up X" ---
    m = re.match(
        r"^(?:search(?:\s+the\s+web|\s+online|\s+google)?(?:\s+for)?|google(?:\s+for)?|look\s+up|find\s+me|find)\s+(.+)$",
        t,
    )
    if m:
        query = m.group(1).strip()
        site_m = re.match(r"^(.+?)\s+(?:on|in)\s+(.+)$", query)
        if site_m and site_m.group(2) in SITE_SEARCH:
            name, url = _site_search_url(site_m.group(2), site_m.group(1))  # type: ignore[misc]
            return VoiceIntent(kind="search", url=url, query=site_m.group(1), engine=name,
                               label=f'Searched {name} for "{site_m.group(1)}"')
        if query:
            tmpl = SEARCH_ENGINES.get(default_engine, SEARCH_ENGINES["Google"])
            return VoiceIntent(kind="search", url=tmpl.format(q=_quote(query)), query=query,
                               engine=default_engine, label=f'Searched {default_engine} for "{query}"')

    # --- "open youtube" / "go to github" / "go to example.com" ---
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

    return None


def grammar_phrases(include_sites: bool = True, include_browser: bool = True, include_edit: bool = True) -> list[str]:
    """Fixed phrases added to the offline Windows SAPI grammar (free-form search needs Google Speech).

    Only multi-word phrases are added: a grammar-constrained recognizer snaps background noise to
    the closest phrase, and one-word entries like "Back" or "Paste" would fire far too easily.
    """
    phrases: list[str] = []
    if include_sites:
        for name in SITE_GRAMMAR_NAMES:
            phrases.append(f"Open {name}")
            phrases.append(f"Go to {name}")
    if include_browser:
        phrases.extend(p.capitalize() for p in BROWSER_COMMANDS)
    if include_edit:
        phrases.extend(p.capitalize() for p in EDIT_COMMANDS)
    return [p for p in phrases if len(p.split()) >= 2]


# ---------------------------------------------------------------------------
# Catch-all: anything that is not a known command becomes a web search / app launch
# ---------------------------------------------------------------------------

# Short utterances the mic picks up in normal conversation - never worth opening a browser tab for
_FILLER_PHRASES = {
    "ok", "okay", "yes", "yeah", "yep", "no", "nope", "hmm", "hm", "um", "uh", "uh huh", "ah", "oh",
    "hello", "hi", "hey", "bye", "goodbye", "thanks", "thank you", "thank you very much", "sorry",
    "what", "huh", "right", "alright", "all right", "cool", "nice", "wow", "good", "great", "fine",
    "wait", "one second", "hold on", "test", "testing", "mic test",
    # half-heard command words: on their own they are almost always a clipped command, not a search
    "take", "open", "play", "search", "find", "show", "go", "launch", "start", "close", "click",
    "the", "a", "and", "so", "well", "please", "now", "again", "music", "screenshot", "chrome",
}

_OPEN_APP_RE = re.compile(r"^(?:open|launch|start|run)\s+(?:the\s+|my\s+)?(.+?)(?:\s+(?:app|application|program))?$")

_QUESTION_START = re.compile(
    r"^(?:what|what's|whats|who|who's|when|where|where's|why|how|how's|which|is|are|was|were|will|"
    r"can|could|should|do|does|did|tell me|explain|define|weather|today's|todays|current|latest)\b"
)


def is_filler(text: str) -> bool:
    t = normalize(text)
    return not t or t in _FILLER_PHRASES or len(re.sub(r"[^a-z0-9]", "", t)) < 3


def parse_open_app(text: str) -> str | None:
    """'open spotify' / 'launch the calculator app' -> 'spotify' / 'calculator'."""
    m = _OPEN_APP_RE.match(normalize(text))
    return m.group(1).strip() if m else None


def looks_like_question(text: str) -> bool:
    """True for information requests that deserve a spoken answer ("today's weather", "who is ...")."""
    t = normalize(text)
    return bool(_QUESTION_START.match(t)) or "weather" in t or t.endswith("?")


def catch_all_search(text: str, default_engine: str = "Google", city: str = "") -> VoiceIntent:
    """Turn any unrecognized phrase into a web search (adds your city to weather/local questions)."""
    query = normalize(text)
    query = re.sub(r"^(?:show me|show|give me|i want to know|i want|i need|let me see)\s+", "", query) or normalize(text)
    if city.strip() and re.search(r"\b(weather|temperature|forecast|rain|near me|nearby)\b", query):
        if city.strip().lower() not in query:
            query = query.replace("near me", "").strip() + f" in {city.strip()}"
    tmpl = SEARCH_ENGINES.get(default_engine, SEARCH_ENGINES["Google"])
    return VoiceIntent(kind="search", url=tmpl.format(q=_quote(query)), query=query, engine=default_engine,
                       label=f'Searched {default_engine} for "{query}"')
