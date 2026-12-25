"""Intelligent Voice Assistant Brain for GestureVoice.

Provides three core capabilities so voice commands feel genuinely intelligent
instead of blindly opening Google searches:
1. Smart YouTube Resolver: resolves spoken creator/channel queries like
   "search videos on youtube about brocode" straight to the Bro Code YouTube
   channel (/@BroCodez/videos), or resolves "play <video> on youtube" directly
   to the top playable video (/watch?v=...).
2. Free Zero-Key Knowledge Engine: answers time, date, math calculations,
   live local weather (wttr.in), and general knowledge questions (Wikipedia +
   DuckDuckGo Instant Answers) aloud without needing an API key or spamming tabs.
3. Optional Claude AI Action Planner: when an Anthropic API key is configured,
   turns arbitrary free-form human speech into structured desktop actions +
   natural spoken replies.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import operator
import re
import ssl
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import certifi

logger = logging.getLogger(__name__)

_SSL_CTX = ssl.create_default_context(cafile=certifi.where())
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
_APP_HEADERS = {"User-Agent": "GestureVoice/1.0 (Desktop Voice Assistant)"}


@dataclass
class YouTubeResolution:
    """Result of resolving a spoken YouTube request."""

    url: str
    title: str
    kind: Literal["channel", "video", "search"]
    spoken_reply: str
    log_label: str


@dataclass
class AssistantPlan:
    """Structured action plan produced by the Claude AI planner."""

    action_type: str       # youtube_channel | youtube_play | youtube_search | open_app | open_folder | open_site | site_search | system | browser | edit | type_text | answer | stop | unclear
    target: str = ""       # app name, site, folder, system/browser/edit action key
    query: str = ""        # search query, YouTube subject, or text to type
    spoken_reply: str = "" # natural spoken confirmation or direct answer


# ---------------------------------------------------------------------------
# 1. Smart YouTube Channel & Video Resolver
# ---------------------------------------------------------------------------

def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _channel_matches_query(query: str, channel_title: str, canonical_url: str) -> bool:
    """True when the top YouTube channel strongly corresponds to the user's query."""
    q_comp = _compact(query)
    if len(q_comp) < 2:
        return False
    t_comp = _compact(channel_title)
    u_comp = _compact(canonical_url.lstrip("/@"))

    # Exact or direct substring match on compact forms ("brocode" == "brocode" in "Bro Code" / "@BroCodez")
    if q_comp == t_comp or q_comp == u_comp:
        return True
    if len(q_comp) >= 4 and (q_comp in t_comp or t_comp in q_comp or q_comp in u_comp):
        return True

    # Token overlap check ("bro code channel" vs "Bro Code")
    q_tokens = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in {"channel", "youtube", "official", "videos"}}
    t_tokens = set(re.findall(r"[a-z0-9]+", channel_title.lower()))
    if q_tokens and t_tokens and (q_tokens <= t_tokens or t_tokens <= q_tokens):
        return True
    return False


def _clean_yt_title(raw: str) -> str:
    try:
        decoded = json.loads(f'"{raw}"')
    except Exception:
        decoded = raw
    # Strip emoji/symbols so TTS reads cleanly
    cleaned = re.sub(r"[^\w\s\-&',.!?:/()]", "", decoded)
    return re.sub(r"\s+", " ", cleaned).strip()


def resolve_youtube_target(
    query: str,
    mode: Literal["smart", "channel", "play", "search"] = "smart",
) -> YouTubeResolution:
    """Resolve a YouTube query to a direct Channel page, Video URL, or Search page."""
    clean_q = re.sub(r"\b(?:youtube\s+channel|channel|youtube|videos?|about|from|by)\b", " ", query, flags=re.I)
    clean_q = re.sub(r"\s+", " ", clean_q).strip() or query.strip()
    search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean_q)}"

    if mode == "search":
        return YouTubeResolution(
            url=search_url,
            title=clean_q,
            kind="search",
            spoken_reply=f"Searching YouTube for {clean_q}.",
            log_label=f'Searched YouTube for "{clean_q}"',
        )

    try:
        req = urllib.request.Request(search_url, headers=_BROWSER_HEADERS)
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        m = re.search(r"var ytInitialData = (\{.+?\});</script>", html)
        raw_json = m.group(1) if m else ""
    except Exception as exc:
        logger.warning("YouTube smart resolution failed; falling back to search URL: %s", exc)
        raw_json = ""

    if raw_json:
        # 1. If user wants to play/watch a specific video directly -> top videoRenderer
        if mode == "play":
            vm = re.search(r'"videoRenderer":\{"videoId":"([^"]+)".*?"title":\{"runs":\[\{"text":"([^"]+)"\}', raw_json)
            if vm:
                vid_id, raw_title = vm.group(1), vm.group(2)
                title = _clean_yt_title(raw_title) or clean_q
                return YouTubeResolution(
                    url=f"https://www.youtube.com/watch?v={vid_id}",
                    title=title,
                    kind="video",
                    spoken_reply=f"Playing {title} on YouTube.",
                    log_label=f'Opened YouTube video: "{title}"',
                )

        # 2. Check top channelRenderer for "channel" or "smart" mode (e.g., "brocode" -> Bro Code channel!)
        cm = re.search(
            r'"channelRenderer":\{"channelId":"([^"]+)","title":\{"simpleText":"([^"]+)"\}.*?"canonicalBaseUrl":"([^"]+)"',
            raw_json,
        )
        if cm:
            ch_id, raw_ch_title, canonical = cm.group(1), cm.group(2), cm.group(3)
            ch_title = _clean_yt_title(raw_ch_title) or clean_q
            if mode == "channel" or _channel_matches_query(clean_q, ch_title, canonical):
                base = canonical if canonical.startswith("/") else f"/channel/{ch_id}"
                ch_url = f"https://www.youtube.com{base}/videos"
                return YouTubeResolution(
                    url=ch_url,
                    title=ch_title,
                    kind="channel",
                    spoken_reply=f"Opening the {ch_title} YouTube channel.",
                    log_label=f"Opened YouTube channel: {ch_title} ({base})",
                )

    return YouTubeResolution(
        url=search_url,
        title=clean_q,
        kind="search",
        spoken_reply=f"Searching YouTube for {clean_q}.",
        log_label=f'Searched YouTube for "{clean_q}"',
    )


# ---------------------------------------------------------------------------
# 2. Free Zero-Key Knowledge Engine (Time, Date, Math, Weather, Wikipedia, DDG)
# ---------------------------------------------------------------------------

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(expr: str) -> float | None:
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left, right = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _SAFE_OPS[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.operand))
        raise ValueError("unsupported")

    try:
        return float(_eval(node))
    except Exception as exc:
        logger.warning("Math expression evaluation failed: %s", exc)
        return None


def _try_math_answer(question: str) -> str | None:
    q = question.lower().strip(" ?.!")

    # Percentage: "what is 15 percent of 200"
    pm = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", q)
    if pm:
        pct, base = float(pm.group(1)), float(pm.group(2))
        val = (pct / 100.0) * base
        formatted = f"{int(val)}" if val.is_integer() else f"{val:.2f}".rstrip("0").rstrip(".")
        return f"{pm.group(1)} percent of {pm.group(2)} is {formatted}."

    # Square root
    sm = re.search(r"square\s+root\s+of\s+(\d+(?:\.\d+)?)", q)
    if sm:
        n = float(sm.group(1))
        val = math.sqrt(n)
        formatted = f"{int(val)}" if val.is_integer() else f"{val:.3f}".rstrip("0").rstrip(".")
        return f"The square root of {sm.group(1)} is {formatted}."

    # Spoken arithmetic
    expr = re.sub(r"^(?:what(?:'s| is)|calculate|compute|solve|evaluate)\s+", "", q)
    expr = expr.replace("multiplied by", "*").replace("times", "*").replace(" x ", " * ")
    expr = expr.replace("divided by", "/").replace("over", "/")
    expr = expr.replace("plus", "+").replace("minus", "-").replace("to the power of", "**")
    if re.fullmatch(r"[\d\s.+\-*/()%]+", expr) and re.search(r"[+\-*/]", expr) and re.search(r"\d", expr):
        val = _safe_eval_expr(expr)
        if val is not None:
            formatted = f"{int(val)}" if val.is_integer() else f"{val:.4f}".rstrip("0").rstrip(".")
            return f"The answer is {formatted}."
    return None


def _try_time_date_answer(question: str) -> str | None:
    q = question.lower().strip(" ?.!")
    now = datetime.now()
    if re.search(r"\b(?:what(?:'s| is)\s+(?:the\s+)?time|current\s+time|time\s+is\s+it|tell\s+me\s+the\s+time)\b", q):
        return f"The current time is {now.strftime('%I:%M %p').lstrip('0')}."
    if re.search(r"\b(?:what(?:'s| is)\s+(?:today'?s\s+)?date|what\s+day\s+is\s+(?:it|today)|today'?s\s+date)\b", q):
        return f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}."
    return None


def _try_weather_answer(question: str, default_city: str = "") -> str | None:
    q = question.lower().strip(" ?.!")
    if not re.search(r"\b(weather|temperature|forecast|hot|cold|raining|rain)\b", q):
        return None
    m = re.search(r"\b(?:in|at|for)\s+([a-zA-Z\s]{2,30})$", q)
    city = m.group(1).strip().title() if m else default_city.strip()
    target = urllib.parse.quote(city) if city else ""
    url = f"https://wttr.in/{target}?format=j1"
    try:
        req = urllib.request.Request(url, headers=_APP_HEADERS)
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        curr = data["current_condition"][0]
        area = city or data.get("nearest_area", [{}])[0].get("areaName", [{}])[0].get("value", "your area")
        temp_c = curr.get("temp_C", "?")
        feels_c = curr.get("FeelsLikeC", temp_c)
        desc = curr.get("weatherDesc", [{}])[0].get("value", "clear").lower()
        humidity = curr.get("humidity", "")
        hum_part = f" with {humidity} percent humidity" if humidity else ""
        return f"In {area}, it is currently {temp_c} degrees Celsius and {desc}, feeling like {feels_c} degrees{hum_part}."
    except Exception as exc:
        logger.warning("Weather lookup failed: %s", exc)
        return None


def _clean_spoken_sentences(text: str, max_sentences: int = 2) -> str:
    text = re.sub(r"\([^)]*\)", "", text)  # drop parenthetical pronunciation guides
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    chosen = " ".join(parts[:max_sentences]).strip()
    if len(chosen) > 320:
        chosen = chosen[:317].rsplit(" ", 1)[0] + "."
    return chosen


def _extract_topic(question: str) -> str:
    q = question.strip(" ?.!")
    q = re.sub(
        r"^(?:who\s+is|who\s+was|who\s+are|what\s+is|what\s+are|what\s+was|what's|whats|"
        r"tell\s+me\s+about|explain|define|describe|meaning\s+of|where\s+is|when\s+was)\s+(?:a\s+|an\s+|the\s+)?",
        "",
        q,
        flags=re.I,
    )
    return q.strip()


def _try_wikipedia_answer(question: str) -> str | None:
    topic = _extract_topic(question)
    if len(topic) < 2:
        return None
    try:
        # Step 1: Wikipedia opensearch / search API to find the best matching article title
        s_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=1&srsearch="
            + urllib.parse.quote_plus(topic)
        )
        req = urllib.request.Request(s_url, headers=_APP_HEADERS)
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=7) as resp:
            search_data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        hits = search_data.get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0]["title"]

        # Step 2: Fetch clean plain-text summary
        sum_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"))
        req2 = urllib.request.Request(sum_url, headers=_APP_HEADERS)
        with urllib.request.urlopen(req2, context=_SSL_CTX, timeout=7) as resp2:
            summary = json.loads(resp2.read().decode("utf-8", errors="ignore"))
        extract = str(summary.get("extract", "")).strip()
        if extract and "may refer to:" not in extract.lower():
            return _clean_spoken_sentences(extract, max_sentences=2)
    except Exception as exc:
        logger.warning("Wikipedia Q&A lookup failed: %s", exc)
    return None


def _try_ddg_answer(question: str) -> str | None:
    try:
        url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(question)}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(url, headers=_APP_HEADERS)
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=7) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        for field in ("Answer", "AbstractText", "Definition"):
            val = str(data.get(field, "")).strip()
            if val:
                return _clean_spoken_sentences(val, max_sentences=2)
    except Exception as exc:
        logger.warning("DuckDuckGo Q&A lookup failed: %s", exc)
    return None


def answer_question_free(question: str, city: str = "") -> str | None:
    """Answer time, date, math, live weather, or general knowledge aloud with zero API keys."""
    for fn in (
        lambda: _try_time_date_answer(question),
        lambda: _try_math_answer(question),
        lambda: _try_weather_answer(question, city),
        lambda: _try_ddg_answer(question),
        lambda: _try_wikipedia_answer(question),
    ):
        ans = fn()
        if ans:
            return ans
    return None


# ---------------------------------------------------------------------------
# 3. Optional Claude AI Action Planner (for arbitrary free-form voice commands)
# ---------------------------------------------------------------------------

_PLANNER_PROMPT = """You are the intelligent intent router inside GestureVoice, a Windows desktop voice assistant.
Analyze the user's spoken request and reply with ONLY a single compact JSON object (no markdown fences) matching:
{
  "action_type": "<one of: youtube_channel | youtube_play | youtube_search | open_app | open_folder | open_site | site_search | system | browser | edit | type_text | answer | stop | unclear>",
  "target": "<target name or action key>",
  "query": "<query, channel/video name, or text to type>",
  "spoken_reply": "<short friendly 1-2 sentence spoken reply confirming what you did or answering the question>"
}

Rules:
- If the user asks to search/find/open videos on YouTube about a creator or channel (e.g. "search videos on youtube about brocode"), use action_type="youtube_channel" with query="brocode" and spoken_reply="Opening the Bro Code YouTube channel."
- If the user asks to play or watch a specific video/song on YouTube, use action_type="youtube_play" with query="<video/song>".
- If the user asks to search YouTube for a general topic (not a creator), use action_type="youtube_search" with query="<topic>".
- For folders, use action_type="open_folder" with target in: desktop, downloads, documents, pictures, music, videos, screenshots.
- For system actions, use action_type="system" with target in: screenshot, volume_up, volume_down, mute, play_music, pause_media, next_track, prev_track, minimize_window, maximize_window, close_window, switch_window, show_desktop, lock_screen.
- For browser actions, use action_type="browser" with target in: back, forward, refresh, new_tab, close_tab, next_tab, prev_tab, page_down, page_up, top, bottom, zoom_in, zoom_out, zoom_reset, fullscreen.
- For editing shortcuts, use action_type="edit" with target in: undo, redo, copy, paste, select_all, save.
- For typing text, use action_type="type_text" with query="<exact text>".
- For site search (github, wikipedia, amazon, reddit, spotify, maps, google, stack overflow), use action_type="site_search" with target="<site>" and query="<query>".
- For opening a desktop app, use action_type="open_app" with target="<app name>".
- For opening a website, use action_type="open_site" with target="<site name or URL>".
- For ANY knowledge question, explanation, advice, math, or conversation, use action_type="answer" and put a concise, plain spoken answer (no markdown) in spoken_reply! Do NOT turn questions into web searches.
- If the transcript is background noise or completely unintelligible, use action_type="unclear" with a short helpful spoken_reply.
"""


def plan_with_deepseek(transcript: str, api_key: str, city: str = "") -> AssistantPlan | None:
    """Use DeepSeek (`deepseek-chat` JSON mode) to plan a desktop action or spoken answer."""
    from gesturevoice.services.ai_answer import (
        DEEPSEEK_API_URL,
        DEEPSEEK_MODEL,
        _speech_text,
        resolve_deepseek_key,
    )

    key = resolve_deepseek_key(api_key)
    if not key:
        return None

    try:
        now = datetime.now().astimezone()
        ctx = f"Current local time: {now:%A %d %B %Y, %H:%M}."
        if city.strip():
            ctx += f" User city: {city.strip()}."
        payload = {
            "model": DEEPSEEK_MODEL,
            "messages": [
                {"role": "system", "content": _PLANNER_PROMPT},
                {"role": "user", "content": f"{ctx}\nUser said: {transcript}"},
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": 350,
            "temperature": 0.2,
            "stream": False,
        }
        req = urllib.request.Request(
            DEEPSEEK_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "GestureVoice/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=25) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="ignore"))
        choices = body.get("choices") or []
        raw = str(choices[0].get("message", {}).get("content", "")).strip() if choices else ""
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return None
        data = json.loads(m.group(0))
        return AssistantPlan(
            action_type=str(data.get("action_type", "unclear")).strip().lower(),
            target=str(data.get("target", "")).strip(),
            query=str(data.get("query", "")).strip(),
            spoken_reply=_speech_text(str(data.get("spoken_reply", ""))),
        )
    except Exception as exc:
        logger.warning("DeepSeek action planning failed: %s", exc)
        return None


def plan_with_claude(transcript: str, api_key: str, city: str = "") -> AssistantPlan | None:
    """Use Claude to turn any natural spoken sentence into a structured desktop action or spoken answer."""
    try:
        import anthropic
        from gesturevoice.services.ai_answer import MODEL, _speech_text
    except Exception as exc:
        logger.warning("Anthropic client unavailable for action planning: %s", exc)
        return None

    try:
        client = anthropic.Anthropic(api_key=api_key or None, timeout=25.0, max_retries=1)
        now = datetime.now().astimezone()
        ctx = f"Current local time: {now:%A %d %B %Y, %H:%M}."
        if city.strip():
            ctx += f" User city: {city.strip()}."
        resp = client.messages.create(
            model=MODEL,
            max_tokens=450,
            system=_PLANNER_PROMPT,
            messages=[{"role": "user", "content": f"{ctx}\nUser said: {transcript}"}],
        )
        raw = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return None
        data = json.loads(m.group(0))
        return AssistantPlan(
            action_type=str(data.get("action_type", "unclear")).strip().lower(),
            target=str(data.get("target", "")).strip(),
            query=str(data.get("query", "")).strip(),
            spoken_reply=_speech_text(str(data.get("spoken_reply", ""))),
        )
    except Exception as exc:
        logger.warning("Claude action planning failed: %s", exc)
        return None


def plan_with_ai(
    transcript: str,
    provider: str = "Auto (DeepSeek / Anthropic)",
    anthropic_key: str = "",
    deepseek_key: str = "",
    city: str = "",
) -> AssistantPlan | None:
    """Route action planning to whichever AI provider (DeepSeek or Anthropic) is active."""
    from gesturevoice.services.ai_answer import active_ai_provider

    chosen = active_ai_provider(provider, anthropic_key=anthropic_key, deepseek_key=deepseek_key)
    if chosen == "deepseek":
        return plan_with_deepseek(transcript, api_key=deepseek_key, city=city)
    if chosen == "anthropic":
        return plan_with_claude(transcript, api_key=anthropic_key, city=city)
    return None
