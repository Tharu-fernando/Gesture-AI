"""Spoken-answer service: asks Claude a question (with live web search) and returns speech-ready text.

Used for voice requests like "Tell me today's weather using ChatGPT" or "Ask AI how tall is Everest":
the answer is fetched here and read aloud by `SpeechOutput`, while the browser can still open the
chosen chat site. Credentials resolve in this order: the key saved in Settings, then the
ANTHROPIC_API_KEY environment variable / any profile the Anthropic SDK finds on this PC.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

MODEL = "claude-opus-5-5"
_CONFIG_PATH = Path(os.environ.get("APPDATA", str(Path.home()))) / "GestureVoice" / "ai_config.json"

_SYSTEM_PROMPT = (
    "You are the voice assistant inside GestureVoice, a hands-free desktop control app. "
    "Your reply is read aloud by a text-to-speech voice, so answer in plain spoken English: "
    "one to three short sentences, no markdown, no bullet points, no URLs, no emoji. "
    "Lead with the answer itself. Use web search for anything current or local, such as weather, "
    "news, prices, scores or opening hours. If a question needs the user's location and none is "
    "given, give a brief general answer and say which city you assumed or ask for one. "
    "Latency-sensitive; begin your visible answer immediately."
)


class AIAnswerError(Exception):
    """A user-facing problem (missing key, network, refusal) phrased so it can be spoken."""


def load_saved_key() -> str:
    try:
        return str(json.loads(_CONFIG_PATH.read_text(encoding="utf-8")).get("anthropic_api_key", ""))
    except (OSError, ValueError):
        return ""


def save_key(key: str) -> None:
    """Store the key in the user's own AppData folder (outside the project, so it is never committed)."""
    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if key:
        data["anthropic_api_key"] = key
    else:
        data.pop("anthropic_api_key", None)
    _CONFIG_PATH.write_text(json.dumps(data), encoding="utf-8")


def has_credentials(saved_key: str = "") -> bool:
    return bool(saved_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _speech_text(text: str) -> str:
    """Strip markdown / links that sound bad when read aloud."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)      # [label](url) -> label
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def ask_claude(question: str, api_key: str = "", city: str = "") -> str:
    """Answer `question` with Claude + web search. Raises AIAnswerError with a speakable message."""
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - dependency listed in requirements.txt
        raise AIAnswerError("The Anthropic library is not installed.") from exc

    client = anthropic.Anthropic(api_key=api_key or None, timeout=45.0, max_retries=2)

    now = datetime.now().astimezone()
    context = f"Current local date and time: {now:%A %d %B %Y, %H:%M} ({now.tzname()})."
    if city.strip():
        context += f" The user is in {city.strip()}."
    messages: list[dict] = [{"role": "user", "content": f"{context}\n\nQuestion: {question}"}]

    web_search: dict = {"type": "web_search_20260209", "name": "web_search", "max_uses": 3}
    if city.strip():
        web_search["user_location"] = {"type": "approximate", "city": city.strip()}

    try:
        response = None
        for _ in range(4):  # resume server-tool turns that pause (web search can return pause_turn)
            response = client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=_SYSTEM_PROMPT,
                output_config={"effort": "low"},
                tools=[web_search],
                messages=messages,
                # Safety classifiers can occasionally decline a benign request; let the API
                # re-run it on Anthropic's recommended fallback model instead of failing.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if response.stop_reason != "pause_turn":
                break
            messages = messages[:1] + [{"role": "assistant", "content": response.content}]
    except anthropic.AuthenticationError as exc:
        raise AIAnswerError("Your Anthropic API key was rejected. Please check it in Settings.") from exc
    except anthropic.PermissionDeniedError as exc:
        raise AIAnswerError("This API key is not allowed to use that model.") from exc
    except anthropic.RateLimitError as exc:
        raise AIAnswerError("The AI service is busy right now. Please try again in a moment.") from exc
    except anthropic.APIConnectionError as exc:
        raise AIAnswerError("I couldn't reach the AI service. Please check your internet connection.") from exc
    except anthropic.APIStatusError as exc:
        raise AIAnswerError(f"The AI service returned an error, code {exc.status_code}.") from exc
    except TypeError as exc:
        # No credentials at all: the SDK refuses to build auth headers
        if "authentication" in str(exc).lower():
            raise AIAnswerError("Add your Anthropic API key in Settings to hear spoken answers.") from exc
        raise

    if response is None:
        raise AIAnswerError("I didn't get an answer.")
    if response.stop_reason == "refusal":
        raise AIAnswerError("Sorry, I can't help with that question.")

    text = " ".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    text = _speech_text(text)
    if not text:
        raise AIAnswerError("I didn't get an answer. Please try asking again.")
    return text
