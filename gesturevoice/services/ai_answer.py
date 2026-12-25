"""Spoken-answer service: asks DeepSeek or Claude a question and returns speech-ready text.

Credentials resolve in this order:
- DeepSeek: key saved in Settings (%APPDATA%/GestureVoice/ai_config.json), then DEEPSEEK_API_KEY env var.
- Anthropic: key saved in Settings, then ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN env var.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import certifi

from gesturevoice.services.credential_store import delete_secret, load_secret, save_secret

MODEL = "claude-sonnet-4-5-20250929"
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"

ANTHROPIC_CRED_TARGET = "GestureVoice/AnthropicAPIKey"
DEEPSEEK_CRED_TARGET = "GestureVoice/DeepSeekAPIKey"

_SSL_CTX = ssl.create_default_context(cafile=certifi.where())
# Legacy plain-text path (read-only migration & scrub only; new keys NEVER written here)
_CONFIG_PATH = Path(os.environ.get("APPDATA", str(Path.home()))) / "GestureVoice" / "ai_config.json"

_SYSTEM_PROMPT = (
    "You are the voice assistant inside GestureVoice, a hands-free desktop control app. "
    "Your reply is read aloud by a text-to-speech voice, so answer in plain spoken English: "
    "one to three short sentences, no markdown, no bullet points, no URLs, no emoji. "
    "Lead with the answer itself. If a question needs the user's location and none is "
    "given, give a brief general answer and say which city you assumed or ask for one. "
    "Latency-sensitive; begin your visible answer immediately."
)


class AIAnswerError(Exception):
    """A user-facing problem (missing key, network, refusal) phrased so it can be spoken."""


def _read_config() -> dict:
    try:
        return json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _scrub_legacy_config_field(field: str) -> None:
    """Remove any legacy plain-text API key from ai_config.json (delete file if empty)."""
    if not _CONFIG_PATH.is_file():
        return
    data = _read_config()
    if field not in data:
        return
    data.pop(field, None)
    try:
        if data:
            _CONFIG_PATH.write_text(json.dumps(data), encoding="utf-8")
        else:
            _CONFIG_PATH.unlink(missing_ok=True)
    except OSError:
        pass


def _load_or_migrate_key(cred_target: str, legacy_field: str) -> str:
    secret = load_secret(cred_target)
    if secret:
        return secret
    legacy = str(_read_config().get(legacy_field, "")).strip()
    if legacy:
        if save_secret(cred_target, legacy):
            _scrub_legacy_config_field(legacy_field)
        return legacy
    return ""


# --- Anthropic Key Helpers ---

def load_saved_key() -> str:
    return _load_or_migrate_key(ANTHROPIC_CRED_TARGET, "anthropic_api_key")


def save_key(key: str) -> None:
    """Store Anthropic key securely in Windows Credential Manager (never plain text)."""
    cleaned = key.strip()
    if cleaned:
        save_secret(ANTHROPIC_CRED_TARGET, cleaned)
    else:
        delete_secret(ANTHROPIC_CRED_TARGET)
    _scrub_legacy_config_field("anthropic_api_key")


def has_credentials(saved_key: str = "") -> bool:
    return bool(saved_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# --- DeepSeek Key Helpers ---

def load_saved_deepseek_key() -> str:
    return _load_or_migrate_key(DEEPSEEK_CRED_TARGET, "deepseek_api_key")


def save_deepseek_key(key: str) -> None:
    """Store DeepSeek key securely in Windows Credential Manager (never plain text)."""
    cleaned = key.strip()
    if cleaned:
        save_secret(DEEPSEEK_CRED_TARGET, cleaned)
    else:
        delete_secret(DEEPSEEK_CRED_TARGET)
    _scrub_legacy_config_field("deepseek_api_key")


def resolve_deepseek_key(saved_key: str = "") -> str:
    return (saved_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()


def has_deepseek_credentials(saved_key: str = "") -> bool:
    return bool(resolve_deepseek_key(saved_key))


def active_ai_provider(
    preferred: str,
    anthropic_key: str = "",
    deepseek_key: str = "",
) -> str:
    """Return 'deepseek', 'anthropic', or '' based on user's provider choice and saved keys."""
    pref = preferred.lower()
    has_ds = has_deepseek_credentials(deepseek_key)
    has_an = has_credentials(anthropic_key)

    if "deepseek" in pref and "auto" not in pref:
        return "deepseek" if has_ds else ""
    if ("anthropic" in pref or "claude" in pref) and "auto" not in pref:
        return "anthropic" if has_an else ""
    # Auto: prefer DeepSeek if configured, otherwise Anthropic
    if has_ds:
        return "deepseek"
    if has_an:
        return "anthropic"
    return ""


def _speech_text(text: str) -> str:
    """Strip markdown / links that sound bad when read aloud."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


# --- DeepSeek Chat Completions API ---

def ask_deepseek(question: str, api_key: str = "", city: str = "") -> str:
    """Answer `question` with DeepSeek API (`deepseek-chat`). Raises AIAnswerError on failure."""
    key = resolve_deepseek_key(api_key)
    if not key:
        raise AIAnswerError("Add your DeepSeek API key in Settings to hear DeepSeek answers.")

    now = datetime.now().astimezone()
    context = f"Current local date and time: {now:%A %d %B %Y, %H:%M} ({now.tzname()})."
    if city.strip():
        context += f" The user is in {city.strip()}."

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
        ],
        "max_tokens": 300,
        "temperature": 0.4,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "GestureVoice/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise AIAnswerError("Your DeepSeek API key was rejected. Please check it in Settings.") from exc
        if exc.code == 402:
            raise AIAnswerError("Your DeepSeek account has insufficient balance. Please top up your API credits.") from exc
        if exc.code == 429:
            raise AIAnswerError("DeepSeek is busy right now. Please try again in a moment.") from exc
        raise AIAnswerError(f"DeepSeek returned an error, code {exc.code}.") from exc
    except Exception as exc:
        raise AIAnswerError("I couldn't reach the DeepSeek API. Please check your internet connection.") from exc

    choices = data.get("choices") or []
    content = str(choices[0].get("message", {}).get("content", "")) if choices else ""
    text = _speech_text(content)
    if not text:
        raise AIAnswerError("DeepSeek didn't return an answer. Please try asking again.")
    return text


# --- Anthropic Claude API ---

def ask_claude(question: str, api_key: str = "", city: str = "") -> str:
    """Answer `question` with Claude + web search. Raises AIAnswerError with a speakable message."""
    try:
        import anthropic
    except ImportError as exc:
        raise AIAnswerError("The Anthropic library is not installed.") from exc

    client = anthropic.Anthropic(api_key=api_key or None, timeout=45.0, max_retries=2)

    now = datetime.now().astimezone()
    context = f"Current local date and time: {now:%A %d %B %Y, %H:%M} ({now.tzname()})."
    if city.strip():
        context += f" The user is in {city.strip()}."
    messages: list[dict] = [{"role": "user", "content": f"{context}\n\nQuestion: {question}"}]

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=512,
            system=_SYSTEM_PROMPT,
            messages=messages,
        )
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
        if "authentication" in str(exc).lower():
            raise AIAnswerError("Add your DeepSeek or Anthropic API key in Settings to hear spoken answers.") from exc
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


def ask_ai(
    question: str,
    provider: str = "Auto (DeepSeek / Anthropic)",
    anthropic_key: str = "",
    deepseek_key: str = "",
    city: str = "",
) -> tuple[str, str]:
    """Dispatch `question` to the configured AI provider. Returns (answer_text, provider_label)."""
    chosen = active_ai_provider(provider, anthropic_key=anthropic_key, deepseek_key=deepseek_key)
    if chosen == "deepseek":
        return ask_deepseek(question, api_key=deepseek_key, city=city), "DeepSeek"
    if chosen == "anthropic":
        return ask_claude(question, api_key=anthropic_key, city=city), "Claude"
    raise AIAnswerError("Add your DeepSeek or Anthropic API key in Settings to use AI answers.")
