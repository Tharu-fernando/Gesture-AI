"""Persistent user settings storage in %APPDATA%\\GestureVoice\\settings.json.

Safely handles missing files, legacy configs without `voice_activation_mode`
(always migrating them to the privacy-first `push_to_talk` default), and
corrupted or partially written JSON files.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

from gesturevoice.models import (
    DEFAULT_PTT_HOTKEY,
    VALID_VOICE_ACTIVATION_MODES,
    VALID_VOICE_ENGINE_MODES,
    AppSettings,
    CommandMapping,
    default_mappings,
)

logger = logging.getLogger(__name__)

_LEGACY_GOOGLE_ENGINE_MODES = {
    "auto (google + offline sapi)",
    "google speech (online only)",
    "google only",
}
_LEGACY_OFFLINE_ENGINE_MODES = {
    "windows sapi (offline only)",
    "offline only",
}


def default_settings_path() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home())
    return Path(appdata) / "GestureVoice" / "settings.json"


def load_settings_with_meta(path: Path | None = None) -> tuple[AppSettings, bool]:
    """Load persisted AppSettings and return `(settings, migrated_from_google)`.

    Falls back safely to Push-to-Talk + Offline (private) defaults on any error.
    """
    settings = AppSettings()
    migrated_from_google = False
    cfg_path = path or default_settings_path()
    if not cfg_path.is_file():
        return settings, False

    try:
        raw_text = cfg_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            logger.warning("Settings file %s is not a JSON object; using defaults.", cfg_path)
            return settings, False
    except Exception as exc:
        logger.warning("Could not read settings file %s (%s); using Push-to-Talk defaults.", cfg_path, exc)
        return settings, False

    # Apply known fields with strict validation
    for field_name in asdict(settings):
        if field_name not in data:
            continue
        val = data[field_name]
        default_val = getattr(settings, field_name)
        if isinstance(default_val, bool):
            if isinstance(val, bool):
                setattr(settings, field_name, val)
        elif isinstance(default_val, int):
            if isinstance(val, int) and not isinstance(val, bool):
                setattr(settings, field_name, val)
        elif isinstance(default_val, float):
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                setattr(settings, field_name, float(val))
        elif isinstance(default_val, str):
            if isinstance(val, str):
                setattr(settings, field_name, val)

    # Privacy-first migration: existing users with no saved `voice_activation_mode`
    # (or an invalid value) MUST get Push-to-Talk.
    saved_mode = data.get("voice_activation_mode")
    if not isinstance(saved_mode, str) or saved_mode not in VALID_VOICE_ACTIVATION_MODES:
        settings.voice_activation_mode = "push_to_talk"
    else:
        settings.voice_activation_mode = saved_mode  # type: ignore[assignment]

    # Offline-first speech engine migration: move old Google-first users to "offline_private"
    # and mark `offline_migration_notice_shown = False` so the UI informs them once.
    saved_engine = data.get("voice_engine_mode")
    if isinstance(saved_engine, str):
        low_eng = saved_engine.strip().lower()
        if saved_engine in VALID_VOICE_ENGINE_MODES:
            settings.voice_engine_mode = saved_engine  # type: ignore[assignment]
        elif low_eng in _LEGACY_GOOGLE_ENGINE_MODES:
            settings.voice_engine_mode = "offline_private"
            settings.offline_migration_notice_shown = False
            migrated_from_google = True
            logger.info("Migrated legacy speech setting '%s' to 'offline_private'.", saved_engine)
        elif low_eng in _LEGACY_OFFLINE_ENGINE_MODES:
            settings.voice_engine_mode = "offline_private"
        else:
            settings.voice_engine_mode = "offline_private"
    else:
        settings.voice_engine_mode = "offline_private"

    # Never allow online backup mode without explicit stored consent
    if settings.voice_engine_mode == "offline_then_online_backup" and not settings.online_backup_consented:
        settings.voice_engine_mode = "offline_private"

    if not settings.ptt_hotkey.strip():
        settings.ptt_hotkey = DEFAULT_PTT_HOTKEY
    if not settings.wake_word.strip():
        settings.wake_word = "Hey GestureVoice"

    # Keep legacy boolean synced with the single source of truth
    settings.wake_word_enabled = settings.voice_activation_mode == "wake_word"
    return settings, migrated_from_google


def load_settings(path: Path | None = None) -> AppSettings:
    """Load persisted AppSettings, falling back safely to Push-to-Talk defaults on any error."""
    settings, _migrated = load_settings_with_meta(path)
    return settings


def save_settings(settings: AppSettings, path: Path | None = None) -> bool:
    """Atomically save AppSettings to %APPDATA%\\GestureVoice\\settings.json."""
    cfg_path = path or default_settings_path()
    try:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(settings)
        payload["wake_word_enabled"] = settings.voice_activation_mode == "wake_word"
        tmp_path = cfg_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, cfg_path)
        return True
    except Exception as exc:
        logger.warning("Failed to save settings to %s: %s", cfg_path, exc)
        return False


def _mappings_path(settings_path: Path | None = None) -> Path:
    base = settings_path or default_settings_path()
    return base.with_name("mappings.json")


def load_mappings(settings_path: Path | None = None) -> list[CommandMapping]:
    """Load persisted mapping ON/OFF overrides and user custom mappings safely."""
    merged = default_mappings()
    mpath = _mappings_path(settings_path)
    if not mpath.is_file():
        return merged
    try:
        raw = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return merged
    except Exception as exc:
        logger.warning("Could not read mappings file %s (%s); using defaults.", mpath, exc)
        return merged

    enabled_map = raw.get("enabled_overrides")
    if isinstance(enabled_map, dict):
        for m in merged:
            if m.id in enabled_map and isinstance(enabled_map[m.id], bool):
                m.enabled = enabled_map[m.id]

    known_ids = {m.id for m in merged}
    custom_list = raw.get("custom_mappings")
    if isinstance(custom_list, list):
        for item in custom_list:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id", "")).strip()
            mod = item.get("modality")
            trig = str(item.get("trigger", "")).strip()
            act = str(item.get("action", "")).strip()
            if not mid or mid in known_ids or mod not in ("gesture", "voice") or not trig or not act:
                continue
            merged.append(
                CommandMapping(
                    id=mid,
                    modality=mod,
                    trigger=trig,
                    action=act,
                    description=str(item.get("description", "Custom user command mapping.")),
                    category=str(item.get("category", "General")),
                    enabled=bool(item.get("enabled", True)),
                )
            )
            known_ids.add(mid)
    return merged


def save_mappings(mappings: list[CommandMapping], settings_path: Path | None = None) -> bool:
    """Atomically save built-in mapping ON/OFF states and custom user mappings."""
    mpath = _mappings_path(settings_path)
    default_ids = {m.id for m in default_mappings()}
    enabled_overrides = {m.id: bool(m.enabled) for m in mappings if m.id in default_ids}
    custom_mappings = [asdict(m) for m in mappings if m.id not in default_ids]
    try:
        mpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = mpath.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {"enabled_overrides": enabled_overrides, "custom_mappings": custom_mappings},
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, mpath)
        return True
    except Exception as exc:
        logger.warning("Failed to save mappings to %s: %s", mpath, exc)
        return False
