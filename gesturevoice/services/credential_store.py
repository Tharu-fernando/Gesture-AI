"""Windows Credential Manager storage for user-supplied online speech API keys.

Uses Windows' native `advapi32.dll` (`CredWriteW`, `CredReadW`, `CredDeleteW`, `CredFree`)
with zero external dependencies. Credentials are NEVER stored in plain-text JSON files
and NEVER written to logs.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import platform

logger = logging.getLogger(__name__)

ONLINE_SPEECH_CRED_TARGET = "GestureVoice/OnlineSpeechAPIKey"

_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def save_secret(target_name: str, secret: str) -> bool:
    """Save a secret into Windows Credential Manager (never plain text or logs)."""
    if platform.system() != "Windows":
        logger.warning("Windows Credential Manager is unavailable on %s.", platform.system())
        return False
    cleaned = (secret or "").strip()
    if not cleaned:
        return delete_secret(target_name)

    try:
        blob_bytes = cleaned.encode("utf-16-le")
        blob_arr = (ctypes.c_byte * len(blob_bytes)).from_buffer_copy(blob_bytes)
        cred = _CREDENTIALW()
        cred.Flags = 0
        cred.Type = _CRED_TYPE_GENERIC
        cred.TargetName = target_name
        cred.Comment = "GestureVoice user-supplied API credential"
        cred.CredentialBlobSize = len(blob_bytes)
        cred.CredentialBlob = ctypes.cast(blob_arr, ctypes.POINTER(ctypes.c_byte))
        cred.Persist = _CRED_PERSIST_LOCAL_MACHINE
        cred.UserName = "GestureVoiceUser"

        advapi32 = ctypes.windll.advapi32
        advapi32.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
        advapi32.CredWriteW.restype = wintypes.BOOL
        ok = bool(advapi32.CredWriteW(ctypes.byref(cred), 0))
        if not ok:
            logger.warning("Windows Credential Manager CredWriteW failed for target %s.", target_name)
        return ok
    except Exception as exc:
        logger.warning("Failed to store credential in Windows Credential Manager: %s", exc)
        return False


def load_secret(target_name: str) -> str:
    """Load a secret from Windows Credential Manager, returning '' if absent."""
    if platform.system() != "Windows":
        return ""
    try:
        advapi32 = ctypes.windll.advapi32
        advapi32.CredReadW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
        ]
        advapi32.CredReadW.restype = wintypes.BOOL
        advapi32.CredFree.argtypes = [ctypes.c_void_p]
        advapi32.CredFree.restype = None

        pcred = ctypes.POINTER(_CREDENTIALW)()
        ok = bool(advapi32.CredReadW(target_name, _CRED_TYPE_GENERIC, 0, ctypes.byref(pcred)))
        if not ok or not pcred:
            return ""
        try:
            cred = pcred.contents
            size = int(cred.CredentialBlobSize)
            if size <= 0 or not cred.CredentialBlob:
                return ""
            raw = ctypes.string_at(cred.CredentialBlob, size)
            return raw.decode("utf-16-le", errors="ignore").strip()
        finally:
            advapi32.CredFree(pcred)
    except Exception as exc:
        logger.warning("Failed to read credential from Windows Credential Manager: %s", exc)
        return ""


def delete_secret(target_name: str) -> bool:
    """Remove a secret from Windows Credential Manager."""
    if platform.system() != "Windows":
        return False
    try:
        advapi32 = ctypes.windll.advapi32
        advapi32.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        advapi32.CredDeleteW.restype = wintypes.BOOL
        return bool(advapi32.CredDeleteW(target_name, _CRED_TYPE_GENERIC, 0))
    except Exception as exc:
        logger.warning("Failed to delete credential from Windows Credential Manager: %s", exc)
        return False


def has_secret(target_name: str) -> bool:
    return bool(load_secret(target_name))
