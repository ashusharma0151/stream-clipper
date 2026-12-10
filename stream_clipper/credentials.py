"""Secure API key storage using the platform credential store, masking, and error sanitization."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

from .config import BASE

KEYRING_SERVICE = "StreamClipper"

PROVIDER_ENV_VARS = {
    "omniroute": "OMNIROUTE_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

_BACKEND_CACHE: tuple[bool, object | None, str] | None = None
_KEYRING_CACHE: dict[str, str] = {}
_KEYRING_ACCESS_DENIED = False


def clear_cache():
    global _BACKEND_CACHE, _KEYRING_ACCESS_DENIED
    _BACKEND_CACHE = None
    _KEYRING_ACCESS_DENIED = False
    _KEYRING_CACHE.clear()


def _backend_info() -> tuple[bool, object | None, str]:
    global _BACKEND_CACHE
    if _BACKEND_CACHE is not None:
        return _BACKEND_CACHE
    try:
        import keyring
        from keyring.backends import fail

        kr = keyring.get_keyring()
        name = type(kr).__name__
        if isinstance(kr, fail.Keyring) or "Fail" in name or "Null" in name:
            # PyInstaller frozen builds can miss importlib.metadata entry points; instantiate OS backend directly.
            direct_kr = None
            if os.name == "nt":
                try:
                    from keyring.backends.Windows import WinVaultKeyring
                    direct_kr = WinVaultKeyring()
                    if direct_kr.priority >= 0:
                        keyring.set_keyring(direct_kr)
                        kr = direct_kr
                        name = type(kr).__name__
                except Exception:
                    direct_kr = None
            elif sys.platform == "darwin":
                try:
                    from keyring.backends.macOS import Keyring as MacKeyring
                    direct_kr = MacKeyring()
                    keyring.set_keyring(direct_kr)
                    kr = direct_kr
                    name = type(kr).__name__
                except Exception:
                    direct_kr = None
            if isinstance(kr, fail.Keyring) or "Fail" in name or "Null" in name:
                _BACKEND_CACHE = (False, None, name)
                return _BACKEND_CACHE
        labels = {
            "WinVaultKeyring": "Windows Credential Manager",
            "Keyring": "macOS Keychain",
            "SecretService": "Secret Service (libsecret)",
        }
        _BACKEND_CACHE = (True, keyring, labels.get(name, name))
        return _BACKEND_CACHE
    except Exception as e:
        _BACKEND_CACHE = (False, None, f"unavailable ({type(e).__name__})")
        return _BACKEND_CACHE


def storage_status() -> dict:
    ok, _, label = _backend_info()
    if ok and _KEYRING_ACCESS_DENIED:
        return {"available": False, "label": f"Access denied ({label})"}
    return {"available": ok, "label": label if ok else f"Unavailable ({label})"}


def _account_name(provider: str) -> str:
    p = provider.strip().lower()
    if p not in PROVIDER_ENV_VARS:
        raise ValueError(f"unsupported key provider: {provider}")
    return f"api_key:{p}"


def _read_key_and_source(provider: str) -> tuple[str, str]:
    global _KEYRING_ACCESS_DENIED
    p = provider.strip().lower()
    if p not in PROVIDER_ENV_VARS:
        return "", "none"
    if p in _KEYRING_CACHE and _KEYRING_CACHE[p]:
        return _KEYRING_CACHE[p], "keyring"
    if p not in _KEYRING_CACHE:
        ok, kr, _ = _backend_info()
        if ok and kr is not None and not _KEYRING_ACCESS_DENIED:
            try:
                val = kr.get_password(KEYRING_SERVICE, _account_name(p))
                if val and val.strip():
                    _KEYRING_CACHE[p] = val.strip()
                    return _KEYRING_CACHE[p], "keyring"
                _KEYRING_CACHE[p] = ""
            except Exception as e:
                low = str(e).lower()
                if "access is denied" in low or getattr(e, "winerror", None) == 5:
                    _KEYRING_ACCESS_DENIED = True
        else:
            _KEYRING_CACHE[p] = ""
    env_var = PROVIDER_ENV_VARS[p]
    env_val = (os.environ.get(env_var) or "").strip()
    if env_val:
        return env_val, "env"
    return "", "none"


def get_api_key(provider: str) -> str:
    """Return the stored API key from the OS credential store (or env fallback), never from config.toml."""
    return _read_key_and_source(provider)[0]


def get_api_key_source(provider: str) -> str:
    return _read_key_and_source(provider)[1]


def set_api_key(provider: str, key: str) -> dict:
    """Store an API key in the platform credential store (never in plain-text config or .env)."""
    p = provider.strip().lower()
    acct = _account_name(p)
    cleaned = (key or "").strip()
    if not cleaned:
        raise ValueError("API key cannot be empty")
    ok, kr, label = _backend_info()
    if not ok or kr is None:
        raise RuntimeError(
            f"Secure credential store is unavailable ({label}). "
            f"Set {PROVIDER_ENV_VARS[p]} in your environment instead of plain-text config."
        )
    kr.set_password(KEYRING_SERVICE, acct, cleaned)
    os.environ.pop(PROVIDER_ENV_VARS[p], None)
    _KEYRING_CACHE[p] = cleaned
    return get_key_status(p)


def _strip_env_var_from_dotenv(env_var: str, dotenv_path: Path | None = None):
    p = dotenv_path or (BASE / ".env")
    if not p.exists():
        return
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        kept = [ln for ln in lines if not ln.strip().startswith(f"{env_var}=")]
        if len(kept) != len(lines):
            p.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    except OSError:
        pass


def remove_api_key(provider: str, dotenv_path: Path | None = None) -> dict:
    """Delete an API key from the platform credential store, process env, and .env if present."""
    p = provider.strip().lower()
    acct = _account_name(p)
    ok, kr, _ = _backend_info()
    if ok and kr is not None:
        try:
            kr.delete_password(KEYRING_SERVICE, acct)
        except Exception:
            pass
    env_var = PROVIDER_ENV_VARS[p]
    os.environ.pop(env_var, None)
    _strip_env_var_from_dotenv(env_var, dotenv_path=dotenv_path)
    _KEYRING_CACHE[p] = ""
    return get_key_status(p)


def mask_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 4:
        return "••••"
    return "••••••••" + k[-4:]


def get_key_status(provider: str) -> dict:
    key = get_api_key(provider)
    return {
        "configured": bool(key),
        "masked": mask_key(key),
        "source": get_api_key_source(provider) if key else "none",
    }


def all_key_statuses() -> dict[str, dict]:
    return {p: get_key_status(p) for p in PROVIDER_ENV_VARS}


def sanitize_error(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact any stored or passed API keys before logging or returning error strings."""
    out = str(text or "")
    secrets = list(extra_secrets)
    for p in PROVIDER_ENV_VARS:
        k = get_api_key(p)
        if k:
            secrets.append(k)
    for s in secrets:
        s = (s or "").strip()
        if len(s) >= 6 and s in out:
            out = out.replace(s, mask_key(s))
    return out
