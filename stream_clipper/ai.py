"""Whisper transcription, Gemini analysis, Ollama local fallback, and Hinglish cleanup."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .credentials import get_api_key, sanitize_error
from .hinglish import has_devanagari, transliterate_to_hinglish
from .media import FFMPEG, audio_chunks, run
from .state import lamp, log

_WHISPER = None
_CUDA_DISABLED = False
_BAD_KEYS: dict[str, set[str]] = {}

PROVIDER_CATALOG = {
    "omniroute": {
        "id": "omniroute",
        "label": "OmniRoute",
        "requires_key": True,
        "has_base_url": True,
        "default_url": "http://localhost:20128/v1",
        "default_model": "auto",
        "models": ["auto"],
        "free_tier_note": "OpenAI-compatible AI gateway (local default http://localhost:20128/v1 or OmniRoute Cloud). Supports 'auto' routing and provider-prefixed models.",
    },
    "gemini": {
        "id": "gemini",
        "label": "Google AI Studio (Gemini)",
        "requires_key": True,
        "has_base_url": False,
        "default_url": "",
        "default_model": "gemini-3.5-flash-lite",
        "models": ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"],
        "free_tier_note": "Free tier via Google AI Studio (dynamic RPM/RPD limits per project; free-tier prompts may be used by Google to improve products). Supports audio + text.",
    },
    "groq": {
        "id": "groq",
        "label": "Groq (Free Tier)",
        "requires_key": True,
        "has_base_url": False,
        "default_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-20b",
        "models": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
        "free_tier_note": "Free tier (~30 RPM, 1,000 RPD, ~8K TPM depending on model; no credit card required). Use Refresh Models to see live account models.",
    },
    "openrouter": {
        "id": "openrouter",
        "label": "OpenRouter (Free Tier)",
        "requires_key": True,
        "has_base_url": False,
        "default_url": "https://openrouter.ai/api/v1",
        "default_model": "openrouter/free",
        "models": ["openrouter/free"],
        "free_tier_note": "Free tier (20 RPM, 50 RPD default or 1,000 RPD with $10 credit). Uses openrouter/free auto-router or live :free models.",
    },
    "ollama": {
        "id": "ollama",
        "label": "Ollama (Local)",
        "requires_key": False,
        "has_base_url": True,
        "default_url": "http://localhost:11434",
        "default_model": "qwen2.5:3b",
        "models": ["qwen2.5:3b", "qwen2.5:7b"],
        "free_tier_note": "100% free local inference on your PC via Ollama (no API key required).",
    },
}


class AIProviderError(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def clear_bad_key_cache(provider: str | None = None):
    if provider:
        _BAD_KEYS.pop(provider.strip().lower(), None)
    else:
        _BAD_KEYS.clear()


def _provider_display(provider: str) -> str:
    return (PROVIDER_CATALOG.get(provider) or {}).get("label", provider)


def _classify_ai_error(provider: str, exc: Exception, model: str = "", extra_secret: str = "") -> AIProviderError:
    if isinstance(exc, AIProviderError):
        return exc
    import urllib.error

    pname = _provider_display(provider)
    raw = sanitize_error(str(exc), (extra_secret,))
    low = raw.lower()

    if isinstance(exc, urllib.error.HTTPError):
        code = exc.code
        try:
            body = exc.read().decode("utf-8", "replace")
            raw = sanitize_error(f"HTTP {code}: {body[:240]}", (extra_secret,))
            low = raw.lower()
        except Exception:
            raw = f"HTTP {code}"
            low = raw.lower()
        if code in (401, 403) or (code == 400 and ("api key" in low or "invalid_argument" in low or "unauthorized" in low)):
            return AIProviderError("invalid_key", f"Invalid or unauthorized API key for {pname}. Check or update your key.")
        if code == 429 or "rate limit" in low or "quota" in low or "resource_exhausted" in low:
            return AIProviderError("rate_limit", f"Rate limit reached on {pname}. Wait a moment or switch provider/model.")
        if code == 404 or "model" in low and ("not found" in low or "does not exist" in low or "unavailable" in low or "unknown" in low):
            m_lbl = f" '{model}'" if model else ""
            return AIProviderError("unavailable_model", f"Model{m_lbl} is unavailable on {pname}. Refresh models or pick another model.")
        return AIProviderError("other", f"{pname} error ({code}): {raw[:180]}")

    if any(k in low for k in ("api key not valid", "api_key_invalid", "invalid api key", "incorrect api key", "unauthorized", "permission_denied", "401", "403")):
        return AIProviderError("invalid_key", f"Invalid or unauthorized API key for {pname}. Check or update your key.")
    if any(k in low for k in ("429", "rate limit", "rate_limit", "quota", "resource_exhausted", "too many requests")):
        return AIProviderError("rate_limit", f"Rate limit reached on {pname}. Wait a moment or switch provider/model.")
    if "503" in low or "high demand" in low or ("unavailable" in low and "model" not in low):
        return AIProviderError("rate_limit", f"{pname} is temporarily busy (high demand). Try again shortly or pick another model.")
    if ("model" in low and any(k in low for k in ("not found", "does not exist", "unavailable", "not supported"))) or "404" in low:
        m_lbl = f" '{model}'" if model else ""
        return AIProviderError("unavailable_model", f"Model{m_lbl} is unavailable on {pname}. Refresh models or pick another model.")
    if isinstance(exc, TimeoutError) or "timed out" in low or "timeout" in low:
        return AIProviderError("timeout", f"Request to {pname} timed out. Check connection or try a faster model.")
    if isinstance(exc, urllib.error.URLError) or any(k in low for k in ("connection refused", "getaddrinfo", "name resolution", "network", "unreachable", "ssl", "eof")):
        return AIProviderError("network", f"Network error connecting to {pname}: {raw[:160]}")
    return AIProviderError("other", f"{pname} error: {raw[:180]}")


def _cuda_usable() -> bool:
    if _CUDA_DISABLED:
        return False
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() <= 0:
            return False
    except Exception:
        return False
    if os.name == "nt":
        import ctypes
        for dll in ("cublas64_12.dll", "cublasLt64_12.dll"):
            try:
                ctypes.WinDLL(dll)
            except OSError:
                return False
    return True


_DEFAULT_HINGLISH_PROMPT = "Bhai, yaar, sorry, chalo, arre."
_LEGACY_HINGLISH_PROMPT = "Yaar ye kya hua! Bhai dekh dekh, are nahi nahi, gaadi utha le."


def whisper_language(cfg):
    lang = cfg.stream.language.lower()
    if lang == "hinglish":
        # Using "en" + Roman Hinglish prompt keeps Whisper in Latin script so mixed Hindi/English decodes cleanly without Urdu/Devanagari drift
        return "en"
    return {"hindi": "hi", "english": "en"}.get(lang, lang)


def whisper_initial_prompt(cfg) -> str | None:
    """Return a script-matched Whisper prompt that avoids legacy prompt echoing."""
    raw = str(getattr(getattr(cfg, "whisper", None), "prompt", "") or "").strip()
    lang = getattr(getattr(cfg, "stream", None), "language", "").lower()
    if lang == "hinglish":
        if not raw or raw == _LEGACY_HINGLISH_PROMPT or has_devanagari(raw):
            return _DEFAULT_HINGLISH_PROMPT
        return raw
    return raw or None


def _load_whisper_model(size: str, device: str, ctype: str):
    from faster_whisper import WhisperModel
    kw = {"cpu_threads": max(2, min(8, (os.cpu_count() or 4) // 2))} if device == "cpu" else {}
    try:
        return WhisperModel(size, device=device, compute_type=ctype, local_files_only=True, **kw)
    except Exception:
        return WhisperModel(size, device=device, compute_type=ctype, **kw)


def get_whisper(cfg, force_cpu: bool = False):
    global _WHISPER
    if _WHISPER is None or force_cpu:
        use_cuda = (not force_cpu) and _cuda_usable()
        device, ctype = ("cuda", "float16") if use_cuda else ("cpu", "int8")
        size = cfg.whisper.model
        if size == "auto":
            size = "large-v3" if device == "cuda" else "base"
        lamp("whisper", "warn", f"loading {size} on {device}")
        log(f"loading the speech model ({size} on {device}), first time downloads it")
        try:
            _WHISPER = _load_whisper_model(size, device, ctype)
        except Exception as e:
            if device == "cuda":
                global _CUDA_DISABLED
                _CUDA_DISABLED = True
                log(f"CUDA speech model failed ({str(e)[:100]}), switching to CPU")
                size = "base" if cfg.whisper.model == "auto" else cfg.whisper.model
                _WHISPER = _load_whisper_model(size, "cpu", "int8")
                device = "cpu"
            else:
                raise
        lamp("whisper", "ok", f"{size} on {device}")
    return _WHISPER


_WHISPER_LOCK = threading.RLock()


def transcribe(cfg, media: Path) -> list[dict]:
    with _WHISPER_LOCK:
        return _transcribe_unlocked(cfg, media)


def _transcribe_unlocked(cfg, media: Path) -> list[dict]:
    global _WHISPER, _CUDA_DISABLED
    pcm = np.frombuffer(b"".join(audio_chunks(media)), dtype=np.float32)
    if pcm.size == 0:
        return []
    for attempt in range(2):
        force_cpu = attempt == 1
        model = get_whisper(cfg, force_cpu=force_cpu)
        is_cpu = getattr(getattr(model, "model", None), "device", "cpu") == "cpu" or _CUDA_DISABLED or force_cpu
        beam = 2 if is_cpu else 5
        try:
            min_prob = float(getattr(getattr(cfg, "whisper", None), "min_word_prob", 0.30) or 0.30)
            segs, _ = model.transcribe(
                pcm, word_timestamps=True, language=whisper_language(cfg),
                initial_prompt=whisper_initial_prompt(cfg), vad_filter=True, beam_size=beam,
                condition_on_previous_text=False,
            )
            words = []
            hinglish_mode = getattr(getattr(cfg, "stream", None), "language", "").lower() == "hinglish"
            for s in segs:
                seg_avg_lp = float(getattr(s, "avg_logprob", 0.0) or 0.0)
                seg_no_speech = float(getattr(s, "no_speech_prob", 0.0) or 0.0)
                if seg_no_speech > 0.85 and seg_avg_lp < -1.1:
                    continue
                for w in (s.words or []):
                    t = (w.word or "").replace("\ufffd", "").strip()
                    if not t:
                        continue
                    prob = float(getattr(w, "probability", 1.0) if getattr(w, "probability", None) is not None else 1.0)
                    if prob < min_prob:
                        continue
                    if hinglish_mode:
                        if has_devanagari(t):
                            t = transliterate_to_hinglish(t)
                        # Drop stray Urdu/Arabic tokens on low-resource CPU models if clean Hinglish desired
                        if re.search(r"[\u0600-\u06FF]", t):
                            continue
                    words.append({"start": float(w.start), "end": float(w.end), "text": t, "prob": round(prob, 3)})
            return words
        except Exception as e:
            err_l = str(e).lower()
            if attempt == 0 and any(k in err_l for k in ("cublas", "cudnn", "cuda", "out of memory", "library")):
                _CUDA_DISABLED = True
                _WHISPER = None
                log(f"CUDA speech recognition failed ({str(e)[:100]}), falling back to CPU")
                continue
            raise
    return []


_VIDEO_TYPE_DESC = {
    "auto": "short-form video clip",
    "talking_head": "talking-head solo creator video",
    "podcast": "podcast or multi-speaker conversation",
    "webinar": "webinar, presentation, slides, or screen-share talk",
    "product_demo": "product demo, screen recording, or walkthrough",
    "gaming": "gaming live stream or reaction",
    "sports": "sports match or highlight clip",
}


def ai_prompt(cfg, item, words, dur, audio: bool = True, options: dict | None = None) -> str:
    opts = options or {}
    lang = {"hinglish": "Hinglish (Hindi written in Roman/English letters)", "hindi": "Hindi (Devanagari script)",
            "english": "English"}.get(cfg.stream.language.lower(), cfg.stream.language)
    vtype = str(opts.get("video_type") or "auto").lower()
    vdesc = _VIDEO_TYPE_DESC.get(vtype, "short-form video clip")
    ai_inst = str(opts.get("ai_instructions") or "").strip()
    open_hook = bool(opts.get("open_on_hook", False))
    want_broll = bool(opts.get("ai_broll", False))
    numbered = "\n".join(f"{i}: [{w['start']:.2f}-{w['end']:.2f}] {w['text']}" for i, w in enumerate(words)) or "(no speech was recognised)"
    compact_tx = " ".join(f"[{w['start']:.1f}s] {w['text']}" if i % 6 == 0 else w["text"] for i, w in enumerate(words)) or "(no speech was recognised)"

    extra_jobs = []
    extra_keys = []
    if open_hook:
        extra_jobs.append(
            "7. hook_start: float seconds (between 0 and half the clip duration) where the strongest hook line starts so throat-clearing is trimmed; "
            "hook_text: short 3-7 word punchy hook title card."
        )
        extra_keys.append("hook_start (number), hook_text (string)")
    if want_broll:
        extra_jobs.append(
            "8. broll: up to 3 objects {\"keyword\": \"character, person, place, or visual subject mentioned\", \"start\": float seconds, \"end\": float seconds} "
            "where a matching B-roll image should pop up at that exact spoken word."
        )
        extra_keys.append('broll (array of {"keyword": string, "start": number, "end": number})')

    inst_block = f"\nUser AI instructions (prioritize these when scoring and titling): {ai_inst}\n" if ai_inst else ""
    brief = str(opts.get("focus_brief") or "").strip() if opts.get("focus_brief_custom") else ""
    if brief:
        inst_block += (f"\nThe creator ONLY wants clips of this: {brief}. If this clip does not clearly show that, "
                       "score it 1-3 no matter how loud or funny it is.\n")
    extra_block = ("\n" + "\n".join(extra_jobs)) if extra_jobs else ""
    extra_key_str = (", " + ", ".join(extra_keys)) if extra_keys else ""

    if audio:
        words_job = (
            f"\n6. words: for EVERY numbered word below return {{\"i\": its number, \"text\": the word written in {lang}, \"speaker\": \"me\" | \"friend\" | \"game\"}}.\n"
            f"   Same count, same order. \"me\" is the main speaker/streamer, \"friend\" is another real person/guest, \"game\" is a background character, NPC or radio."
        )
        words_key = ', words (array of {"i": index, "text": word, "speaker": "me"|"friend"|"game"})'
        tx_block = numbered
    else:
        words_job = ""
        words_key = ""
        tx_block = compact_tx[:1800]

    return f"""You are the editor of a viral short-form channel ({vdesc}).
Topic / Game / Subject: {cfg.stream.game}. Use this context naturally in titles when relevant.
Channel style: {cfg.stream.style_hint}{inst_block}
{'You hear' if audio else 'You cannot hear the audio. You only get the transcript of'} a {dur:.0f}-second clip. It was picked because of: {', '.join(sorted(item['kinds']))} ({'; '.join(item.get('detail', []))}).

Do these jobs:
1. score: integer 1-10 answering "will this work as a viral clip today?". Filler, small talk, or dead air is 1-4. A clear funny, insightful, shocking or skillful moment with build-up and a payoff is 7-10.
2. title: at most 70 characters, written in {lang}.
3. hashtags: 3 to 5 words without the # sign.
4. mood: one of funny, hype, fail, shock, wholesome, skill, other.
5. reason: one short sentence on why you gave that score.{words_job}{extra_block}

Speech recognition output (it can contain mistakes):
{tx_block}

Reply with a single JSON object filling every field (do not leave title, hashtags, mood, or reason empty), with keys: score (1-10 integer), title (string), hashtags (3-5 strings), mood (string), reason (short sentence){words_key}{extra_key_str}."""


def parse_ai_json(text: str) -> dict:
    txt = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        out = json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            raise
        out = json.loads(m.group(0))
    if isinstance(out, list):
        out = out[0] if out and isinstance(out[0], dict) else {}
    if "score" in out:
        out["score"] = max(1, min(10, int(round(float(out.get("score", 5))))))
    return out


def parse_ai_json_list(text: str) -> list[dict]:
    """Parse an AI JSON list response (either top-level array or wrapper object)."""
    txt = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    parsed = None
    try:
        parsed = json.loads(txt)
    except json.JSONDecodeError:
        m_arr = re.search(r"\[.*\]", txt, flags=re.S)
        if m_arr:
            parsed = json.loads(m_arr.group(0))
        else:
            m_obj = re.search(r"\{.*\}", txt, flags=re.S)
            if not m_obj:
                raise
            parsed = json.loads(m_obj.group(0))
    if isinstance(parsed, dict):
        for k in ("clips", "moments", "results", "picks", "items", "data"):
            if isinstance(parsed.get(k), list):
                parsed = parsed[k]
                break
        else:
            for v in parsed.values():
                if isinstance(v, list):
                    parsed = v
                    break
            else:
                parsed = [parsed] if parsed else []
    if not isinstance(parsed, list):
        return []
    return [row for row in parsed if isinstance(row, dict)]


def _find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        cand = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
        if cand.exists():
            return str(cand)
    return None


def ensure_ollama(cfg):
    import urllib.request
    base = cfg.ai.local_url.rstrip("/")
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=2):
            return
    except Exception:
        pass
    host = (urlparse(base).hostname or "").lower()
    if host not in ("localhost", "127.0.0.1", "::1"):
        return
    exe = _find_ollama()
    if not exe:
        return
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    for _ in range(16):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(base + "/api/tags", timeout=2):
                return
        except Exception:
            pass


def _normalize_openai_base_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u:
        return u
    parsed = urlparse(u)
    if not parsed.path or parsed.path == "/":
        return u + "/v1"
    return u


def _provider_config(cfg, provider: str) -> tuple[str, str]:
    p = (provider or "gemini").strip().lower()
    if p == "omniroute":
        url = _normalize_openai_base_url(getattr(cfg.ai, "omniroute_url", "") or PROVIDER_CATALOG["omniroute"]["default_url"])
        mdl = (getattr(cfg.ai, "omniroute_model", "") or PROVIDER_CATALOG["omniroute"]["default_model"]).strip()
        return url, mdl
    if p == "groq":
        return PROVIDER_CATALOG["groq"]["default_url"], (getattr(cfg.ai, "groq_model", "") or PROVIDER_CATALOG["groq"]["default_model"]).strip()
    if p == "openrouter":
        return PROVIDER_CATALOG["openrouter"]["default_url"], (getattr(cfg.ai, "openrouter_model", "") or PROVIDER_CATALOG["openrouter"]["default_model"]).strip()
    if p == "ollama":
        return (getattr(cfg.ai, "local_url", "") or PROVIDER_CATALOG["ollama"]["default_url"]).strip(), (getattr(cfg.ai, "local_model", "") or "qwen2.5:3b").strip()
    return "", (getattr(cfg.ai, "model", "") or PROVIDER_CATALOG["gemini"]["default_model"]).strip()


def _openai_headers(provider: str, api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "User-Agent": "StreamClipper/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://stream-clipper.local"
        headers["X-Title"] = "Stream Clipper"
    return headers


def _openai_chat_text(
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.3,
    json_mode: bool = True,
    timeout: int = 45,
) -> str:
    import urllib.error
    import urllib.request

    if not api_key:
        raise AIProviderError("invalid_key", f"No API key configured for {_provider_display(provider)}.")
    if api_key in _BAD_KEYS.get(provider, set()):
        raise AIProviderError("invalid_key", f"API key for {_provider_display(provider)} was rejected (update it in Settings).")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = _openai_headers(provider, api_key)

    for use_rf in ((True, False) if json_mode else (False,)):
        payload: dict = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if use_rf:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise AIProviderError("other", f"{_provider_display(provider)} returned an empty response.")
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            return str(content)
        except urllib.error.HTTPError as he:
            # Retry once without response_format if the routed model doesn't support json_object mode
            if use_rf and he.code == 400:
                try:
                    err_txt = he.read().decode("utf-8", "replace")
                except Exception:
                    err_txt = ""
                low_err = err_txt.lower()
                if "api key" in low_err or "unauthorized" in low_err:
                    _BAD_KEYS.setdefault(provider, set()).add(api_key)
                    raise AIProviderError("invalid_key", f"Invalid or unauthorized API key for {_provider_display(provider)}.")
                if "model" in low_err and ("not found" in low_err or "does not exist" in low_err):
                    raise AIProviderError("unavailable_model", f"Model '{model}' is unavailable on {_provider_display(provider)}.")
                continue
            cerr = _classify_ai_error(provider, he, model=model, extra_secret=api_key)
            if cerr.kind == "invalid_key":
                _BAD_KEYS.setdefault(provider, set()).add(api_key)
            raise cerr
        except Exception as e:
            cerr = _classify_ai_error(provider, e, model=model, extra_secret=api_key)
            if cerr.kind == "invalid_key":
                _BAD_KEYS.setdefault(provider, set()).add(api_key)
            raise cerr
    raise AIProviderError("other", f"{_provider_display(provider)} did not respond.")


def list_provider_models(cfg, provider: str, api_key: str = "", base_url: str = "") -> list[str]:
    import urllib.request

    p = (provider or "gemini").strip().lower()
    if p not in PROVIDER_CATALOG:
        raise ValueError(f"unknown provider: {provider}")
    info = PROVIDER_CATALOG[p]
    defaults = list(info["models"])
    def_url, _ = _provider_config(cfg, p)
    url = (base_url or def_url).strip()
    if p == "omniroute":
        url = _normalize_openai_base_url(url)
    key = (api_key or (get_api_key(p) if info["requires_key"] else "")).strip()

    if p == "ollama":
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=4) as r:
                body = json.loads(r.read().decode("utf-8"))
            names = [m.get("name", "") for m in body.get("models", []) if m.get("name")]
            return names or defaults
        except Exception as e:
            raise _classify_ai_error(p, e)

    if p == "gemini":
        if not key:
            return defaults
        try:
            from google import genai
            client = genai.Client(api_key=key)
            found = []
            for m in client.models.list():
                name = str(getattr(m, "name", "") or "").replace("models/", "")
                actions = getattr(m, "supported_actions", None) or []
                if (
                    name.startswith("gemini-")
                    and "image" not in name
                    and "embedding" not in name
                    and "nano-banana" not in name
                    and (not actions or "generateContent" in actions)
                ):
                    found.append(name)
            merged = list(dict.fromkeys([*defaults, *found[:20]]))
            return merged
        except Exception as e:
            raise _classify_ai_error(p, e, extra_secret=key)

    if not key:
        return defaults
    try:
        req = urllib.request.Request(url.rstrip("/") + "/models", headers=_openai_headers(p, key))
        with urllib.request.urlopen(req, timeout=8) as r:
            body = json.loads(r.read().decode("utf-8"))
        rows = body.get("data") or body.get("models") or []
        if p == "openrouter":
            free_ids = []
            for row in rows:
                mid = str(row.get("id") or "")
                if mid == "openrouter/free" or mid.endswith(":free"):
                    free_ids.append(mid)
            return list(dict.fromkeys(["openrouter/free", *sorted(free_ids)[:40]]))
        ids = [str(r.get("id") or r.get("name") or "") for r in rows if (r.get("id") or r.get("name"))]
        if p == "omniroute":
            return list(dict.fromkeys(["auto", *ids[:60]]))
        return ids[:40] or defaults
    except Exception as e:
        raise _classify_ai_error(p, e, extra_secret=key)


def test_provider_connection(cfg, provider: str, model: str = "", api_key: str = "", base_url: str = "") -> dict:
    p = (provider or "gemini").strip().lower()
    if p not in PROVIDER_CATALOG:
        return {"ok": False, "error_kind": "other", "error": f"Unknown provider: {provider}", "models": []}
    info = PROVIDER_CATALOG[p]
    def_url, def_model = _provider_config(cfg, p)
    eff_url = (base_url or def_url).strip()
    if p == "omniroute":
        eff_url = _normalize_openai_base_url(eff_url)
    eff_model = (model or def_model).strip()
    eff_key = (api_key or (get_api_key(p) if info["requires_key"] else "")).strip()

    if info["requires_key"] and not eff_key:
        return {
            "ok": False,
            "error_kind": "invalid_key",
            "error": f"Enter or save an API key for {info['label']} first.",
            "models": list(info["models"]),
        }

    t0 = time.time()
    models = list(info["models"])
    try:
        if p == "ollama":
            models = list_provider_models(cfg, p, base_url=eff_url)
            if eff_model and eff_model not in models and not any(m.split(":")[0] == eff_model for m in models):
                return {
                    "ok": False,
                    "error_kind": "unavailable_model",
                    "error": f"Model '{eff_model}' is not pulled in Ollama. Run: ollama pull {eff_model}",
                    "models": models,
                }
            res = ollama_chat_json(cfg, 'Reply with JSON only: {"ok": true}', model_override=eff_model, url_override=eff_url)
            if not isinstance(res, dict):
                raise RuntimeError("Unexpected Ollama reply")
        elif p == "gemini":
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=eff_key)
            r = client.models.generate_content(
                model=eff_model,
                contents='Reply with JSON only: {"ok": true}',
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
            )
            parse_ai_json(r.text)
            clear_bad_key_cache("gemini")
            try:
                models = list_provider_models(cfg, p, api_key=eff_key)
            except Exception:
                pass
        else:
            clear_bad_key_cache(p)
            txt = _openai_chat_text(
                p, eff_url, eff_key, eff_model,
                'Reply with JSON only: {"ok": true}',
                temperature=0.0, json_mode=True, timeout=15,
            )
            parse_ai_json(txt)
            try:
                models = list_provider_models(cfg, p, api_key=eff_key, base_url=eff_url)
            except Exception:
                pass
        ms = int(round((time.time() - t0) * 1000))
        return {
            "ok": True,
            "error": "",
            "error_kind": "",
            "latency_ms": ms,
            "models": models,
            "message": f"Connected to {info['label']} ({eff_model}) in {ms} ms.",
        }
    except Exception as e:
        cerr = _classify_ai_error(p, e, model=eff_model, extra_secret=eff_key)
        return {
            "ok": False,
            "error_kind": cerr.kind,
            "error": str(cerr),
            "models": models,
        }


def ollama_chat_json(
    cfg,
    prompt: str,
    model_override: str = "",
    url_override: str = "",
    num_ctx: int = 2048,
    num_predict: int = 256,
) -> dict | list:
    import urllib.error
    import urllib.request
    ensure_ollama(cfg)
    base = (url_override or cfg.ai.local_url).rstrip("/")
    model = model_override or cfg.ai.local_model
    timeout_s = max(30, min(int(cfg.ai.local_timeout), 120))
    for num_gpu in (None, 0):
        opts = {"temperature": 0.4, "num_ctx": num_ctx, "num_predict": num_predict}
        if num_gpu is not None:
            opts["num_gpu"] = num_gpu
        payload = {"model": model, "stream": False, "format": "json", "options": opts,
                   "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(base + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                body = json.loads(r.read().decode("utf-8"))
            txt = body["message"]["content"]
            return json.loads(re.sub(r"^```(?:json)?|```$", "", (txt or "").strip(), flags=re.M).strip())
        except json.JSONDecodeError:
            return parse_ai_json(body["message"]["content"])
        except urllib.error.HTTPError as he:
            if he.code >= 500 and num_gpu is None:
                log("Ollama GPU error (500), retrying local model on CPU...")
                continue
            raise _classify_ai_error("ollama", he, model=model)
        except Exception as e:
            raise _classify_ai_error("ollama", e, model=model)
    raise AIProviderError("other", "Ollama local model failed")


def _normalize_hinglish(cfg, out: dict):
    if cfg.stream.language.lower() == "hinglish" and has_devanagari(out.get("title", "")):
        out["title"] = transliterate_to_hinglish(out["title"])
    return out


def local_analyze(cfg, item, words, dur, options: dict | None = None) -> dict:
    out = ollama_chat_json(cfg, ai_prompt(cfg, item, words, dur, audio=False, options=options))
    out["score"] = max(1, min(10, int(round(float(out.get("score", 5))))))
    return _normalize_hinglish(cfg, out)


def gemini_analyze(cfg, media: Path, item, words, dur, options: dict | None = None) -> dict:
    from google import genai
    from google.genai import types
    api_key = get_api_key("gemini")
    bad_gem = _BAD_KEYS.setdefault("gemini", set())
    if not api_key or api_key in bad_gem:
        raise AIProviderError("invalid_key", "Gemini API key missing or invalid (skipped)")
    wav = media.with_suffix(".wav")
    run([FFMPEG, "-y", "-v", "error", "-i", media, "-vn", "-ac", "1", "-ar", "16000", wav])
    try:
        data = wav.read_bytes()
    finally:
        wav.unlink(missing_ok=True)
    client = genai.Client(api_key=api_key)
    last = None
    for attempt in range(cfg.ai.retries + 1):
        try:
            r = client.models.generate_content(
                model=cfg.ai.model,
                contents=[types.Part.from_bytes(data=data, mime_type="audio/wav"),
                          ai_prompt(cfg, item, words, dur, options=options)],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3))
            return _normalize_hinglish(cfg, parse_ai_json(r.text))
        except Exception as e:
            last = e
            cerr = _classify_ai_error("gemini", e, model=cfg.ai.model, extra_secret=api_key)
            if cerr.kind in ("invalid_key", "unavailable_model"):
                if cerr.kind == "invalid_key":
                    bad_gem.add(api_key)
                raise cerr
            if attempt < cfg.ai.retries:
                wait = 5 * (attempt + 1) ** 2
                log(f"Gemini is busy ({sanitize_error(str(e), (api_key,))[:90]}), trying again in {wait}s")
                time.sleep(wait)
    raise _classify_ai_error("gemini", last or RuntimeError("Gemini failed"), model=cfg.ai.model, extra_secret=api_key)


def openai_compatible_analyze(cfg, provider: str, item, words, dur, options: dict | None = None) -> dict:
    base_url, model = _provider_config(cfg, provider)
    key = get_api_key(provider)
    prompt = ai_prompt(cfg, item, words, dur, audio=False, options=options)
    txt = _openai_chat_text(provider, base_url, key, model, prompt, temperature=0.3, json_mode=True, timeout=45)
    out = parse_ai_json(txt)
    out["score"] = max(1, min(10, int(round(float(out.get("score", 5))))))
    return _normalize_hinglish(cfg, out)


def _normalize_words_for_cfg(cfg, words: list[dict]) -> list[dict]:
    if not words or getattr(getattr(cfg, "stream", None), "language", "").lower() != "hinglish":
        return words
    out = []
    for w in words:
        txt = str(w.get("text") or "").strip()
        if not txt:
            continue
        if has_devanagari(txt):
            txt = transliterate_to_hinglish(txt)
        out.append({**w, "text": txt})
    return out


def analyze_clip_ai(cfg, media: Path, item, words: list[dict], dur: float, options: dict | None = None) -> tuple[dict, str, list[dict]]:
    """Run the configured AI provider with clean error lamps and fallback to Ollama/heuristic."""
    pre_reranked = bool(item.get("ai_reranked") and item.get("title") and item.get("score"))
    norm_words = _normalize_words_for_cfg(cfg, words)

    if not cfg.ai.enabled:
        return heuristic(cfg, item, words=norm_words, options=options), str(item.get("score_source") or "built-in"), norm_words

    provider = (getattr(cfg.ai, "provider", "gemini") or "gemini").strip().lower()
    if provider not in PROVIDER_CATALOG:
        provider = "gemini"

    def _merge_curated(ai_out: dict, src: str) -> tuple[dict, str, list[dict]]:
        cleaned_words = apply_ai_words(cfg, norm_words, ai_out)
        if pre_reranked:
            merged = {
                **ai_out,
                "score": max(1, min(10, int(item["score"]))),
                "title": str(item["title"])[:50],
                "hashtags": item.get("hashtags") or ai_out.get("hashtags") or [],
                "mood": item.get("category") or ai_out.get("mood") or "other",
                "reason": item.get("why") or item.get("reason") or ai_out.get("reason") or "",
            }
            return merged, str(item.get("score_source") or src), cleaned_words
        return ai_out, src, cleaned_words

    if provider != "ollama":
        try:
            if provider == "gemini":
                if not get_api_key("gemini"):
                    lamp("ai", "warn", "no Gemini key configured")
                else:
                    ai = gemini_analyze(cfg, media, item, norm_words, dur, options=options)
                    lamp("ai", "ok", f"{cfg.ai.model}")
                    return _merge_curated(ai, "gemini")
            else:
                if not get_api_key(provider):
                    lamp("ai", "warn", f"no {_provider_display(provider)} key configured")
                else:
                    _, mdl = _provider_config(cfg, provider)
                    ai = openai_compatible_analyze(cfg, provider, item, norm_words, dur, options=options)
                    lamp("ai", "ok", f"{_provider_display(provider)}: {mdl}")
                    return _merge_curated(ai, provider)
        except Exception as e:
            lamp("ai", "bad", str(e)[:60])
            log(f"{_provider_display(provider)} failed, trying fallback: {sanitize_error(str(e))[:160]}")

    if cfg.ai.local_enabled or provider == "ollama":
        try:
            ai = local_analyze(cfg, item, norm_words, dur, options=options)
            label = "local model" if provider != "ollama" else "ollama"
            lamp("ai", "ok" if provider == "ollama" else "warn", f"local model {cfg.ai.local_model}")
            log(f"local model answered ({cfg.ai.local_model})")
            return _merge_curated(ai, label)
        except Exception as e:
            lamp("ai", "bad", "no AI answered")
            log(f"local model failed ({sanitize_error(str(e))[:120]}). Using the built-in score.")

    return heuristic(cfg, item, words=norm_words, options=options), str(item.get("score_source") or "built-in"), norm_words


def ai_text_json(cfg, prompt: str, temperature: float = 0.3) -> tuple[dict, str]:
    """Run a text-only JSON prompt using the active provider, falling back to Ollama if enabled."""
    provider = (getattr(cfg.ai, "provider", "gemini") or "gemini").strip().lower()
    if cfg.ai.enabled and provider == "gemini":
        key = get_api_key("gemini")
        if key and key not in _BAD_KEYS.get("gemini", set()):
            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=key)
                r = client.models.generate_content(
                    model=cfg.ai.model, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=temperature),
                )
                return parse_ai_json(r.text), f"Gemini ({cfg.ai.model})"
            except Exception as e:
                cerr = _classify_ai_error("gemini", e, model=cfg.ai.model, extra_secret=key)
                if cerr.kind == "invalid_key":
                    _BAD_KEYS.setdefault("gemini", set()).add(key)
    elif cfg.ai.enabled and provider in ("omniroute", "groq", "openrouter"):
        key = get_api_key(provider)
        base_url, mdl = _provider_config(cfg, provider)
        if key and key not in _BAD_KEYS.get(provider, set()):
            txt = _openai_chat_text(provider, base_url, key, mdl, prompt, temperature=temperature, json_mode=True, timeout=35)
            return parse_ai_json(txt), f"{_provider_display(provider)} ({mdl})"

    if cfg.ai.enabled and (cfg.ai.local_enabled or provider == "ollama"):
        return ollama_chat_json(cfg, prompt), f"Local ({cfg.ai.local_model})"
    raise AIProviderError("other", "No AI provider configured or available.")


def ai_text_reply(cfg, prompt: str, temperature: float = 0.4) -> tuple[str, str]:
    """Run a free-form text prompt using the active provider, falling back to Ollama."""
    provider = (getattr(cfg.ai, "provider", "gemini") or "gemini").strip().lower()
    if cfg.ai.enabled and provider == "gemini":
        key = get_api_key("gemini")
        if key and key not in _BAD_KEYS.get("gemini", set()):
            try:
                from google import genai
                client = genai.Client(api_key=key)
                r = client.models.generate_content(model=cfg.ai.model, contents=prompt)
                ans = (r.text or "").strip()
                if ans:
                    return ans, f"Gemini ({cfg.ai.model})"
            except Exception as e:
                cerr = _classify_ai_error("gemini", e, model=cfg.ai.model, extra_secret=key)
                if cerr.kind == "invalid_key":
                    _BAD_KEYS.setdefault("gemini", set()).add(key)
    elif cfg.ai.enabled and provider in ("omniroute", "groq", "openrouter"):
        key = get_api_key(provider)
        base_url, mdl = _provider_config(cfg, provider)
        if key and key not in _BAD_KEYS.get(provider, set()):
            txt = _openai_chat_text(provider, base_url, key, mdl, prompt, temperature=temperature, json_mode=False, timeout=35)
            if txt.strip():
                return txt.strip(), f"{_provider_display(provider)} ({mdl})"

    if cfg.ai.enabled and (cfg.ai.local_enabled or provider == "ollama"):
        import urllib.request
        ensure_ollama(cfg)
        payload = {"model": cfg.ai.local_model, "stream": False, "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(
            cfg.ai.local_url.rstrip("/") + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            body = json.loads(r.read().decode("utf-8"))
        ans = ((body.get("message") or {}).get("content") or "").strip()
        if ans:
            return ans, f"Local ({cfg.ai.local_model})"
    raise AIProviderError("other", "No AI provider answered.")


def build_moment_rerank_prompt(cfg, candidates: list[dict], top_n: int = 8, options: dict | None = None) -> str:
    """Embed PART B viral clip editor prompt with formatted candidate moments."""
    opts = options or {}
    game = getattr(getattr(cfg, "stream", None), "game", "Game") or "Game"
    ai_inst = str(opts.get("ai_instructions") or "").strip()

    lines = [
        "You are an expert short-form clip editor for gaming livestreams. Find moments most likely to go viral as YouTube Shorts / Instagram Reels (30-60s), like a human editor — NOT just the loudest moments.",
        "Inputs: candidate moments with timestamps, category, transcript snippet (Hindi/Hinglish/English; [हंसी]=laughter, [चीख]=screaming), loudness peaks, chat spikes, most-replayed heatmap values.",
        "Categories: FUNNY, GETTING CAUGHT, ACCIDENT, FIGHT/ACTION, MISSION FAIL, REACTION.",
        'Score 1-10 by: hook in first 3 seconds; complete story arc (setup -> chaos -> payoff); emotion intensity (laugh/scream markers, panic repeats like "sorry sorry bhai", "भागो भागो"); quotable lines ("maine kiya kya?"); visual payoff on screen; heatmap/chat confirmation (weight heavily).',
        "Penalise: menus, map screens, shopping, empty driving, long explanations, repeated similar moments, content needing heavy censoring.",
        f"Rules: return top {top_n}; max 2 per category; spread across the stream; min 90s apart; clip starts 5-10s before the trigger, ends on payoff, 30-60s total.",
        'Return ONLY a JSON list: [{"start_seconds":5520,"end_seconds":5580,"category":"getting_caught","score":9,"title":"Caught at the Airport With a Gun 😂 GTA 6","hook":"Guard stops him at airport security","why":"Panic apology, gun realisation, quotable line — complete funny story","transcript_snippet":"sorry sorry bhai... maine kiya kya?","needs_censoring":false}]',
        "Title rules: under 50 characters, curiosity + emotion, include game name, 1 emoji max, no undelivered clickbait.",
        "GREAT examples: 1:32:10 getting_caught 9 (airport guard, gun realisation); 1:10:16 mission_fail 8 (clone key); 0:10:07 accident 8 (crash+police); 1:12:20 funny 7 (water fall scream).",
        "BAD examples: loud shouting on map/menu; driving with no event; same joke 3 times (keep best only).",
        f"\nGame name to include in titles: {game}",
    ]
    if ai_inst:
        lines.append(f"Creator preference: {ai_inst}")
    custom_brief = str(opts.get("focus_brief") or "").strip() if opts.get("focus_brief_custom") else ""
    if custom_brief:
        lines.append(f"HARD RULE - the creator ONLY wants these moments: {custom_brief}. Select only candidates that clearly match; "
                     f"if fewer than {top_n} match, return fewer. Ignore the default category list and the 'max 2 per category' rule. Loudness alone is NOT a reason to pick.")
    lines.append("\nCandidates:")
    for i, c in enumerate(candidates[:30], 1):
        t = float(c.get("t") or 0.0)
        win = c.get("win") or (max(0.0, t - 12.0), t + 32.0)
        m, s = divmod(int(t), 60)
        h, m = divmod(m, 60)
        ts = f"{h}:{m:02d}:{s:02d}"
        snip = (c.get("snippet") or c.get("snippet_hinglish") or "").replace("\n", " ")[:220]
        terms = ", ".join(c.get("matched_terms") or []) or "-"
        lines.append(
            f"{i}. [{ts}] ({t:.0f}s, window {win[0]:.0f}-{win[1]:.0f}s) "
            f"cat={c.get('category','panic')} hits=[{terms}] "
            f"loud={c.get('audio_peak',0):.1f} chat={c.get('chat_peak',0):.1f} "
            f"heatmap={c.get('heatmap',0):.2f} :: {snip}"
        )
    return "\n".join(lines)


def _call_ai_text_for_list(cfg, prompt: str, temperature: float = 0.25) -> tuple[str, str]:
    """Send moment-reranking prompt via active provider (Gemini/OpenAI-compat/Ollama)."""
    provider = (getattr(cfg.ai, "provider", "gemini") or "gemini").strip().lower()
    if cfg.ai.enabled and provider == "gemini":
        key = get_api_key("gemini")
        if key and key not in _BAD_KEYS.get("gemini", set()):
            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=key)
                r = client.models.generate_content(
                    model=cfg.ai.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=temperature),
                )
                return r.text or "[]", "gemini"
            except Exception as e:
                cerr = _classify_ai_error("gemini", e, model=cfg.ai.model, extra_secret=key)
                if cerr.kind == "invalid_key":
                    _BAD_KEYS.setdefault("gemini", set()).add(key)
                log(f"Gemini moment re-ranking failed, checking fallback: {sanitize_error(str(e), (key,))[:120]}")
    elif cfg.ai.enabled and provider in ("omniroute", "groq", "openrouter"):
        key = get_api_key(provider)
        base_url, mdl = _provider_config(cfg, provider)
        if key and key not in _BAD_KEYS.get(provider, set()):
            try:
                txt = _openai_chat_text(
                    provider, base_url, key, mdl, prompt,
                    temperature=temperature, json_mode=False, timeout=55,
                )
                return txt, provider
            except Exception as e:
                log(f"{_provider_display(provider)} moment re-ranking failed, checking fallback: {sanitize_error(str(e), (key,))[:120]}")

    if cfg.ai.enabled and (cfg.ai.local_enabled or provider == "ollama"):
        res = ollama_chat_json(cfg, prompt, num_ctx=4096, num_predict=2048)
        return json.dumps(res, ensure_ascii=False), "ollama"
    raise AIProviderError("other", "No AI provider available for moment re-ranking")


def ai_rerank_moments(
    cfg,
    candidates: list[dict],
    dur: float,
    top_n: int = 8,
    options: dict | None = None,
) -> tuple[list[dict], str]:
    """Use configured AI (Gemini/OpenAI-compat/Ollama) with PART B prompt, falling back cleanly."""
    from .moments import (
        calibrate_candidate_scores,
        fallback_title_and_hook,
        normalize_category,
        select_diverse_moments,
    )

    if not candidates:
        return [], "built-in"

    cat_cap = top_n if (options or {}).get("focus_brief_custom") else 2
    game = getattr(getattr(cfg, "stream", None), "game", "GTA 6") or "GTA 6"
    lang = getattr(getattr(cfg, "stream", None), "language", "hinglish") or "hinglish"
    total_dur = max(float(dur or 0.0), max((float(c.get("t") or 0.0) for c in candidates), default=0.0))

    # Build normalized fallback pool first (used directly if AI off/unavailable or to top up partial lists)
    fallback_pool: list[dict] = []
    calibrate_candidate_scores(candidates)
    for c in candidates:
        title, hook, why = fallback_title_and_hook(c, game=game, language=lang)
        fc = {
            **c,
            "title": title,
            "hook": hook,
            "why": why,
            "reason": why,
            "hashtags": [game.replace(" ", ""), normalize_category(c.get("category")).replace("_", ""), "shorts"],
            "score_source": "built-in",
            "ai_reranked": False,
        }
        fallback_pool.append(fc)

    if not getattr(getattr(cfg, "ai", None), "enabled", True):
        picks = select_diverse_moments(fallback_pool, total_dur, top_n=top_n, min_gap=90.0, max_per_category=cat_cap)
        return picks, "built-in"

    ai_picks: list[dict] = []
    src_label = "built-in"
    try:
        prompt = build_moment_rerank_prompt(cfg, candidates[:30], top_n=top_n, options=options)
        raw_txt, src_label = _call_ai_text_for_list(cfg, prompt)
        rows = parse_ai_json_list(raw_txt)
        for row in rows:
            try:
                ss = float(row.get("start_seconds"))
                ee = float(row.get("end_seconds"))
            except (TypeError, ValueError):
                continue
            if total_dur > 0:
                ss = max(0.0, min(total_dur - 15.0, ss))
                ee = max(ss + 25.0, min(total_dur, ee))
            if ee - ss > 65.0:
                ee = ss + 58.0
            center = round((ss + ee) / 2.0, 1)
            cat = normalize_category(row.get("category"))
            title = re.sub(r"\s+", " ", str(row.get("title") or "")).strip()
            if lang.lower() == "hinglish" and has_devanagari(title):
                title = transliterate_to_hinglish(title)
            title = title[:50].strip() or f"Highlight 🔥 {game}"[:50]
            try:
                sc = max(1, min(10, int(round(float(row.get("score", 7))))))
            except (TypeError, ValueError):
                sc = 7
            # Inherit nearest matching candidate metadata (kinds/detail/heatmap) if within 75s
            nearest = min(candidates, key=lambda c: abs(float(c.get("t") or 0.0) - center))
            near_match = nearest if abs(float(nearest.get("t") or 0.0) - center) <= 75.0 else {}
            hook = str(row.get("hook") or "").strip()
            why = str(row.get("why") or hook or "AI editor pick").strip()
            snip = str(row.get("transcript_snippet") or near_match.get("snippet_hinglish") or "").strip()
            ai_picks.append({
                "t": center,
                "win": (round(ss, 2), round(ee, 2)),
                "category": cat,
                "kinds": set(near_match.get("kinds") or {cat}),
                "strength": float(sc),
                "raw_score": float(sc) * 3.0,
                "score": sc,
                "title": title,
                "hook": hook,
                "why": why,
                "reason": why,
                "transcript_snippet": snip,
                "needs_censoring": bool(row.get("needs_censoring", False)),
                "hashtags": [game.replace(" ", ""), cat.replace("_", ""), "shorts"],
                "detail": list(near_match.get("detail") or [why]),
                "heatmap": near_match.get("heatmap", 0.0),
                "score_source": src_label,
                "ai_reranked": True,
            })
    except Exception as e:
        log(f"AI moment re-ranking skipped ({sanitize_error(str(e))[:120]}), using built-in category scorer")

    if not ai_picks:
        picks = select_diverse_moments(fallback_pool, total_dur, top_n=top_n, min_gap=90.0, max_per_category=cat_cap)
        return picks, "built-in"

    # Merge AI picks first + fallback pool remainder, enforcing diversity (min 90s apart, <=2 per category)
    merged_pool = ai_picks + [
        f for f in fallback_pool
        if not any(abs(float(f["t"]) - float(a["t"])) < 75.0 for a in ai_picks)
    ]
    final_picks = select_diverse_moments(merged_pool, total_dur, top_n=top_n, min_gap=90.0, max_per_category=cat_cap)
    return final_picks, src_label


def heuristic(cfg, item, words: list[dict] | None = None, options: dict | None = None) -> dict:
    from .moments import fallback_title_and_hook, normalize_category

    # Preserve pre-computed rich category metadata from VOD scorer when available
    if item.get("title") and item.get("score"):
        return {
            "score": max(1, min(10, int(item["score"]))),
            "title": str(item["title"])[:50],
            "hashtags": item.get("hashtags") or [cfg.stream.game.replace(" ", ""), "shorts", "gaming"],
            "mood": item.get("category") or "other",
            "reason": item.get("why") or item.get("reason") or "Category-scored highlight.",
        }

    kinds = item.get("kinds") or set()
    snippet = " ".join(str(w.get("text") or "") for w in (words or [])[:60]).strip()
    details = "; ".join(str(d) for d in (item.get("detail") or []))
    cand = {
        "category": normalize_category(item.get("category") or ("funny" if "chat" in kinds else "panic" if "shout" in kinds else "funny")),
        "snippet": snippet or details,
        "matched_terms": item.get("matched_terms") or [],
        "laugh_count": item.get("laugh_count", 0),
        "scream_count": item.get("scream_count", 0),
        "repeats": item.get("repeats") or [],
        "heatmap": float(item.get("heatmap") or 0.0),
        "audio_peak": float(item.get("audio_peak") or (item.get("strength") if "shout" in kinds else 0.0) or 0.0),
        "chat_peak": float(item.get("chat_peak") or (item.get("strength") if "chat" in kinds else 0.0) or 0.0),
    }
    strength = float(item.get("strength", 1.0))
    raw_sig = 3.0 + min(3.5, strength * 1.1) + 1.5 * max(0, len(kinds) - 1) + cand["heatmap"] * 4.0
    score = max(1, min(10, int(round(min(9.5, raw_sig)))))
    title, _, why = fallback_title_and_hook(cand, game=cfg.stream.game, language=cfg.stream.language)
    return {
        "score": score,
        "title": title,
        "hashtags": [cfg.stream.game.replace(" ", ""), cand["category"].replace("_", ""), "shorts"],
        "mood": cand["category"],
        "reason": why,
    }


def heuristic_extras(words: list[dict], dur: float, open_on_hook: bool, ai_broll: bool, title: str = "") -> dict:
    """Fallback hook detection & entity B-roll extraction when AI didn't provide them."""
    out: dict = {}
    if open_on_hook and words:
        # Skip leading filler / throat-clearing pause before the first multi-word sentence
        filler = {"um", "uh", "so", "like", "okay", "ok", "well", "yeah", "hmm", "hey", "guys"}
        hook_s = float(words[0]["start"])
        for i, w in enumerate(words[:min(18, len(words))]):
            tok = re.sub(r"[^a-z0-9]", "", str(w.get("text", "")).lower())
            if tok and tok not in filler and float(w["start"]) < dur * 0.45:
                hook_s = float(w["start"])
                break
        if hook_s > 0.6 and dur - hook_s >= 8.0:
            out["hook_start"] = round(max(0.0, hook_s - 0.15), 2)
        out["hook_text"] = title[:42] if title else "Watch this moment"
    if ai_broll and words:
        skip = {"I", "The", "This", "That", "And", "But", "What", "When", "Wait", "Here", "There", "So", "If", "We", "You", "He", "She", "They"}
        picks = []
        last_t = -10.0
        for w in words:
            txt = re.sub(r"[^\w\s-]", "", str(w.get("text") or "")).strip()
            s = float(w.get("start") or 0.0)
            if len(txt) >= 3 and txt[0].isupper() and txt not in skip and s - last_t >= 5.0:
                picks.append({"keyword": txt, "start": round(s, 2), "end": round(min(dur, s + 2.5), 2)})
                last_t = s
                if len(picks) >= 3:
                    break
        out["broll"] = picks
    return out


def review_join_pair(cfg, t1: float, t2: float, text1: str, text2: str) -> dict:
    """Extra AI review verifying whether two separate moments join seamlessly into one better clip."""
    prompt = f"""You are reviewing a proposed joined clip (Join Separate Moments) from a video.
Segment A (at {t1:.0f}s): {text1[:350]}
Segment B (at {t2:.0f}s): {text2[:350]}

Does joining Segment A directly into Segment B play seamlessly and form a better setup+payoff or question+answer clip?
Reply with JSON only: {{"ok": true/false, "title": "short catchy title under 65 chars", "reason": "one short sentence"}}"""

    try:
        res, _ = ai_text_json(cfg, prompt, temperature=0.2)
        return res
    except Exception:
        return {"ok": True, "title": "", "reason": "Joined setup and payoff moments."}


def apply_ai_words(cfg, words: list[dict], ai: dict) -> list[dict]:
    by_i = {}
    for w in ai.get("words", []):
        if isinstance(w, dict) and "i" in w:
            try:
                by_i[int(w["i"])] = w
            except (TypeError, ValueError):
                pass
    hinglish_mode = cfg.stream.language.lower() == "hinglish"
    out = []
    for i, w in enumerate(words):
        a = by_i.get(i)
        if a is None:
            txt = transliterate_to_hinglish(w["text"]) if hinglish_mode else w["text"]
            out.append({**w, "text": txt, "speaker": "me"})
            continue
        sp = a.get("speaker", "me")
        if sp == "game":
            continue
        txt = str(a.get("text") or w["text"]).strip()
        if hinglish_mode and has_devanagari(txt):
            txt = transliterate_to_hinglish(txt)
        if txt:
            out.append({"start": w["start"], "end": w["end"], "text": txt, "speaker": sp})
    return out
