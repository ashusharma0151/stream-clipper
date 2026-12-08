"""Dashboard features: system telemetry, creators, watched channels, B-roll, settings, and AI assistant."""
from __future__ import annotations

import ctypes
import io
import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .config import BASE, CLIPS_DIR, DATA, DEFAULT_TOML, deep_merge, load_config, to_ns
from .media import _ytdlp_cmd
from .state import log

CREATORS_FILE = DATA / "creators.json"
WATCHED_FILE = DATA / "watched_channels.json"
PROCESSED_FILE = DATA / "processed_videos.json"

_CPU_PREV: tuple[int, int, int] | None = None
_GPU_CACHE: tuple[float, dict] = (0.0, {"pct": None, "used_gb": None, "total_gb": None})
_DISK_CACHE: tuple[float, dict] = (0.0, {"used_gb": 0.0, "free_gb": 0.0})
_MODELS_PROBE_CACHE: tuple[float, dict] = (0.0, {})


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def pick_local_video_dialog() -> str:
    """Open a native Windows file dialog to pick a downloaded video without copying it."""
    if os.name != "nt":
        return ""
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$f = New-Object System.Windows.Forms.OpenFileDialog; "
        "$f.Filter = 'Video files (*.mp4;*.mkv;*.mov;*.webm;*.ts;*.flv;*.avi;*.m4v)|*.mp4;*.mkv;*.mov;*.webm;*.ts;*.flv;*.avi;*.m4v|All files (*.*)|*.*'; "
        "$f.Title = 'Select downloaded video'; "
        "if ($f.ShowDialog() -eq 'OK') { Write-Output $f.FileName }"
    )
    try:
        p = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
        return (p.stdout or "").strip()
    except Exception:
        return ""


def _write_json(path: Path, data):
    DATA.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------- System Telemetry ----------------

def _cpu_percent() -> float:
    global _CPU_PREV
    if os.name != "nt":
        try:
            load1, _, _ = os.getloadavg()
            return min(100.0, round(load1 / max(1, os.cpu_count() or 1) * 100.0, 1))
        except Exception:
            return 0.0

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    def _to_int(ft: FILETIME) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return 0.0
    cur = (_to_int(idle), _to_int(kernel), _to_int(user))
    prev = _CPU_PREV
    _CPU_PREV = cur
    if prev is None:
        return 0.0
    di = cur[0] - prev[0]
    dt = (cur[1] - prev[1]) + (cur[2] - prev[2])
    if dt <= 0:
        return 0.0
    return round(max(0.0, min(100.0, (1.0 - di / dt) * 100.0)), 1)


def _ram_percent() -> float:
    if os.name != "nt":
        return 0.0

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return float(ms.dwMemoryLoad)
    return 0.0


def _gpu_stats() -> dict:
    global _GPU_CACHE
    now = time.time()
    if now - _GPU_CACHE[0] < 4.0:
        return _GPU_CACHE[1]
    out = {"pct": None, "used_gb": None, "total_gb": None}
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            r = subprocess.run(
                [nvsmi, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2, **kw,
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 3:
                    out = {
                        "pct": int(round(float(parts[0]))),
                        "used_gb": round(float(parts[1]) / 1024.0, 1),
                        "total_gb": round(float(parts[2]) / 1024.0, 1),
                    }
        except Exception:
            pass
    _GPU_CACHE = (now, out)
    return out


def _storage_stats() -> dict:
    global _DISK_CACHE
    now = time.time()
    if now - _DISK_CACHE[0] < 10.0:
        return _DISK_CACHE[1]
    DATA.mkdir(parents=True, exist_ok=True)
    used_bytes = 0
    try:
        for root, _, files in os.walk(DATA):
            for fn in files:
                try:
                    used_bytes += (Path(root) / fn).stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    free_gb = round(shutil.disk_usage(DATA).free / 1e9, 1)
    out = {"used_gb": round(used_bytes / 1e9, 1), "free_gb": free_gb}
    _DISK_CACHE = (now, out)
    return out


def get_system_stats() -> dict:
    return {
        "cpu": _cpu_percent(),
        "ram": _ram_percent(),
        "gpu": _gpu_stats(),
        "storage": _storage_stats(),
    }


# ---------------- Creator Profiles ----------------

def load_creators() -> list[dict]:
    items = _read_json(CREATORS_FILE, [])
    return items if isinstance(items, list) else []


def save_creator(body: dict) -> list[dict]:
    name = str(body.get("name") or "").strip()
    if not name:
        raise ValueError("creator name is required")
    items = load_creators()
    cid = str(body.get("id") or "").strip()
    if not cid:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "creator"
        cid = f"{slug}-{int(time.time()) % 10000}"
    profile = {
        "id": cid,
        "name": name,
        "handle": str(body.get("handle") or "").strip(),
        "game": str(body.get("game") or "").strip(),
        "language": str(body.get("language") or "hinglish").strip(),
        "style_hint": str(body.get("style_hint") or "").strip(),
        "video_type": str(body.get("video_type") or "auto").strip(),
        "layout": str(body.get("layout") or "auto").strip(),
        "caption_style": str(body.get("caption_style") or "streamer").strip(),
        "voice": str(body.get("voice") or "en-IN-PrabhatNeural").strip(),
        "watermark": bool(body.get("watermark", True)),
        "updated": time.time(),
    }
    idx = next((i for i, x in enumerate(items) if x.get("id") == cid), None)
    if idx is None:
        items.append(profile)
    else:
        items[idx] = profile
    _write_json(CREATORS_FILE, items)
    return items


def delete_creator(cid: str) -> list[dict]:
    items = [x for x in load_creators() if x.get("id") != cid]
    _write_json(CREATORS_FILE, items)
    return items


# ---------------- Watched Channels ----------------

def load_watched() -> list[dict]:
    items = _read_json(WATCHED_FILE, [])
    return items if isinstance(items, list) else []


def add_watched(body: dict) -> list[dict]:
    url = str(body.get("url") or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("enter a valid YouTube, Twitch, or Kick channel URL")
    items = load_watched()
    cid = f"ch-{int(time.time() * 1000)}"
    name = str(body.get("name") or "").strip() or url.rstrip("/").split("/")[-1]
    items.append({
        "id": cid,
        "name": name,
        "url": url,
        "auto_clip": bool(body.get("auto_clip", False)),
        "last_checked": None,
        "latest": [],
        "error": "",
    })
    _write_json(WATCHED_FILE, items)
    return items


def delete_watched(cid: str) -> list[dict]:
    items = [x for x in load_watched() if x.get("id") != cid]
    _write_json(WATCHED_FILE, items)
    return items


def check_watched(cid: str) -> dict:
    items = load_watched()
    ch = next((x for x in items if x.get("id") == cid), None)
    if not ch:
        raise ValueError("watched channel not found")
    target = ch["url"]
    if "youtube.com/@" in target and not target.rstrip("/").endswith(("/videos", "/streams", "/shorts")):
        target = target.rstrip("/") + "/videos"
    cmd = [*_ytdlp_cmd(), "--no-warnings", "--flat-playlist", "--dump-single-json", "--playlist-end", "6", target]
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45, **kw)
    if p.returncode != 0:
        ch["error"] = (p.stderr or "could not fetch channel").strip()[:220]
        ch["last_checked"] = time.time()
        _write_json(WATCHED_FILE, items)
        raise RuntimeError(ch["error"])
    data = json.loads(p.stdout or "{}")
    if data.get("title"):
        ch["name"] = data["title"]
    entries = []
    for e in (data.get("entries") or [])[:6]:
        if not e:
            continue
        vid_url = e.get("url") or e.get("webpage_url") or ""
        if vid_url and not vid_url.startswith("http") and e.get("id"):
            vid_url = f"https://www.youtube.com/watch?v={e['id']}"
        entries.append({
            "id": e.get("id") or "",
            "title": e.get("title") or "Untitled",
            "url": vid_url,
            "duration": e.get("duration"),
            "live_status": e.get("live_status") or "",
        })
    ch["latest"] = entries
    ch["last_checked"] = time.time()
    ch["error"] = ""
    _write_json(WATCHED_FILE, items)
    return {"channel": ch, "channels": items}


# ---------------- Processed Videos History ----------------

def load_processed() -> list[dict]:
    items = _read_json(PROCESSED_FILE, [])
    return items if isinstance(items, list) else []


def record_processed(entry: dict) -> list[dict]:
    items = load_processed()
    pid = str(entry.get("id") or f"vid-{int(time.time() * 1000)}")
    entry = {**entry, "id": pid, "created": entry.get("created") or time.time()}
    items = [x for x in items if x.get("id") != pid]
    items.insert(0, entry)
    items = items[:100]
    _write_json(PROCESSED_FILE, items)
    return items


def delete_processed(pid: str) -> list[dict]:
    items = [x for x in load_processed() if x.get("id") != pid]
    _write_json(PROCESSED_FILE, items)
    return items


# ---------------- Models & Settings ----------------

def get_models_status(cfg) -> dict:
    global _MODELS_PROBE_CACHE
    from .ai import _cuda_usable, PROVIDER_CATALOG
    from .credentials import all_key_statuses, get_api_key, storage_status

    gemini_key = bool(get_api_key("gemini"))
    now = time.time()
    cached_t, cached = _MODELS_PROBE_CACHE
    if now - cached_t >= 20.0 or cached.get("local_url") != cfg.ai.local_url:
        ollama_models: list[str] = []
        ollama_ok = False
        try:
            with urllib.request.urlopen(cfg.ai.local_url.rstrip("/") + "/api/tags", timeout=0.5) as r:
                body = json.loads(r.read().decode("utf-8"))
                ollama_models = [m.get("name", "") for m in body.get("models", []) if m.get("name")]
                ollama_ok = True
        except Exception:
            pass

        cuda_ok = cached.get("cuda_ok") if "cuda_ok" in cached else _cuda_usable()
        if "hf_ok" in cached:
            hf_ok = cached["hf_ok"]
        else:
            hf_ok = False
            try:
                from .hyperframes import find_hyperframes
                find_hyperframes()
                hf_ok = True
            except Exception:
                pass
        cached = {
            "local_url": cfg.ai.local_url,
            "ollama_models": ollama_models,
            "ollama_ok": ollama_ok,
            "cuda_ok": cuda_ok,
            "hf_ok": hf_ok,
        }
        _MODELS_PROBE_CACHE = (now, cached)

    from .reframe import _YUNET_PATH
    return {
        "active_provider": getattr(cfg.ai, "provider", "gemini"),
        "providers": PROVIDER_CATALOG,
        "keys": all_key_statuses(),
        "credential_store": storage_status(),
        "gemini": {"configured": gemini_key, "enabled": bool(cfg.ai.enabled), "model": cfg.ai.model},
        "ollama": {
            "running": cached["ollama_ok"],
            "enabled": bool(cfg.ai.local_enabled),
            "model": cfg.ai.local_model,
            "installed": cached["ollama_models"],
        },
        "whisper": {
            "model": cfg.whisper.model,
            "device": "CUDA GPU" if cached["cuda_ok"] else "CPU",
            "prompt": cfg.whisper.prompt,
        },
        "yunet": {"ready": _YUNET_PATH.exists()},
        "hyperframes": {"ready": cached["hf_ok"]},
    }


def get_editable_settings(cfg) -> dict:
    from .ai import PROVIDER_CATALOG
    from .credentials import all_key_statuses, storage_status

    bg = getattr(cfg, "background", None)
    return {
        "stream": {
            "game": cfg.stream.game,
            "language": cfg.stream.language,
            "handle": cfg.stream.handle,
            "style_hint": cfg.stream.style_hint,
        },
        "clip": {
            "pre_seconds": cfg.clip.pre_seconds,
            "post_seconds": cfg.clip.post_seconds,
            "manual_seconds": cfg.clip.manual_seconds,
            "merge_seconds": cfg.clip.merge_seconds,
            "raw_keep_days": cfg.clip.raw_keep_days,
        },
        "triggers": {
            "shout_over_db": cfg.triggers.shout_over_db,
            "sustain_seconds": cfg.triggers.sustain_seconds,
            "chat_enabled": bool(cfg.triggers.chat_enabled),
            "chat_ratio": cfg.triggers.chat_ratio,
            "chat_min_messages": cfg.triggers.chat_min_messages,
        },
        "layout": {
            "style": cfg.layout.style,
            "encoder": cfg.layout.encoder,
        },
        "captions": {
            "enabled": bool(cfg.captions.enabled),
            "style": cfg.captions.style,
            "words_per_group": cfg.captions.words_per_group,
            "highlight": cfg.captions.highlight,
        },
        "ai": {
            "enabled": bool(cfg.ai.enabled),
            "provider": getattr(cfg.ai, "provider", "gemini"),
            "model": cfg.ai.model,
            "min_score": cfg.ai.min_score,
            "omniroute_url": getattr(cfg.ai, "omniroute_url", "http://localhost:20128/v1"),
            "omniroute_model": getattr(cfg.ai, "omniroute_model", "auto"),
            "groq_model": getattr(cfg.ai, "groq_model", "openai/gpt-oss-20b"),
            "openrouter_model": getattr(cfg.ai, "openrouter_model", "openrouter/free"),
            "local_enabled": bool(cfg.ai.local_enabled),
            "local_model": cfg.ai.local_model,
            "local_url": getattr(cfg.ai, "local_url", "http://localhost:11434"),
            "keys": all_key_statuses(),
            "credential_store": storage_status(),
            "providers": PROVIDER_CATALOG,
        },
        "background": {
            "tray_enabled": bool(getattr(bg, "tray_enabled", False)),
            "continue_clipping_jobs": bool(getattr(bg, "continue_clipping_jobs", True)),
            "continue_render_queue": bool(getattr(bg, "continue_render_queue", True)),
            "continue_uploads": bool(getattr(bg, "continue_uploads", True)),
        },
        "upload": {
            "privacy": cfg.upload.privacy,
            "credit_source": bool(cfg.upload.credit_source),
        },
        "voice": {
            "voice": cfg.voice.voice,
            "delay_seconds": cfg.voice.delay_seconds,
        },
    }


def _toml_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def save_settings(app, updates: dict) -> dict:
    import tomllib

    cfg_path = BASE / "config.toml"
    base_dict = tomllib.loads(DEFAULT_TOML)
    if cfg_path.exists():
        deep_merge(base_dict, tomllib.loads(cfg_path.read_text(encoding="utf-8")))

    allowed_sections = ("stream", "clip", "triggers", "layout", "captions", "whisper", "ai", "upload", "voice", "background")
    for sec in allowed_sections:
        if isinstance(updates.get(sec), dict):
            for k, v in updates[sec].items():
                if k in base_dict.get(sec, {}):
                    cur = base_dict[sec][k]
                    if isinstance(cur, bool):
                        base_dict[sec][k] = bool(v)
                    elif isinstance(cur, int):
                        base_dict[sec][k] = int(v)
                    elif isinstance(cur, float):
                        base_dict[sec][k] = float(v)
                    elif isinstance(cur, list):
                        if isinstance(v, list):
                            base_dict[sec][k] = v
                    else:
                        base_dict[sec][k] = str(v)

    lines = ["# ===================== Stream Clipper settings =====================\n"]
    for sec, tbl in base_dict.items():
        lines.append(f"[{sec}]\n")
        for k, v in tbl.items():
            lines.append(f"{k} = {_toml_val(v)}\n")
        lines.append("\n")
    cfg_path.write_text("".join(lines), encoding="utf-8")

    # Never store API keys in plain-text config.toml or .env; store only via OS credential store if provided here.
    ai_updates = updates.get("ai") or {}
    if isinstance(ai_updates, dict) and ai_updates.get("api_key"):
        from .ai import clear_bad_key_cache
        from .credentials import set_api_key
        prov = str(ai_updates.get("provider") or base_dict.get("ai", {}).get("provider") or "gemini")
        set_api_key(prov, str(ai_updates["api_key"]))
        clear_bad_key_cache(prov)

    fresh = load_config(cfg_path)
    app.cfg.__dict__.update(to_ns(base_dict).__dict__)
    app.cfg = fresh
    log("settings saved to config.toml")
    return get_editable_settings(app.cfg)


# ---------------- AI B-Roll Image Fetcher / Card Generator ----------------

def resolve_broll_image(keyword: str, out_png: Path) -> Path:
    """Fetch a matching image from Wikipedia REST API or render a crisp local visual card PNG."""
    from PIL import Image, ImageDraw, ImageFont

    kw_clean = re.sub(r"\s+", " ", str(keyword or "").strip())[:60] or "Highlight"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try Wikipedia REST summary thumbnail for real characters/people/places/games
    slug = urllib.parse.quote(kw_clean.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "StreamClipper/1.0 (local-desktop)"})
        with urllib.request.urlopen(req, timeout=4) as r:
            data = json.loads(r.read().decode("utf-8"))
        thumb = (data.get("thumbnail") or {}).get("source") or (data.get("originalimage") or {}).get("source")
        if thumb:
            req2 = urllib.request.Request(thumb, headers={"User-Agent": "StreamClipper/1.0"})
            with urllib.request.urlopen(req2, timeout=5) as r2:
                img_bytes = r2.read()
            im = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
            im.thumbnail((460, 460))
            # Add rounded border frame
            pad = 14
            canvas = Image.new("RGBA", (im.width + pad * 2, im.height + pad * 2 + 44), (12, 18, 30, 230))
            canvas.paste(im, (pad, pad), im)
            draw = ImageDraw.Draw(canvas)
            draw.rounded_rectangle([2, 2, canvas.width - 3, canvas.height - 3], radius=16, outline=(90, 145, 255, 230), width=4)
            font = ImageFont.load_default()
            draw.text((pad, im.height + pad + 12), kw_clean[:28], fill=(240, 245, 255, 255), font=font)
            canvas.save(out_png, "PNG")
            return out_png
    except Exception:
        pass

    # 2. Fallback: crisp stylized callout card PNG
    w, h = 440, 220
    canvas = Image.new("RGBA", (w, h), (15, 23, 38, 232))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([3, 3, w - 4, h - 4], radius=22, fill=(17, 27, 46, 235), outline=(72, 138, 255, 240), width=4)
    draw.rounded_rectangle([20, 20, 128, 52], radius=12, fill=(45, 91, 255, 240))
    try:
        font_sm = ImageFont.truetype("arial.ttf", 18)
        font_lg = ImageFont.truetype("arialbd.ttf", 34)
    except Exception:
        font_sm = ImageFont.load_default()
        font_lg = ImageFont.load_default()
    draw.text((34, 26), "B-ROLL", fill=(255, 255, 255, 255), font=font_sm)
    # Wrap keyword cleanly
    words = kw_clean.split()
    lines, cur = [], ""
    for wd in words:
        cand = f"{cur} {wd}".strip()
        if len(cand) <= 18:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    y = 78
    for ln in lines[:3]:
        draw.text((26, y), ln, fill=(244, 248, 255, 255), font=font_lg)
        y += 42
    canvas.save(out_png, "PNG")
    return out_png


# ---------------- Ask Stream Clipper Assistant ----------------

def ask_assistant(cfg, question: str, clips: list[dict], processed: list[dict]) -> dict:
    q = (question or "").strip()
    if not q:
        raise ValueError("ask a question first")

    clip_ctx = []
    for c in clips[:25]:
        d = CLIPS_DIR / c["id"]
        words_txt = ""
        wf = d / "words.json"
        if wf.exists():
            try:
                ws = json.loads(wf.read_text(encoding="utf-8"))
                words_txt = " ".join(w.get("text", "") for w in ws[:45])
            except Exception:
                pass
        clip_ctx.append({
            "id": c["id"],
            "title": c.get("title"),
            "score": c.get("score"),
            "mood": c.get("mood"),
            "status": c.get("status"),
            "duration": c.get("duration"),
            "joined": bool(c.get("joined")),
            "reason": c.get("reason"),
            "transcript": words_txt[:240],
        })

    prompt = (
        f"You are Stream Clipper's built-in assistant.\n"
        f"Current settings: game={cfg.stream.game}, language={cfg.stream.language}, layout={cfg.layout.style}.\n"
        f"Processed videos ({len(processed)}): {json.dumps(processed[:10], ensure_ascii=False)}\n"
        f"Clips ({len(clips)} total, showing up to 25): {json.dumps(clip_ctx, ensure_ascii=False)}\n\n"
        f"User question: {q}\n"
        f"Answer concisely and practically based on the user's actual clips and settings above."
    )

    from .ai import ai_text_reply
    from .credentials import sanitize_error

    try:
        ans, src = ai_text_reply(cfg, prompt, temperature=0.4)
        return {"ok": True, "answer": ans, "source": src}
    except Exception as e:
        log(f"Ask assistant error: {sanitize_error(str(e))[:120]}")

    # Built-in smart search fallback
    tokens = [t for t in re.findall(r"[a-z0-9]+", q.lower()) if len(t) > 2]
    scored = []
    for c in clip_ctx:
        hay = f"{c.get('title','')} {c.get('mood','')} {c.get('reason','')} {c.get('transcript','')}".lower()
        hits = sum(1 for t in tokens if t in hay)
        if hits or not tokens:
            scored.append((hits, c.get("score") or 0, c))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    if not clip_ctx:
        ans = "You don't have any clips yet. Paste a YouTube/Twitch/Kick link or choose a video file on the Dashboard and click Generate clips."
    elif scored:
        top = [f"- **{x[2]['title']}** (score {x[2]['score']}/10, {x[2]['duration']}s)" for x in scored[:4]]
        ans = f"Found {len(clips)} clip(s) in your library. Best matches:\n" + "\n".join(top)
    else:
        ans = f"You have {len(clips)} clip(s), and none directly matched '{q}'. Add a Gemini API key or start Ollama for full AI Q&A."
    return {"ok": True, "answer": ans, "source": "built-in"}
