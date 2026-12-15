"""Configuration, environment, and path resolution for Stream Clipper."""
from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace


def _app_base() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "config.toml").exists() or (exe_dir / ".env").exists():
            return exe_dir
        if (exe_dir.parent / "config.toml").exists() or (exe_dir.parent / ".env").exists():
            return exe_dir.parent
        return exe_dir
    return Path(__file__).resolve().parent.parent


BASE = _app_base()
BUNDLE = Path(getattr(sys, "_MEIPASS", BASE))
DATA = BASE / "data"
CLIPS_DIR = DATA / "clips"
BUF_DIR = DATA / "buffer"
VOD_DIR = DATA / "vod"
MODELS_DIR = BASE / "models" if (BASE / "models").exists() else BUNDLE / "models"

DEFAULT_TOML = r'''# ===================== Stream Clipper settings =====================
# Change a value, save the file, restart the clipper.

[stream]
game = "GTA 6"                 # always used in titles, so the AI never guesses the wrong game
language = "hinglish"          # hinglish | hindi | english | any Whisper language code (es, pt, ...)
handle = "@yourhandle"         # printed at the bottom of every clip ("" to hide it)
style_hint = "fast, funny, high-energy gameplay reactions"   # tells the AI what works on your channel

[clip]
pre_seconds = 38               # seconds BEFORE the moment (the build-up)
post_seconds = 14              # seconds AFTER the moment (the reaction)
manual_seconds = 50            # length of a "Clip it now" clip (the last N seconds)
merge_seconds = 40             # two signals closer than this become one clip
buffer_minutes = 6             # how much of the live stream is kept on disk while recording
raw_keep_days = 7              # delete original footage after N days (finished clips are kept)

[triggers]
shout_over_db = 10
sustain_seconds = 2
min_loud_db = -30
talk_floor_db = -45
baseline_seconds = 180
min_baseline_seconds = 30
cooldown_seconds = 40
chat_enabled = true
chat_bucket_seconds = 10
chat_ratio = 2.5
chat_min_messages = 5
chat_warmup_seconds = 300
chat_delay_seconds = 12
hype_min_messages = 4
hype_words = ["clip", "clip it", "lol", "lmao", "omg", "wtf", "bruh", "haha", "😂", "🤣", "💀"]

[focus]
brief = ""                     # what to clip, in your own words. Empty = the built-in story moments
mode = "strict"                # strict = a clip needs a match | boost = matches rank higher but loud spots still clip | off = old loudness-only behaviour
shout_alone = false            # true = loud/chat spikes may still create a clip on their own
min_match_score = 2.5          # how strong a match must be (higher = fewer, surer clips)
live_transcribe = true         # live mode listens to the stream with Whisper (needed to understand what happens)
loud_fallback = false          # true = if speech recognition breaks, clip loud moments instead (off: you never get shout-based clips)
vod_transcribe = true          # past video/file without subtitles: transcribe it with Whisper
vod_transcribe_max_minutes = 240

[layout]
style = "auto"                 # auto | facecam_top | blur | split | crop
game_region = [0.0, 0.0, 1.0, 1.0]
face_region = [0.70, 0.62, 0.30, 0.38]
encoder = "auto"               # auto | gpu | cpu

[captions]
enabled = true
style = "streamer"             # streamer | hormozi | beast | neon | clean
words_per_group = 3
highlight = "FFDD00"
swear_words = ["fuck", "shit", "bitch", "bc", "mc", "madarchod", "behenchod", "bhosdike", "bsdk", "chutiya", "gaand"]

[whisper]
model = "auto"
min_word_prob = 0.30
prompt = "Bhai, yaar, sorry, chalo, arre."

[ai]
enabled = true
provider = "gemini"
model = "gemini-3.5-flash-lite"
retries = 2
min_score = 6
omniroute_url = "http://localhost:20128/v1"
omniroute_model = "auto"
groq_model = "openai/gpt-oss-20b"
openrouter_model = "openrouter/free"
local_enabled = true
local_model = "qwen2.5:3b"
local_url = "http://localhost:11434"
local_timeout = 240

[background]
tray_enabled = false
continue_clipping_jobs = true
continue_render_queue = true
continue_uploads = true

[upload]
privacy = "private"
category_id = "20"
credit_source = true

[review]
port = 8770
open_browser = true

[voice]
voice = "en-IN-PrabhatNeural"
delay_seconds = 0.4
'''


def deep_merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_merge(a[k], v)
        else:
            a[k] = v
    return a


def to_ns(x):
    if isinstance(x, dict):
        return SimpleNamespace(**{k: to_ns(v) for k, v in x.items()})
    return x


def load_env():
    env = BASE / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    try:
        from . import credentials
        credentials._KEYRING_CACHE.clear()
    except Exception:
        pass


_RETIRED_GEMINI_MODELS = {"gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"}


def load_config(path: Path | None = None) -> SimpleNamespace:
    cfg = tomllib.loads(DEFAULT_TOML)
    p = path or (BASE / "config.toml")
    if p.exists():
        deep_merge(cfg, tomllib.loads(p.read_text(encoding="utf-8")))
    else:
        p.write_text(DEFAULT_TOML, encoding="utf-8")
    if cfg.get("ai", {}).get("model") in _RETIRED_GEMINI_MODELS:
        cfg["ai"]["model"] = "gemini-3.5-flash-lite"
    return to_ns(cfg)
