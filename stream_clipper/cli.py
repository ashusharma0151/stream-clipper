"""CLI commands for Stream Clipper."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from .config import BASE, BUF_DIR, DATA, load_config, load_env
from .hyperframes import find_hyperframes
from .media import FFMPEG, FileSource, LiveSource, Recorder, audio_chunks, db_per_second, download_vod, live_status, pick_encoder, resolve_inputs, run
from .pipeline import App
from .reframe import _YUNET_PATH
from .server import start_server
from .state import STATE, lamp, log, now_rel
from .triggers import ChatTrigger, chat_live_loop, chat_ticker, chat_vod_times
from .youtube import TOKEN_FILE, yt_creds


def is_url(s: str) -> bool:
    return s.lower().startswith(("http://", "https://"))


def start_workers(app: App, extractor: bool = True):
    if extractor:
        threading.Thread(target=app.extractor_loop, daemon=True, name="extractor").start()
    return app.ensure_worker()


def wait_until_quit(app: App):
    log("done. The review page stays open. Press Ctrl+C to quit.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def cmd_live(args, cfg):
    url, sim = args.url, args.simulate
    if not sim:
        status = live_status(url)
        if status == "is_upcoming":
            log("the stream has not started yet, waiting (checking every 30 s)")
            while live_status(url) == "is_upcoming":
                time.sleep(30)
            status = live_status(url)
        if status != "is_live":
            log(f"this link is not live right now ({status}), so I will scan it like a past stream instead")
            args.source, args.chat, args.top = url, None, args.top or 8
            return cmd_vod(args, cfg)
    app = App(cfg, "live")
    STATE.mode, STATE.source = "live", ("practice file " + url) if sim else url
    app.source = LiveSource(cfg)
    app.chat = ChatTrigger(cfg.triggers, lambda k, t, s, d: app.add_moment(k, t, s, d), now_rel())
    shutil.rmtree(BUF_DIR, ignore_errors=True)
    BUF_DIR.mkdir(parents=True, exist_ok=True)
    start_server(app)
    worker = start_workers(app)
    threading.Thread(target=chat_ticker, args=(app,), daemon=True).start()
    if sim:
        lamp("chat", "off", "no chat in practice mode")
    else:
        threading.Thread(target=chat_live_loop, args=(app, url), daemon=True).start()
    rec = Recorder(app, url, sim)
    rt = threading.Thread(target=rec.run, daemon=True)
    rt.start()
    log("watching the stream. Press Ctrl+C to stop.")
    try:
        while rt.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        log("stopping, finishing the clips that are already waiting...")
    STATE.stop.set()
    rt.join(15)
    app.draining = True
    worker.join()
    wait_until_quit(app)


def cmd_vod(args, cfg):
    src = args.source
    path = download_vod(src) if is_url(src) else Path(src)
    if not path.exists():
        raise SystemExit(f"file not found: {path}")
    chat_url = args.chat or (src if is_url(src) else None)
    app = App(cfg, "vod")
    STATE.mode, STATE.source = "vod", src
    app.source = FileSource(path)
    dur = app.source.duration
    start_server(app)
    log(f"scanning {dur / 60:.0f} minutes of video for moments")
    lamp("recorder", "off", "reading a file")
    t = 0.0
    lamp("audio", "warn", "scanning")
    for chunk in audio_chunks(path):
        dbs = db_per_second(chunk)
        app.audio.feed(t, dbs)
        t += len(dbs)
    lamp("audio", "ok", "scanned")
    app.chat = ChatTrigger(cfg.triggers, lambda k, tt, s, d: app.add_moment(k, tt, s, d), 0.0)
    if chat_url and cfg.triggers.chat_enabled:
        try:
            lamp("chat", "warn", "reading the chat replay")
            log("reading the chat replay (this can take a few minutes for long streams)")
            for tt, text in chat_vod_times(chat_url):
                app.chat.msg(tt, text)
            app.chat.close_through(dur)
            lamp("chat", "ok", "chat replay scanned")
        except ImportError:
            lamp("chat", "warn", "chat-downloader not installed")
        except Exception as e:
            lamp("chat", "warn", "no chat replay")
            log(f"no chat replay found: {str(e)[:120]}")
    else:
        lamp("chat", "off", "no chat link given")
    with app.lock:
        app.pending.sort(key=lambda p: -(p["strength"] + len(p["kinds"])))
        top = args.top or 8
        if len(app.pending) > top:
            log(f"{len(app.pending)} moments found, keeping the strongest {top} (use --top to change)")
            app.pending = app.pending[:top]
        if not app.pending:
            log("no moments found. Lower shout_over_db in config.toml and try again.")
    worker = start_workers(app, extractor=False)
    app.extractor_loop(until_idle=True)
    STATE.stop.set()
    worker.join()
    wait_until_quit(app)


def cmd_serve(args, cfg):
    app = App(cfg, "review")
    STATE.mode = "review"
    start_server(app)
    wait_until_quit(app)


def cmd_login(args, cfg):
    yt_creds(interactive=True)
    print("Signed in. The Upload to YouTube button on the review page now works.")


def cmd_snapshot(args, cfg):
    src = args.source
    media = resolve_inputs(src)[0] if is_url(src) else src
    out = DATA / "snapshot.jpg"
    DATA.mkdir(exist_ok=True)
    g, f = cfg.layout.game_region, cfg.layout.face_region

    def box(r, color):
        return f"drawbox=x=iw*{r[0]}:y=ih*{r[1]}:w=iw*{r[2]}:h=ih*{r[3]}:color={color}:t=6"

    vf = f"{box(g, 'blue@0.9')},{box(f, 'red@0.9')}"
    run([FFMPEG, "-y", "-v", "error", "-ss", "3", "-i", media, "-frames:v", "1", "-vf", vf, out])
    print(f"Saved {out}\nblue box = game_region, red box = face_region (edit them in config.toml)")


def cmd_doctor(args, cfg):
    ok = True

    def line(good, name, text):
        nonlocal ok
        mark = "OK  " if good else "FIX "
        ok = ok and good
        print(f"[{mark}] {name}: {text}")

    line(sys.version_info >= (3, 11), "Python", sys.version.split()[0] + ("" if sys.version_info >= (3, 11) else " (need 3.11 or newer)"))
    ff = shutil.which("ffmpeg")
    line(bool(ff), "ffmpeg", ff or "not found. Windows: winget install Gyan.FFmpeg   Mac: brew install ffmpeg")
    if ff:
        filt = run([FFMPEG, "-hide_banner", "-filters"], check=False).stdout
        line(" subtitles " in filt, "ffmpeg captions", "libass present" if " subtitles " in filt else "this ffmpeg build has no 'subtitles' filter, install the full build")
        print(f"       video encoder: {'NVIDIA GPU (nvenc)' if pick_encoder(cfg)[1] == 'h264_nvenc' else 'CPU (libx264)'}")
    for mod, pipname, why in (("yt_dlp", "yt-dlp", "opens stream links"), ("chat_downloader", "chat-downloader", "reads live chat"),
                              ("faster_whisper", "faster-whisper", "speech to text for captions"),
                              ("google.genai", "google-genai", "Gemini title, captions and score"),
                              ("edge_tts", "edge-tts", "AI commentary voiceover"),
                              ("cv2", "opencv-python", "auto face-tracking crop")):
        try:
            __import__(mod)
            line(True, pipname, "installed")
        except Exception:
            line(False, pipname, f"missing ({why}): pip install {pipname}")
    line(True, "YuNet face model", "ready" if _YUNET_PATH.exists() else "missing (falling back to Haar cascade)")
    try:
        hf = find_hyperframes()
        line(True, "HyperFrames", hf[0])
    except Exception as e:
        line(True, "HyperFrames", f"optional ({e})")
    try:
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
        print(f"       Whisper will run on: {'NVIDIA GPU' if n else 'CPU (slower, still works)'}")
    except Exception:
        pass
    try:
        import googleapiclient, google_auth_oauthlib  # noqa: F401
        line(True, "YouTube libraries", "installed")
    except Exception:
        line(True, "YouTube libraries", "not installed (only needed for the optional Upload button): pip install google-api-python-client google-auth-oauthlib")
    line(True, "YouTube sign-in", "signed in" if TOKEN_FILE.exists() else "not signed in (optional, only for the Upload button)")
    key = os.environ.get("GEMINI_API_KEY")
    line(bool(key) or not cfg.ai.enabled, "Gemini key", "found in .env" if key else "missing: add GEMINI_API_KEY=... to .env (https://aistudio.google.com/apikey). Without it a built-in score is used")
    if cfg.ai.local_enabled:
        try:
            import urllib.request
            with urllib.request.urlopen(cfg.ai.local_url.rstrip("/") + "/api/tags", timeout=3) as r:
                names = [m.get("name", "") for m in json.loads(r.read().decode()).get("models", [])]
            have = any(n == cfg.ai.local_model or n.split(":")[0] == cfg.ai.local_model.split(":")[0] and ":" not in cfg.ai.local_model for n in names)
            line(have, "local model", f"{cfg.ai.local_model} ready" if have else f"Ollama is running but the model is missing: ollama pull {cfg.ai.local_model}")
        except Exception:
            line(not key, "local model", "Ollama not running (backup brain off). Install from https://ollama.com, then: ollama pull " + cfg.ai.local_model)
    free = shutil.disk_usage(BASE).free / 1e9
    line(free > 10, "disk space", f"{free:.0f} GB free")
    print("\nAll good." if ok else "\nFix the lines marked FIX, then run doctor again.")


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Stream Clipper")
    ap.add_argument("--config", type=Path, default=None, help="use another settings file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("live", help="clip a live stream link")
    p.add_argument("url")
    p.add_argument("--simulate", action="store_true", help="treat the argument as a local video file and play it in real time (practice run)")
    p.add_argument("--top", type=int, default=None, help="(only if the link is not live) how many clips to make")
    p = sub.add_parser("vod", help="find the best moments of a past stream or a video file")
    p.add_argument("source")
    p.add_argument("--chat", default=None, help="stream link to read the chat replay from (when source is a file)")
    p.add_argument("--top", type=int, default=8, help="how many clips to make (default 8)")
    sub.add_parser("serve", help="only open the review page")
    sub.add_parser("doctor", help="check the installation")
    sub.add_parser("login", help="sign in to YouTube once (only for the manual Upload button)")
    p = sub.add_parser("snapshot", help="save one frame with the layout boxes drawn on it")
    p.add_argument("source")
    args = ap.parse_args()
    load_env()
    cfg = load_config(args.config)
    DATA.mkdir(exist_ok=True)
    {"live": cmd_live, "vod": cmd_vod, "serve": cmd_serve, "doctor": cmd_doctor, "snapshot": cmd_snapshot, "login": cmd_login}[args.cmd](args, cfg)
