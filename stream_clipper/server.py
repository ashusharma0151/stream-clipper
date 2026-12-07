"""HTTP review page server and REST endpoints."""
from __future__ import annotations

import json
import re
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import studio_api
from .config import BASE, BUNDLE, CLIPS_DIR
from .state import STATE, log, now_rel

MIME = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".json": "application/json", ".srt": "text/plain; charset=utf-8"}
ID_RX = re.compile(r"^[0-9A-Za-z_-]+$")


_STUDIO_POST = {
    "/api/studio/probe": studio_api.probe_source,
    "/api/studio/parse": studio_api.parse_script_request,
    "/api/studio/sample": studio_api.load_sample_script,
    "/api/studio/validate": studio_api.validate_request,
    "/api/studio/auto_adjust": studio_api.auto_adjust_request,
    "/api/studio/ai_shorten": studio_api.ai_shorten_request,
    "/api/studio/render": studio_api.render_studio_request,
}


def clip_summary(m):
    keys = ("id", "title", "hashtags", "mood", "score", "score_source", "reason", "kinds", "status", "duration",
            "layout", "created", "t", "at", "raw_dur", "cut_start", "cut_end", "error", "detail",
            "youtube_url", "uploading", "upload_error", "voice_text", "voice_name", "voice_source", "voice_rev")
    s = {k: m.get(k) for k in keys}
    s["has_raw"] = (CLIPS_DIR / m["id"] / "raw.mp4").exists()
    return s


def make_handler(app):
    cfg = app.cfg

    class H(BaseHTTPRequestHandler):
        server_version = "StreamClipper"

        def log_message(self, *a):
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                rhtml = BASE / "review.html"
                if not rhtml.exists():
                    rhtml = BUNDLE / "review.html"
                body = rhtml.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/state":
                self.send_json(self.state())
            elif path.startswith("/clips/"):
                self.serve_clip_file(path)
            elif path.startswith("/studio/"):
                parts = path.split("/")
                if len(parts) != 4:
                    return self.send_error(404)
                f = studio_api.resolve_studio_file(parts[2], parts[3])
                if not f:
                    return self.send_error(404)
                dl = parse_qs(parsed.query).get("dl") == ["1"]
                self.stream_file(f, download_name=parts[3] if dl else None)
            else:
                self.send_error(404)

        def state(self):
            pts = list(STATE.hype)[-1800:]
            with app.lock:
                waiting = len(app.pending)
            clips = sorted((clip_summary(m) for m in list(app.clips.values())), key=lambda c: -c["created"])
            return {
                "mode": app.mode, "source": STATE.source, "live": not app.vod_mode,
                "uptime": int(now_rel()), "clipnow_seconds": cfg.clip.manual_seconds,
                "lamps": {k: {"s": v[0], "t": v[1]} for k, v in STATE.lamps.items()},
                "log": list(STATE.log)[-8:], "busy": STATE.busy,
                "queue": app.render_q.qsize() + waiting,
                "hype": {"points": [[round(t, 1), round(d, 1), None if b is None else round(b, 1)] for t, d, b in pts],
                         "chat": [[t, n] for t, n in list(STATE.chat_hist)[-120:]],
                         "marks": [[round(t, 1), k] for t, k in list(STATE.marks)[-100:]],
                         "bucket": cfg.triggers.chat_bucket_seconds, "over": cfg.triggers.shout_over_db},
                "min_score": cfg.ai.min_score, "voice_default": cfg.voice.voice,
                "job_running": app.is_job_running(),
                "settings": {"game": cfg.stream.game, "layout": cfg.layout.style, "language": cfg.stream.language, "handle": cfg.stream.handle},
                "clips": clips,
            }

        def serve_clip_file(self, path):
            parts = path.split("/")
            if len(parts) != 4 or not ID_RX.match(parts[2]) or parts[3] not in ("clip.mp4", "thumb.jpg", "raw.mp4"):
                return self.send_error(404)
            f = CLIPS_DIR / parts[2] / parts[3]
            if not f.exists():
                return self.send_error(404)
            self.stream_file(f)

        def stream_file(self, f, download_name: str | None = None):
            size = f.stat().st_size
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                try:
                    start = int(a) if a else max(0, size - int(b))
                    end = int(b) if (a and b) else size - 1
                    end = min(end, size - 1)
                    code = 206
                except ValueError:
                    start, end, code = 0, size - 1, 200
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(code)
            self.send_header("Content-Type", MIME.get(f.suffix.lower(), "application/octet-stream"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                with open(f, "rb") as fh:
                    fh.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            if path == "/api/studio/upload":
                try:
                    data = self.rfile.read(n)
                    fname = unquote(self.headers.get("X-Filename") or "upload.bin")
                    kind = (self.headers.get("X-Kind") or "video").strip().lower()
                    return self.send_json(studio_api.save_uploaded_file(data, fname, kind))
                except (ValueError, KeyError, RuntimeError) as e:
                    return self.send_json({"error": str(e)}, 400)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self.send_json({"error": "bad request"}, 400)
            try:
                if path in _STUDIO_POST:
                    return self.send_json(_STUDIO_POST[path](body))
                if path == "/api/clipnow":
                    app.clip_now()
                    return self.send_json({"ok": True})
                if path == "/api/job/start":
                    app.start_job(
                        str(body.get("source", "")),
                        mode=str(body.get("mode", "vod")),
                        top=int(body.get("top", 8)),
                        game=body.get("game"),
                        layout=body.get("layout"),
                    )
                    return self.send_json({"ok": True})
                if path == "/api/job/stop":
                    app.stop_job()
                    return self.send_json({"ok": True})
                m = re.match(
                    r"^/api/clip/([0-9A-Za-z_-]+)/(status|rerender|delete|upload|draft|voice|voice_upload|voice_clear|hf_preview|hf_render)$",
                    path,
                )
                if not m:
                    return self.send_json({"error": "not found"}, 404)
                cid, action = m.groups()
                meta = app.clips.get(cid)
                if not meta:
                    return self.send_json({"error": "unknown clip"}, 404)
                if action == "status":
                    if body.get("status") not in ("ready", "approved", "rejected"):
                        return self.send_json({"error": "bad status"}, 400)
                    meta["status"] = body["status"]
                    app.save_meta(meta)
                elif action == "rerender":
                    app.rerender(cid, float(body["start"]), float(body["end"]), str(body.get("layout", meta["layout"])))
                elif action == "draft":
                    return self.send_json({"ok": True, "text": app.draft_voice(cid)})
                elif action == "voice":
                    app.apply_ai_voice(cid, str(body.get("text", "")), str(body.get("voice", "")))
                elif action == "voice_upload":
                    app.apply_mic_voice(cid, str(body.get("audio_b64", "")), str(body.get("mime", "")))
                elif action == "voice_clear":
                    app.clear_voice(cid)
                elif action == "hf_preview":
                    return self.send_json({"ok": True, "url": app.hf_preview(cid)})
                elif action == "hf_render":
                    app.hf_render(cid)
                elif action == "upload":
                    if meta["status"] in ("processing", "error"):
                        return self.send_json({"error": "this clip is not ready"}, 400)
                    if meta.get("youtube_url") or meta.get("uploading"):
                        return self.send_json({"error": "already uploaded or uploading"}, 400)
                    app.queue_upload(meta)
                else:
                    shutil.rmtree(CLIPS_DIR / cid, ignore_errors=True)
                    app.clips.pop(cid, None)
                return self.send_json({"ok": True})
            except (ValueError, KeyError, RuntimeError) as e:
                return self.send_json({"error": str(e)}, 400)

    return H


def start_server(app, open_browser: bool | None = None, port: int | None = None):
    custom_port = port is not None
    port = app.cfg.review.port if port is None else port
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    except OSError:
        if custom_port or open_browser is False:
            raise
        log(f"port {port} is busy: close the other clipper window or change [review] port in config.toml")
        raise SystemExit(1)
    app.ensure_worker()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    log(f"review page: {url}")
    should_open = app.cfg.review.open_browser if open_browser is None else open_browser
    if should_open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    return srv
