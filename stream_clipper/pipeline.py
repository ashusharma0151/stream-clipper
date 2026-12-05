"""Clip rendering pipeline and App job coordinator."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path

from .ai import apply_ai_words, gemini_analyze, heuristic, local_analyze, transcribe
from .captions import build_ass, snap_point
from .config import BUF_DIR, CLIPS_DIR
from .hyperframes import preview_hyperframes, render_hyperframes
from .media import FFMPEG, FileSource, LiveSource, Recorder, audio_chunks, db_per_second, download_vod, has_audio, live_status, pick_encoder, run
from .reframe import layout_filter, resolve_layout
from .state import STATE, lamp, log, now_rel
from .triggers import AudioTrigger, ChatTrigger, chat_live_loop, chat_ticker, chat_vod_times
from .voice import build_voice_audio_filter, draft_commentary, save_mic_voiceover, synth_voiceover
from .youtube import youtube_upload


def render_clip(cfg, d: Path, words: list[dict], cs: float, ce: float, layout: str) -> str:
    eff_layout, layout_info = resolve_layout(cfg, layout, d / "raw.mp4", cs, ce)
    (d / "subs.ass").write_text(build_ass(cfg, words, cs, ce, eff_layout), encoding="utf-8")
    voice_wav = d / "voice_track.wav"
    fc = layout_filter(cfg, eff_layout, layout_info)
    dur_s = max(0.5, ce - cs)
    if voice_wav.exists():
        fc += build_voice_audio_filter(cfg, has_audio(d / "raw.mp4"), dur_s)
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{cs:.3f}", "-t", f"{ce - cs:.3f}",
               "-i", "raw.mp4", "-i", voice_wav.name, "-filter_complex", fc, "-map", "[v]", "-map", "[aout]",
               "-t", f"{ce - cs:.3f}", *pick_encoder(cfg), "-c:a", "aac", "-b:a", "160k",
               "-ar", "44100", "-r", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "clip.tmp.mp4"]
    else:
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{cs:.3f}", "-t", f"{ce - cs:.3f}",
               "-i", "raw.mp4", "-filter_complex", fc, "-map", "[v]", "-map", "0:a:0?",
               "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", *pick_encoder(cfg), "-c:a", "aac", "-b:a", "160k",
               "-ar", "44100", "-r", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "clip.tmp.mp4"]
    run(cmd, cwd=d)
    os.replace(d / "clip.tmp.mp4", d / "clip.mp4")
    run([FFMPEG, "-y", "-v", "error", "-ss", f"{dur_s * 0.4:.2f}", "-i", d / "clip.mp4", "-frames:v", "1",
         "-vf", "scale=360:-2", d / "thumb.jpg"], check=False)
    return eff_layout


class App:
    def __init__(self, cfg, mode: str):
        self.cfg, self.mode = cfg, mode
        self.source = None
        self.pending: list[dict] = []
        self.accepted: list[float] = []
        self.lock = threading.RLock()
        self.render_q: queue.Queue = queue.Queue()
        self.clips: dict[str, dict] = {}
        self.n = 0
        self.audio = AudioTrigger(cfg.triggers, self.emit_moment_audio)
        self.chat: ChatTrigger | None = None
        self.draining = False
        self.extracting = 0
        self.vod_mode = mode == "vod"
        self._worker: threading.Thread | None = None
        self._job_thread: threading.Thread | None = None
        self._job_lock = threading.Lock()
        CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        self.load_clips()
        self.cleanup_raw()

    def is_job_running(self) -> bool:
        return self._job_thread is not None and self._job_thread.is_alive()

    def stop_job(self):
        STATE.stop.set()

    def _reset_for_run(self, mode: str, source: str, vod_mode: bool):
        STATE.reset_run(mode, source)
        self.mode = mode
        self.vod_mode = vod_mode
        self.draining = False
        with self.lock:
            self.pending.clear()
            self.accepted.clear()
        self.audio = AudioTrigger(self.cfg.triggers, self.emit_moment_audio)
        self.chat = None
        self.ensure_worker()

    def run_vod(self, src: str, top: int = 8, chat_url: str | None = None):
        is_url = src.lower().startswith(("http://", "https://"))
        self._reset_for_run("vod", src, vod_mode=True)
        try:
            STATE.busy = "Downloading video..." if is_url else "Opening video file..."
            path = download_vod(src) if is_url else Path(src)
            if not path.exists():
                raise RuntimeError(f"file not found: {path}")
            chat_src = chat_url or (src if is_url else None)
            self.source = FileSource(path)
            dur = self.source.duration
            log(f"scanning {dur / 60:.0f} minutes of video for moments")
            lamp("recorder", "off", "reading a file")
            t = 0.0
            lamp("audio", "warn", "scanning")
            STATE.busy = "Scanning audio for loud moments..."
            for chunk in audio_chunks(path):
                if STATE.stop.is_set():
                    break
                dbs = db_per_second(chunk)
                self.audio.feed(t, dbs)
                t += len(dbs)
            lamp("audio", "ok", "scanned")
            self.chat = ChatTrigger(self.cfg.triggers, lambda k, tt, s, d: self.add_moment(k, tt, s, d), 0.0)
            if chat_src and self.cfg.triggers.chat_enabled and not STATE.stop.is_set():
                try:
                    lamp("chat", "warn", "reading the chat replay")
                    STATE.busy = "Reading chat replay..."
                    log("reading the chat replay (this can take a few minutes for long streams)")
                    for tt, text in chat_vod_times(chat_src):
                        if STATE.stop.is_set():
                            break
                        self.chat.msg(tt, text)
                    self.chat.close_through(dur)
                    lamp("chat", "ok", "chat replay scanned")
                except ImportError:
                    lamp("chat", "warn", "chat-downloader not installed")
                except Exception as e:
                    lamp("chat", "warn", "no chat replay")
                    log(f"no chat replay found: {str(e)[:120]}")
            else:
                lamp("chat", "off", "no chat link given")
            with self.lock:
                self.pending.sort(key=lambda p: -(p["strength"] + len(p["kinds"])))
                keep = top or 8
                if len(self.pending) > keep:
                    log(f"{len(self.pending)} moments found, keeping the strongest {keep} (use --top to change)")
                    self.pending = self.pending[:keep]
                if not self.pending:
                    log("no moments found. Lower shout_over_db in config.toml and try again.")
            self.extractor_loop(until_idle=True)
            self.render_q.join()
        finally:
            STATE.stop.set()
            STATE.busy = ""

    def run_live(self, url: str, simulate: bool = False, top: int | None = None):
        if not simulate:
            status = live_status(url)
            if status == "is_upcoming":
                log("the stream has not started yet, waiting (checking every 30 s)")
                STATE.reset_run("live", url)
                STATE.busy = "Waiting for live stream to start..."
                while live_status(url) == "is_upcoming" and not STATE.stop.is_set():
                    time.sleep(30)
                if STATE.stop.is_set():
                    return
                status = live_status(url)
            if status != "is_live":
                log(f"this link is not live right now ({status}), so I will scan it like a past stream instead")
                return self.run_vod(url, top=top or 8)
        self._reset_for_run("live", ("practice file " + url) if simulate else url, vod_mode=False)
        try:
            self.source = LiveSource(self.cfg)
            self.chat = ChatTrigger(self.cfg.triggers, lambda k, t, s, d: self.add_moment(k, t, s, d), now_rel())
            shutil.rmtree(BUF_DIR, ignore_errors=True)
            BUF_DIR.mkdir(parents=True, exist_ok=True)
            threading.Thread(target=self.extractor_loop, daemon=True, name="extractor").start()
            threading.Thread(target=chat_ticker, args=(self,), daemon=True).start()
            if simulate:
                lamp("chat", "off", "no chat in practice mode")
            else:
                threading.Thread(target=chat_live_loop, args=(self, url), daemon=True).start()
            rec = Recorder(self, url, simulate)
            rt = threading.Thread(target=rec.run, daemon=True)
            rt.start()
            log("watching the stream.")
            while rt.is_alive() and not STATE.stop.is_set():
                time.sleep(0.5)
            STATE.stop.set()
            rt.join(15)
            self.draining = True
            self.render_q.join()
        finally:
            STATE.stop.set()
            STATE.busy = ""

    def start_job(self, source: str, mode: str = "vod", top: int = 8, game: str | None = None, layout: str | None = None):
        src = (source or "").strip().strip('"').strip("'")
        if not src:
            raise ValueError("paste a stream/video link or choose a video file first")
        if mode not in ("vod", "live", "simulate"):
            raise ValueError("unknown mode")
        is_url = src.lower().startswith(("http://", "https://"))
        if (mode in ("vod", "simulate") or not is_url) and not is_url and not Path(src).exists():
            raise ValueError(f"video file not found: {src}")
        with self._job_lock:
            if self.is_job_running():
                raise RuntimeError("a clipping job is already running (press Stop first)")
            if game and game.strip():
                self.cfg.stream.game = game.strip()
            if layout in ("auto", "blur", "split", "crop"):
                self.cfg.layout.style = layout
            top_n = max(1, min(30, int(top or 8)))

            def _runner():
                try:
                    if mode == "vod":
                        self.run_vod(src, top=top_n)
                    elif mode == "simulate":
                        self.run_live(src, simulate=True)
                    else:
                        self.run_live(src, simulate=False, top=top_n)
                except Exception as e:
                    log(f"job failed: {e}")
                    lamp("recorder", "bad", str(e)[:80])
                finally:
                    self.mode = "review"
                    self.vod_mode = False
                    STATE.mode = "review"
                    STATE.busy = ""
                    log("done. Ready for another video or review.")

            self._job_thread = threading.Thread(target=_runner, daemon=True, name="job")
            self._job_thread.start()

    def ensure_worker(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self.worker_loop, daemon=True, name="worker")
            self._worker.start()
        return self._worker

    def load_clips(self):
        for d in sorted(CLIPS_DIR.glob("*")):
            m = d / "meta.json"
            if m.exists():
                try:
                    meta = json.loads(m.read_text(encoding="utf-8"))
                    if meta.get("status") == "processing":
                        meta["status"] = "error"
                        meta["error"] = "the clipper was closed while this clip was being made"
                    self.clips[meta["id"]] = meta
                except Exception:
                    pass

    def cleanup_raw(self):
        cutoff = time.time() - self.cfg.clip.raw_keep_days * 86400
        for d in CLIPS_DIR.glob("*"):
            raw = d / "raw.mp4"
            if raw.exists() and raw.stat().st_mtime < cutoff:
                raw.unlink(missing_ok=True)

    def save_meta(self, meta):
        self.clips[meta["id"]] = meta
        d = CLIPS_DIR / meta["id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    def on_segment(self, seg):
        self.source.add(seg)
        try:
            raw = b"".join(audio_chunks(seg.path))
            self.audio.feed(seg.gs, db_per_second(raw))
            lamp("audio", "ok", "listening")
        except Exception as e:
            lamp("audio", "bad", "cannot read audio")
            log(f"audio check failed: {e}")

    def emit_moment_audio(self, kind, t, strength, detail):
        self.add_moment(kind, t, strength, detail)

    def add_moment(self, kind, t, strength, detail, win=None):
        c = self.cfg.clip
        with self.lock:
            STATE.marks.append((t, kind))
            if not win:
                for p in self.pending:
                    if not p.get("win") and abs(p["t"] - t) < c.merge_seconds:
                        p["kinds"].add(kind)
                        p["strength"] += strength
                        p["t"] = min(p["t"], t)
                        p["detail"].append(detail)
                        log(f"extra signal ({kind}) joined the moment already waiting: {detail}")
                        return
                if any(abs(a - t) < c.merge_seconds for a in self.accepted):
                    log(f"signal ({kind}) is close to a clip that already exists, skipped")
                    return
            if not win:
                self.accepted.append(t)
            item = {"t": t, "kinds": {kind}, "strength": float(strength), "detail": [detail], "win": win,
                    "created": time.time()}
            self.pending.append(item)
            label = time.strftime("%H:%M:%S", time.localtime(STATE.t0 + t)) if not self.vod_mode else f"{int(t // 60)}:{int(t % 60):02d}"
            log(f"moment found at {label} ({kind}): {detail}")

    def clip_now(self):
        if self.vod_mode or self.source is None:
            raise RuntimeError("Clip it now only works while recording a live stream")
        end = STATE.rec_end
        if end < 10:
            raise RuntimeError("nothing has been recorded yet")
        a = max(0.0, end - self.cfg.clip.manual_seconds)
        self.add_moment("manual", end, 3.0, "you pressed Clip it now", win=(a, end))

    def ready(self, item) -> bool:
        if self.vod_mode or self.draining:
            return True
        need = item["win"][1] if item["win"] else item["t"] + self.cfg.clip.post_seconds
        return STATE.rec_end >= need + 0.5

    def extractor_loop(self, until_idle=False):
        while True:
            with self.lock:
                due = [p for p in self.pending if self.ready(p)]
                for p in due:
                    self.pending.remove(p)
                self.extracting += len(due)
            for item in due:
                try:
                    self.extract(item)
                except Exception as e:
                    log(f"could not cut that moment: {e}")
                finally:
                    with self.lock:
                        self.extracting -= 1
            with self.lock:
                idle = not self.pending and self.extracting == 0
            if idle and (STATE.stop.is_set() or until_idle):
                break
            time.sleep(0.5)

    def extract(self, item):
        c = self.cfg.clip
        self.n += 1
        cid = time.strftime("%Y%m%d-%H%M%S", time.localtime()) + f"-{self.n:03d}"
        d = CLIPS_DIR / cid
        d.mkdir(parents=True, exist_ok=True)
        a, b = item["win"] if item["win"] else (item["t"] - c.pre_seconds, item["t"] + c.post_seconds)
        meta = {"id": cid, "status": "processing", "kinds": sorted(item["kinds"]), "t": round(item["t"], 1),
                "title": "Making this clip...", "hashtags": [], "score": 0, "score_source": "", "reason": "",
                "created": time.time(), "layout": self.cfg.layout.style, "detail": item["detail"]}
        self.save_meta(meta)
        if not STATE.busy:
            STATE.busy = "Pulling the footage for a new clip"
        a2, b2 = self.source.extract(a, b, d / "raw.mp4")
        meta["raw_start"], meta["raw_dur"] = round(a2, 2), round(b2 - a2, 2)
        meta["at"] = (time.strftime("%H:%M:%S", time.localtime(STATE.t0 + item["t"])) if not self.vod_mode
                      else f"{int(item['t'] // 60)}:{int(item['t'] % 60):02d} into the video")
        self.save_meta(meta)
        self.render_q.put({"type": "new", "id": cid, "item": item})

    def worker_loop(self):
        while True:
            try:
                job = self.render_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                jtype = job["type"]
                if jtype == "new":
                    self.process_new(job)
                elif jtype == "upload":
                    self.process_upload(job)
                elif jtype == "hf_render":
                    self.process_hf_render(job)
                else:
                    self.process_rerender(job)
            except Exception as e:
                log(f"clip failed: {e}")
                meta = self.clips.get(job["id"])
                if meta:
                    meta["status"], meta["error"] = "error", str(e)[-300:]
                    self.save_meta(meta)
            finally:
                STATE.busy = ""
                self.render_q.task_done()

    def process_new(self, job):
        cfg = self.cfg
        meta, item = self.clips[job["id"]], job["item"]
        d = CLIPS_DIR / meta["id"]
        raw = d / "raw.mp4"
        dur = meta["raw_dur"]
        words: list[dict] = []
        STATE.busy = f"Listening to clip {meta['id']}"
        if cfg.captions.enabled and has_audio(raw):
            try:
                words = transcribe(cfg, raw)
            except ImportError:
                lamp("whisper", "bad", "faster-whisper not installed")
                log("captions skipped: run 'pip install faster-whisper'")
            except Exception as e:
                lamp("whisper", "bad", "speech model failed")
                log(f"speech recognition failed: {e}")
        ai = None
        if cfg.ai.enabled and os.environ.get("GEMINI_API_KEY"):
            STATE.busy = f"Asking Gemini about clip {meta['id']}"
            try:
                ai = gemini_analyze(cfg, raw, item, words, dur)
                lamp("ai", "ok", f"{cfg.ai.model}")
                words = apply_ai_words(cfg, words, ai)
                meta["score_source"] = "gemini"
            except ImportError:
                lamp("ai", "bad", "google-genai not installed")
                log("AI skipped: run 'pip install google-genai'")
            except Exception as e:
                lamp("ai", "bad", "Gemini did not answer")
                log(f"Gemini failed, trying the next option: {str(e)[:160]}")
        elif cfg.ai.enabled and not cfg.ai.local_enabled:
            lamp("ai", "warn", "no GEMINI_API_KEY in .env")
        if ai is None and cfg.ai.enabled and cfg.ai.local_enabled:
            STATE.busy = f"Asking the local model about clip {meta['id']}"
            try:
                ai = local_analyze(cfg, item, words, dur)
                words = apply_ai_words(cfg, words, ai)
                meta["score_source"] = "local model"
                lamp("ai", "warn", f"local model {cfg.ai.local_model} (Gemini not used)")
                log(f"local model answered ({cfg.ai.local_model})")
            except Exception as e:
                lamp("ai", "bad", "no AI answered")
                log(f"local model failed ({str(e)[:120]}). Using the built-in score.")
        if ai is None:
            ai = heuristic(cfg, item)
            meta["score_source"] = "built-in"
        meta.update({k: ai.get(k, meta.get(k)) for k in ("title", "hashtags", "mood", "score", "reason")})
        (d / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        cs = snap_point(words, 0.0, 0.0, min(3.0, dur / 3)) if words else 0.0
        ce = snap_point(words, dur, max(dur - 3.0, dur * 2 / 3), dur) if words else dur
        cs, ce = max(0.0, cs), min(dur, ce)
        if ce - cs < 8:
            cs, ce = 0.0, dur
        meta["cut_start"], meta["cut_end"] = round(cs, 2), round(ce, 2)
        STATE.busy = f"Cutting clip {meta['id']}"
        eff_layout = render_clip(cfg, d, words, cs, ce, meta["layout"])
        meta.update({"status": "ready", "duration": round(ce - cs, 1), "layout": eff_layout, "error": ""})
        self.save_meta(meta)
        log(f"clip ready: score {meta['score']} - {meta['title']}")

    def queue_upload(self, meta):
        meta["uploading"] = True
        self.save_meta(meta)
        self.render_q.put({"type": "upload", "id": meta["id"]})

    def process_upload(self, job):
        meta = self.clips.get(job["id"])
        if not meta:
            return
        STATE.busy = f"Uploading clip {meta['id']} to YouTube"
        try:
            meta["youtube_url"] = youtube_upload(self.cfg, CLIPS_DIR / meta["id"], meta, STATE.source)
            meta["uploaded_at"] = time.time()
            meta["upload_error"] = ""
            lamp("youtube", "ok", f"uploaded as {self.cfg.upload.privacy}")
            log(f"uploaded to YouTube ({self.cfg.upload.privacy}): {meta['youtube_url']}")
        except ImportError:
            meta["upload_error"] = "YouTube libraries missing: pip install google-api-python-client google-auth-oauthlib"
            lamp("youtube", "bad", "libraries missing")
            log("upload skipped: " + meta["upload_error"])
        except Exception as e:
            meta["upload_error"] = str(e)[:300]
            lamp("youtube", "bad", "upload failed")
            log(f"YouTube upload failed: {str(e)[:200]}")
        finally:
            meta["uploading"] = False
            self.save_meta(meta)

    def process_rerender(self, job):
        meta = self.clips[job["id"]]
        d = CLIPS_DIR / meta["id"]
        words = json.loads((d / "words.json").read_text(encoding="utf-8")) if (d / "words.json").exists() else []
        STATE.busy = f"Cutting clip {meta['id']} again"
        eff_layout = render_clip(self.cfg, d, words, job["start"], job["end"], job["layout"])
        meta.update({"status": "ready", "cut_start": round(job["start"], 2), "cut_end": round(job["end"], 2),
                     "duration": round(job["end"] - job["start"], 1), "layout": eff_layout, "error": ""})
        self.save_meta(meta)
        log(f"clip cut again: {meta['id']}")

    def process_hf_render(self, job):
        meta = self.clips[job["id"]]
        d = CLIPS_DIR / meta["id"]
        words = json.loads((d / "words.json").read_text(encoding="utf-8")) if (d / "words.json").exists() else []
        STATE.busy = f"Rendering clip {meta['id']} with HyperFrames"
        render_hyperframes(self.cfg, d, meta, words)
        meta.update({"status": "ready", "voice_rev": int(time.time() * 1000), "error": ""})
        self.save_meta(meta)

    def queue_rerender(self, cid: str, start: float, end: float, layout: str):
        meta = self.clips[cid]
        meta["status"] = "processing"
        self.save_meta(meta)
        self.render_q.put({"type": "rerender", "id": cid, "start": start, "end": end, "layout": layout})

    def rerender(self, cid, start, end, layout):
        meta = self.clips.get(cid)
        if not meta or not (CLIPS_DIR / cid / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        if not (0 <= start < end <= meta["raw_dur"] + 0.01) or end - start < 3:
            raise ValueError(f"start and end must be inside 0 and {meta['raw_dur']} seconds, at least 3 seconds apart")
        if layout not in ("auto", "blur", "split", "crop"):
            raise ValueError("unknown layout")
        self.queue_rerender(cid, start, end, layout)

    def draft_voice(self, cid: str) -> str:
        meta = self.clips.get(cid)
        if not meta:
            raise ValueError("unknown clip")
        d = CLIPS_DIR / cid
        words = json.loads((d / "words.json").read_text(encoding="utf-8")) if (d / "words.json").exists() else []
        text = draft_commentary(self.cfg, meta, words, d / "raw.mp4")
        meta["voice_text"] = text
        self.save_meta(meta)
        return text

    def apply_ai_voice(self, cid: str, text: str, voice: str):
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        text = (text or "").strip()
        if not text:
            raise ValueError("write or draft a commentary line first")
        voice = (voice or self.cfg.voice.voice).strip()
        if not re.match(r"^[A-Za-z0-9-]+$", voice):
            raise ValueError("invalid voice name")
        synth_voiceover(text, voice, d / "voice_track.wav")
        meta["voice_text"] = text
        meta["voice_name"] = voice
        meta["voice_source"] = "ai"
        meta["voice_rev"] = int(time.time() * 1000)
        self.queue_rerender(cid, meta["cut_start"], meta["cut_end"], meta["layout"])

    def apply_mic_voice(self, cid: str, audio_b64: str, mime: str):
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        save_mic_voiceover(audio_b64, mime, d / "voice_track.wav")
        meta["voice_source"] = "mic"
        meta["voice_rev"] = int(time.time() * 1000)
        self.queue_rerender(cid, meta["cut_start"], meta["cut_end"], meta["layout"])

    def clear_voice(self, cid: str):
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        (d / "voice_track.wav").unlink(missing_ok=True)
        meta["voice_source"] = ""
        meta["voice_rev"] = int(time.time() * 1000)
        self.queue_rerender(cid, meta["cut_start"], meta["cut_end"], meta["layout"])

    def hf_preview(self, cid: str) -> str:
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        words = json.loads((d / "words.json").read_text(encoding="utf-8")) if (d / "words.json").exists() else []
        return preview_hyperframes(self.cfg, d, meta, words)

    def hf_render(self, cid: str):
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        meta["status"] = "processing"
        self.save_meta(meta)
        self.render_q.put({"type": "hf_render", "id": cid})
