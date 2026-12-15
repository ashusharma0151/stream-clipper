"""Clip rendering pipeline and App job coordinator."""
from __future__ import annotations

import collections
import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path

from .ai import ai_rerank_moments, analyze_clip_ai, heuristic_extras, review_join_pair, transcribe
from .captions import build_ass, snap_point
from .config import BASE, BUF_DIR, CLIPS_DIR
from .features import record_processed, resolve_broll_image
from .hyperframes import preview_hyperframes, render_hyperframes
from .media import FFMPEG, FileSource, LiveSource, Recorder, RemoteStreamSource, audio_chunks, db_per_second, download_vod, fetch_vod_subtitles_and_info, has_audio, live_status, pick_encoder, probe_duration, probe_link, resolve_audio_url, run
from .focus import LiveFocusTrigger, expand_brief_async, resolve_brief, vod_cues_from_whisper
from .moments import find_local_sidecars, parse_info_json, parse_vtt, scan_transcript_candidates
from .reframe import append_broll_overlays, layout_filter, resolve_layout
from .state import STATE, lamp, log, now_rel
from .triggers import AudioTrigger, ChatTrigger, chat_live_loop, chat_ticker, chat_vod_times
from .voice import build_voice_audio_filter, build_voiceover_words, draft_commentary, save_mic_voiceover, synth_voiceover
from .youtube import youtube_upload


def _clip_window(cfg, options: dict | None) -> tuple[float, float, float, float]:
    """Return (pre_s, post_s, min_dur, max_dur) for preferred clip length / 60s+ preset."""
    opts = options or {}
    clen = str(opts.get("clip_length") or "auto").lower()
    if opts.get("tiktok_60s") or clen == "long":
        return 52.0, 20.0, 60.0, 90.0
    if clen == "medium":
        return 32.0, 13.0, 30.0, 60.0
    if clen == "short":
        return 17.0, 7.0, 15.0, 30.0
    return float(cfg.clip.pre_seconds), float(cfg.clip.post_seconds), 8.0, 95.0


def render_clip(cfg, d: Path, words: list[dict], cs: float, ce: float, layout: str,
                options: dict | None = None, broll_items: list[dict] | None = None) -> str:
    opts = options or {}
    eff_layout, layout_info = resolve_layout(
        cfg, layout, d / "raw.mp4", cs, ce, video_type=str(opts.get("video_type") or "auto")
    )
    voice_wav = d / "voice_track.wav"
    effective_words = words
    if voice_wav.exists():
        vw_file = d / "voice_words.json"
        v_words: list[dict] = []
        if vw_file.exists():
            try:
                v_words = json.loads(vw_file.read_text(encoding="utf-8"))
            except Exception:
                v_words = []
        if not v_words:
            vtxt = ""
            meta_file = d / "meta.json"
            if meta_file.exists():
                try:
                    vtxt = str(json.loads(meta_file.read_text(encoding="utf-8")).get("voice_text") or "")
                except Exception:
                    pass
            v_words = build_voiceover_words(cfg, voice_wav, voice_text=vtxt)
            if v_words:
                vw_file.write_text(json.dumps(v_words, ensure_ascii=False), encoding="utf-8")
        if v_words:
            effective_words = [
                {**w, "start": cs + float(w["start"]), "end": cs + float(w["end"])}
                for w in v_words
            ]
    (d / "subs.ass").write_text(build_ass(cfg, effective_words, cs, ce, eff_layout, options=opts), encoding="utf-8")
    active_broll = [
        b for b in (broll_items or [])
        if b.get("enabled", True) and b.get("image_file") and (d / str(b["image_file"])).exists()
    ]
    fc = layout_filter(cfg, eff_layout, layout_info, out_label="vbase" if active_broll else "v")
    dur_s = max(0.5, ce - cs)
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{cs:.3f}", "-t", f"{ce - cs:.3f}", "-i", "raw.mp4"]
    next_idx = 1
    if voice_wav.exists():
        cmd += ["-i", voice_wav.name]
        fc += build_voice_audio_filter(cfg, has_audio(d / "raw.mp4"), dur_s)
        next_idx = 2
    for b in active_broll:
        cmd += ["-i", str(b["image_file"])]
    if active_broll:
        fc = append_broll_overlays(fc, active_broll, next_idx, is_longform=(eff_layout == "longform"))
    cmd += ["-filter_complex", fc, "-map", "[v]"]
    if voice_wav.exists():
        cmd += ["-map", "[aout]", "-t", f"{ce - cs:.3f}"]
    else:
        cmd += ["-map", "0:a:0?", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]
    cmd += [*pick_encoder(cfg), "-c:a", "aac", "-b:a", "160k",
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
        self.focus = None
        self.live_focus = None
        self.focus_fallback = False
        self.signals: list[dict] = []
        self._sig_log: dict = {}
        self.draining = False
        self.extracting = 0
        self.vod_mode = mode == "vod"
        self.current_options: dict = {}
        self.job_queue: list[dict] = []
        self._queue_cancel = False
        self._run_clips_count = 0
        self._worker: threading.Thread | None = None
        self._job_thread: threading.Thread | None = None
        self._job_lock = threading.Lock()
        self.quitting = threading.Event()
        self.window_hidden = False
        self._deferred_renders: list[dict] = []
        self.background_errors: collections.deque = collections.deque(maxlen=20)
        self.tray_supported = False
        self.tray_reason = "System tray mode requires the desktop app window."
        CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        self.load_clips()
        self.cleanup_raw()

    def is_job_running(self) -> bool:
        return self._job_thread is not None and self._job_thread.is_alive()

    def stop_job(self):
        self._queue_cancel = True
        STATE.stop.set()

    def record_bg_error(self, msg: str):
        text = str(msg or "").strip()
        if not text:
            return
        self.background_errors.append({
            "time": time.strftime("%H:%M:%S"),
            "message": text[:240],
        })

    def clear_bg_errors(self):
        self.background_errors.clear()

    def set_window_hidden(self, hidden: bool):
        with self._job_lock:
            self.window_hidden = bool(hidden)
            if not self.window_hidden and not self.quitting.is_set():
                # Resume any deferred renders or waiting jobs when user reopens the window
                while self._deferred_renders:
                    self.render_q.put(self._deferred_renders.pop(0))
                if not self.is_job_running() and self.job_queue and not self._queue_cancel:
                    self._launch_job_unlocked(self.job_queue.pop(0))
        if not hidden:
            self.ensure_worker()

    def background_status(self) -> dict:
        bg = getattr(self.cfg, "background", None)
        tray_enabled = bool(getattr(bg, "tray_enabled", False))
        cont_jobs = bool(getattr(bg, "continue_clipping_jobs", True))
        cont_renders = bool(getattr(bg, "continue_render_queue", True))
        cont_uploads = bool(getattr(bg, "continue_uploads", True))
        with self.lock:
            waiting = len(self.pending)
        q_total = self.render_q.qsize() + waiting + len(self._deferred_renders)
        active = self.is_job_running() or bool(STATE.busy) or self.render_q.qsize() > 0 or waiting > 0
        summary = "Idle"
        if STATE.busy:
            summary = STATE.busy
        elif self.is_job_running():
            summary = "Clipping job running"
        elif q_total:
            summary = f"Processing ({q_total} queued)"
        return {
            "tray_enabled": tray_enabled,
            "tray_supported": bool(self.tray_supported),
            "tray_reason": str(self.tray_reason or ""),
            "window_hidden": bool(self.window_hidden),
            "quitting": self.quitting.is_set(),
            "active": bool(active),
            "summary": summary,
            "deferred_count": len(self._deferred_renders),
            "errors": list(self.background_errors),
            "continue_clipping_jobs": cont_jobs,
            "continue_render_queue": cont_renders,
            "continue_uploads": cont_uploads,
        }

    def shutdown(self):
        """Stop all background tasks cleanly on application quit and prevent new work."""
        self.quitting.set()
        self._queue_cancel = True
        STATE.stop.set()
        with self._job_lock:
            self.job_queue.clear()
            self._deferred_renders.clear()
        with self.lock:
            self.pending.clear()
        while True:
            try:
                self.render_q.get_nowait()
                self.render_q.task_done()
            except queue.Empty:
                break
        if self._job_thread is not None and self._job_thread.is_alive():
            self._job_thread.join(timeout=2.0)
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def _reset_for_run(self, mode: str, source: str, vod_mode: bool):
        STATE.reset_run(mode, source)
        self.mode = mode
        self.vod_mode = vod_mode
        self.draining = False
        self._run_clips_count = 0
        with self.lock:
            self.pending.clear()
            self.accepted.clear()
            self.signals.clear()
        self.focus_fallback = False
        self.live_focus = None
        self.audio = AudioTrigger(self.cfg.triggers, self.emit_moment_audio)
        self.chat = None
        self.ensure_worker()

    def _build_joined_candidates(self, items: list[dict], dur: float) -> list[dict]:
        """Pair complementary moments into setup+payoff joined clips when Join Separate Moments is enabled."""
        if len(items) < 2 or not isinstance(self.source, (FileSource, RemoteStreamSource)):
            return []
        chron = sorted(items, key=lambda x: x["t"])
        joined = []
        used = set()
        for i in range(len(chron) - 1):
            if i in used:
                continue
            a, b = chron[i], chron[i + 1]
            gap = b["t"] - a["t"]
            if 22.0 <= gap <= 190.0:
                s1 = (max(0.0, a["t"] - 14.0), min(dur, a["t"] + 8.0))
                s2 = (max(0.0, b["t"] - 12.0), min(dur, b["t"] + 12.0))
                if s2[0] <= s1[1] + 4.0:
                    continue
                review = review_join_pair(
                    self.cfg, a["t"], b["t"],
                    "; ".join(a.get("detail") or ["moment A"]),
                    "; ".join(b.get("detail") or ["moment B"]),
                )
                if review.get("ok", True):
                    used.update((i, i + 1))
                    joined.append({
                        "t": a["t"],
                        "kinds": a["kinds"] | b["kinds"] | {"joined"},
                        "strength": (a["strength"] + b["strength"]) * 1.15,
                        "detail": [review.get("reason") or "Joined two separate moments"],
                        "win": (s1[0], s2[1]),
                        "segments": [s1, s2],
                        "joined": True,
                        "join_title": review.get("title") or "",
                        "created": time.time(),
                    })
                if len(joined) >= 2:
                    break
        return joined

    def run_vod(self, src: str, top: int = 8, chat_url: str | None = None, options: dict | None = None):
        is_url = src.lower().startswith(("http://", "https://"))
        opts = dict(options or {})
        self._apply_focus(opts)
        self.current_options = opts
        self._reset_for_run("vod", src, vod_mode=True)
        vid_dur = 0.0
        review_online = bool(is_url and opts.get("review_online", True))
        try:
            explicit_subs = Path(str(opts["subs_path"])) if opts.get("subs_path") else None
            explicit_info = Path(str(opts["info_json_path"])) if opts.get("info_json_path") else None

            if review_online:
                STATE.busy = "Inspecting online video (no full download)..."
                log("reviewing online video without full download ...")
                lamp("recorder", "off", "online review (no full download)")
                if explicit_subs and explicit_subs.exists() and explicit_info and explicit_info.exists():
                    sub_path, info_path = explicit_subs, explicit_info
                else:
                    dl_sub, dl_info = fetch_vod_subtitles_and_info(src)
                    sub_path = explicit_subs if (explicit_subs and explicit_subs.exists()) else dl_sub
                    info_path = explicit_info if (explicit_info and explicit_info.exists()) else dl_info

                cues = parse_vtt(sub_path) if (sub_path and sub_path.exists()) else []
                info_meta = parse_info_json(info_path) if (info_path and info_path.exists()) else {"heatmap": []}
                if info_meta.get("live_status") == "is_live":
                    log("this link is currently live — switching to live clipping mode")
                    return self.run_live(src, simulate=False, top=top, options=opts)

                heatmap = info_meta.get("heatmap") or []
                dur = float(info_meta.get("duration") or 0.0)
                if dur <= 0.0:
                    try:
                        pinfo = probe_link(src)
                        if pinfo.get("live_status") == "is_live":
                            return self.run_live(src, simulate=False, top=top, options=opts)
                        dur = float(pinfo.get("duration") or 0.0)
                    except Exception:
                        pass
                vid_dur = dur
                self.source = RemoteStreamSource(src, duration=dur)
                if cues:
                    log(f"transcript loaded: {len(cues)} cues ({sub_path.name})")
                if heatmap:
                    log(f"heatmap loaded: {len(heatmap)} buckets")

                self.chat = ChatTrigger(self.cfg.triggers, lambda k, tt, s, d: self.emit_signal(k, tt, s, d), 0.0)
                if cues or heatmap:
                    lamp("audio", "ok", "online fast scan")
                    lamp("chat", "off", "skipped for fast online review")
                else:
                    # Neither subs nor heatmap available online: stream audio only (still no video download)
                    audio_src = None
                    try:
                        audio_src = resolve_audio_url(src)
                    except Exception as e:
                        log(f"could not stream audio directly ({str(e)[:100]}), falling back to download")
                    if audio_src:
                        t = 0.0
                        lamp("audio", "warn", "scanning online audio")
                        STATE.busy = "Scanning online audio (no video download)..."
                        for chunk in audio_chunks(audio_src):
                            if STATE.stop.is_set():
                                break
                            dbs = db_per_second(chunk)
                            self.audio.feed(t, dbs)
                            t += len(dbs)
                            if dur <= 0.0:
                                self.source.duration = t
                        vid_dur = dur = self.source.duration or t
                        lamp("audio", "ok", "scanned")
                        chat_src = chat_url or src
                        if self.cfg.triggers.chat_enabled and not STATE.stop.is_set():
                            try:
                                lamp("chat", "warn", "reading the chat replay")
                                STATE.busy = "Reading chat replay..."
                                for tt, text in chat_vod_times(chat_src):
                                    if STATE.stop.is_set():
                                        break
                                    self.chat.msg(tt, text)
                                self.chat.close_through(dur)
                                lamp("chat", "ok", "chat replay scanned")
                            except Exception as e:
                                lamp("chat", "warn", "no chat replay")
                                log(f"no chat replay found: {str(e)[:120]}")
                        if self.focus.mode != "off" and self.cfg.focus.vod_transcribe and not STATE.stop.is_set():
                            lamp("focus", "warn", "transcribing")
                            try:
                                cues = vod_cues_from_whisper(self.cfg, audio_src, dur, float(self.cfg.focus.vod_transcribe_max_minutes))
                                log(f"speech read: {len(cues)} lines")
                                lamp("focus", "ok", f"{len(cues)} lines read")
                            except Exception as e:
                                lamp("focus", "bad", "speech model failed")
                                log(f"could not transcribe online audio: {str(e)[:120]}")
                            expand_brief_async(self.cfg, self.focus)
                    else:
                        path = download_vod(src)
                        self.source = FileSource(path)
                        dur = vid_dur = self.source.duration
            else:
                STATE.busy = "Downloading video..." if is_url else "Opening video file..."
                path = download_vod(src) if is_url else Path(src)
                if not path.exists():
                    raise RuntimeError(f"file not found: {path}")
                chat_src = chat_url or (src if is_url else None)
                self.source = FileSource(path)
                dur = self.source.duration
                vid_dur = dur
                log(f"scanning {dur / 60:.0f} minutes of video for moments")
                lamp("recorder", "off", "reading a file")

                if is_url and not (explicit_subs and explicit_info):
                    STATE.busy = "Fetching auto-captions and heatmap..."
                    dl_sub, dl_info = fetch_vod_subtitles_and_info(src)
                    sub_path = explicit_subs if (explicit_subs and explicit_subs.exists()) else dl_sub
                    info_path = explicit_info if (explicit_info and explicit_info.exists()) else dl_info
                else:
                    sub_path, info_path = find_local_sidecars(path, subs_path=explicit_subs, info_path=explicit_info)

                cues = parse_vtt(sub_path) if (sub_path and sub_path.exists()) else []
                info_meta = parse_info_json(info_path) if (info_path and info_path.exists()) else {"heatmap": []}
                heatmap = info_meta.get("heatmap") or []
                if cues:
                    log(f"transcript loaded: {len(cues)} cues ({sub_path.name})")
                if heatmap:
                    log(f"heatmap loaded: {len(heatmap)} buckets")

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
                self.chat = ChatTrigger(self.cfg.triggers, lambda k, tt, s, d: self.emit_signal(k, tt, s, d), 0.0)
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
                if (not cues and self.focus.mode != "off" and self.cfg.focus.vod_transcribe
                        and not STATE.stop.is_set()):
                    lamp("focus", "warn", "transcribing")
                    log("no subtitles found, listening to the video with Whisper so I can find what you asked for (slow on CPU)")
                    try:
                        cues = vod_cues_from_whisper(self.cfg, path, dur, float(self.cfg.focus.vod_transcribe_max_minutes))
                        log(f"speech read: {len(cues)} lines")
                        lamp("focus", "ok", f"{len(cues)} lines read")
                    except Exception as e:
                        lamp("focus", "bad", "speech model failed")
                        log(f"could not transcribe the video: {str(e)[:120]}")
                    expand_brief_async(self.cfg, self.focus)
            with self.lock:
                aud_sigs: list[dict] = []
                chat_sigs: list[dict] = []
                strict = self.focus.mode != "off"
                for p in list(self.pending) + [
                        {"t": s["t"], "strength": s["strength"], "detail": [s["detail"]],
                         "kinds": {s["kind"]}} for s in self.signals]:
                    sig_row = {
                        "t": float(p.get("t") or 0.0),
                        "strength": float(p.get("strength") or 1.0),
                        "detail": "; ".join(p.get("detail") or []),
                        "kind": "chat" if ("chat" in p.get("kinds", ()) or "hype" in p.get("kinds", ())) else "shout",
                    }
                    if sig_row["kind"] == "chat":
                        chat_sigs.append(sig_row)
                    else:
                        aud_sigs.append(sig_row)

                keep = top or 8
                candidates = scan_transcript_candidates(
                    cues, dur, heatmap=heatmap, audio_signals=aud_sigs, chat_signals=chat_sigs, top_candidates=30,
                    focus=self.focus if strict else None,
                )
                if strict and self.focus.gates_signals:
                    self.pending = []  # loud/chat spots only boosted matches; they are not moments by themselves
                    if not candidates:
                        log(f"nothing in this video matched: {self.focus.describe()}. "
                            "Try other words, set mode = \"boost\" in config.toml, or check that the video has speech.")
                if candidates and not STATE.stop.is_set():
                    STATE.busy = "AI re-ranking top candidates..."
                    selected, rank_src = ai_rerank_moments(self.cfg, candidates, dur, top_n=keep, options=opts)
                    self.pending = selected
                    log(f"{len(candidates)} smart candidates -> selected {len(self.pending)} diverse moments ({rank_src})")
                else:
                    if opts.get("join_moments") and len(self.pending) >= 2 and not STATE.stop.is_set():
                        joined = self._build_joined_candidates(self.pending, dur)
                        if joined:
                            log(f"join separate moments: created {len(joined)} joined clip candidate(s)")
                            self.pending.extend(joined)
                    self.pending.sort(key=lambda p: -(p["strength"] + len(p["kinds"])))
                    if len(self.pending) > keep:
                        log(f"{len(self.pending)} moments found, keeping the strongest {keep} (use --top to change)")
                        self.pending = self.pending[:keep]
                if not self.pending and dur >= 15.0 and not STATE.stop.is_set() and not (strict and self.focus.gates_signals):
                    # Ensure short/quiet videos (e.g., talking-head, product demos) still produce a clip
                    mid = dur * 0.5
                    pre_s, post_s, _, _ = _clip_window(self.cfg, opts)
                    self.pending.append({
                        "t": mid, "kinds": {"auto"}, "strength": 1.0,
                        "detail": ["selected main highlight window"],
                        "win": (max(0.0, mid - pre_s), min(dur, mid + post_s)),
                        "created": time.time(),
                    })
                    log("no loud spikes found — clipping best speech window instead")
            self.extractor_loop(until_idle=True)
            self.render_q.join()
            record_processed({
                "title": Path(src).name if not is_url else src,
                "channel": opts.get("creator_name") or self.cfg.stream.handle or "Local",
                "source": src,
                "video_type": opts.get("video_type") or "auto",
                "duration": round(vid_dur, 1),
                "clip_count": self._run_clips_count,
                "status": "stopped" if STATE.stop.is_set() else "completed",
            })
        finally:
            STATE.stop.set()
            STATE.busy = ""

    def run_live(self, url: str, simulate: bool = False, top: int | None = None, options: dict | None = None):
        opts = dict(options or {})
        self._apply_focus(opts)
        self.current_options = opts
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
                return self.run_vod(url, top=top or 8, options=opts)
        self._reset_for_run("live", ("practice file " + url) if simulate else url, vod_mode=False)
        try:
            self.source = LiveSource(self.cfg)
            self.chat = ChatTrigger(self.cfg.triggers, lambda k, t, s, d: self.emit_signal(k, t, s, d), now_rel())
            shutil.rmtree(BUF_DIR, ignore_errors=True)
            BUF_DIR.mkdir(parents=True, exist_ok=True)
            threading.Thread(target=self.extractor_loop, daemon=True, name="extractor").start()
            fc = self.cfg.focus
            if self.focus.mode != "off" and fc.live_transcribe:
                self.live_focus = LiveFocusTrigger(self, self.focus, cooldown_s=max(45.0, float(self.cfg.clip.merge_seconds)))
                self.live_focus.start()
                expand_brief_async(self.cfg, self.focus)
                log(f"listening for: {self.focus.describe()}")
            elif self.focus.gates_signals:
                self.focus_unavailable("live_transcribe is off in config.toml")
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
            record_processed({
                "title": url,
                "channel": opts.get("creator_name") or self.cfg.stream.handle or "Live",
                "source": url,
                "video_type": opts.get("video_type") or "auto",
                "duration": round(STATE.rec_end, 1),
                "clip_count": self._run_clips_count,
                "status": "completed",
            })
        finally:
            STATE.stop.set()
            STATE.busy = ""

    def _normalize_job_args(self, source: str, mode: str = "vod", top: int = 8, game: str | None = None,
                            layout: str | None = None, options: dict | None = None) -> dict:
        src = (source or "").strip().strip('"').strip("'")
        if not src:
            raise ValueError("paste a stream/video link or choose a video file first")
        if mode not in ("vod", "live", "simulate"):
            raise ValueError("unknown mode")
        if src.lower().startswith("file:///"):
            from urllib.parse import unquote
            src = unquote(src[8:] if os.name == "nt" else src[7:]).replace("/", os.sep)
        is_url = src.lower().startswith(("http://", "https://"))
        if not is_url:
            cand = Path(src).expanduser()
            if not cand.exists() and not cand.is_absolute():
                alt = BASE / cand
                if alt.exists():
                    cand = alt
            if not cand.exists() or not cand.is_file():
                raise ValueError(f"video file not found: {src}")
            src = str(cand.resolve())
            if mode == "live":
                mode = "vod"
        opts = dict(options or {})
        eff_layout = layout or self.cfg.layout.style
        if opts.get("longform"):
            eff_layout = "longform"
        elif opts.get("vertical_live"):
            eff_layout = "vertical"
        elif opts.get("video_type") == "podcast" and eff_layout == "auto":
            eff_layout = "podcast"
        elif opts.get("video_type") == "gaming" and eff_layout == "auto":
            eff_layout = "facecam_top"
        return {
            "id": f"job-{int(time.time() * 1000)}-{len(self.job_queue) + 1}",
            "source": src,
            "mode": mode,
            "top": max(1, min(30, int(top or 8))),
            "game": (game or "").strip(),
            "layout": eff_layout,
            "options": opts,
            "created": time.time(),
        }

    def enqueue_job(self, source: str, mode: str = "vod", top: int = 8, game: str | None = None,
                    layout: str | None = None, options: dict | None = None) -> dict:
        if self.quitting.is_set():
            raise RuntimeError("application is shutting down")
        job = self._normalize_job_args(source, mode, top, game, layout, options)
        with self._job_lock:
            # Avoid duplicate jobs for the same source + mode
            if self.is_job_running() and STATE.source == job["source"] and self.mode == job["mode"]:
                return {"started": False, "duplicate": True, "job": job}
            dup = next((j for j in self.job_queue if j["source"] == job["source"] and j["mode"] == job["mode"]), None)
            if dup is not None:
                return {"started": False, "duplicate": True, "job": dup}
            allow_bg_jobs = bool(getattr(getattr(self.cfg, "background", None), "continue_clipping_jobs", True))
            if not self.is_job_running() and not self.job_queue and (not self.window_hidden or allow_bg_jobs):
                self._launch_job_unlocked(job)
                return {"started": True, "job": job}
            self.job_queue.append(job)
            log(f"added to queue ({len(self.job_queue)} waiting): {job['source']}")
            return {"started": False, "job": job}

    def remove_queued_job(self, jid: str):
        with self._job_lock:
            self.job_queue = [j for j in self.job_queue if j["id"] != jid]

    def clear_queue(self):
        with self._job_lock:
            self.job_queue.clear()

    def _launch_job_unlocked(self, job: dict):
        self._queue_cancel = False
        if job.get("game"):
            self.cfg.stream.game = job["game"]
        valid_layouts = ("auto", "facecam_top", "blur", "split", "crop", "longform", "vertical", "podcast", "webinar", "talking_head", "product_demo")
        if job.get("layout") in valid_layouts:
            self.cfg.layout.style = job["layout"]
        opts = dict(job.get("options") or {})

        def _runner():
            try:
                if job["mode"] == "vod":
                    self.run_vod(job["source"], top=job["top"], options=opts)
                elif job["mode"] == "simulate":
                    self.run_live(job["source"], simulate=True, options=opts)
                else:
                    self.run_live(job["source"], simulate=False, top=job["top"], options=opts)
            except Exception as e:
                log(f"job failed: {e}")
                self.record_bg_error(f"Job failed: {e}")
                lamp("recorder", "bad", str(e)[:80])
            finally:
                self.mode = "review"
                self.vod_mode = False
                STATE.mode = "review"
                STATE.busy = ""
                log("done. Ready for another video or review.")
                next_job = None
                allow_bg_jobs = bool(getattr(getattr(self.cfg, "background", None), "continue_clipping_jobs", True))
                with self._job_lock:
                    if (
                        not self.quitting.is_set()
                        and not self._queue_cancel
                        and self.job_queue
                        and (not self.window_hidden or allow_bg_jobs)
                    ):
                        next_job = self.job_queue.pop(0)
                if next_job:
                    with self._job_lock:
                        if not self.quitting.is_set():
                            self._launch_job_unlocked(next_job)

        self._job_thread = threading.Thread(target=_runner, daemon=True, name="job")
        self._job_thread.start()

    def start_job(self, source: str, mode: str = "vod", top: int = 8, game: str | None = None,
                  layout: str | None = None, options: dict | None = None):
        if self.quitting.is_set():
            raise RuntimeError("application is shutting down")
        job = self._normalize_job_args(source, mode, top, game, layout, options)
        with self._job_lock:
            if self.is_job_running():
                raise RuntimeError("a clipping job is already running (press Stop first, or click + Add to queue)")
            self._launch_job_unlocked(job)

    def ensure_worker(self):
        if self.quitting.is_set():
            return None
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
                    changed = False
                    if meta.get("status") == "processing":
                        meta["status"] = "error"
                        meta["error"] = "Interrupted when the app was closed — click Remake to finish this clip"
                        changed = True
                    elif meta.get("status") == "ready" and not (d / "clip.mp4").exists():
                        meta["status"] = "error"
                        meta["error"] = "Clip video file is missing — click Remake to rebuild it"
                        changed = True
                    if changed:
                        try:
                            m.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
                        except OSError:
                            pass
                    self.clips[meta["id"]] = meta
                except Exception:
                    pass

    def cleanup_raw(self):
        cutoff = time.time() - self.cfg.clip.raw_keep_days * 86400
        for d in CLIPS_DIR.glob("*"):
            raw = d / "raw.mp4"
            meta = self.clips.get(d.name)
            if meta and meta.get("status") in ("processing", "error"):
                continue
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
        if self.live_focus is not None:
            self.live_focus.feed(seg)

    def emit_moment_audio(self, kind, t, strength, detail):
        self.emit_signal(kind, t, strength, detail)

    def _apply_focus(self, opts: dict):
        """Work out what to clip (your brief, else the built-in story moments) and share it with the AI prompts."""
        self.focus = resolve_brief(self.cfg, opts)
        opts["focus_brief"] = self.focus.text
        opts["focus_brief_custom"] = bool(self.focus.from_brief and self.focus.mode != "off")

    def emit_signal(self, kind, t, strength, detail):
        """Loud / chat spikes. With a brief active they only BOOST a matching moment, they never create one."""
        f = self.focus
        if f is None or not f.gates_signals or self.focus_fallback:
            return self.add_moment(kind, t, strength, detail)
        with self.lock:
            self.signals.append({"t": float(t), "strength": float(strength), "detail": detail, "kind": kind})
            del self.signals[:-200]
            near = any(abs(p["t"] - t) < self.cfg.clip.merge_seconds and "focus" in p["kinds"] for p in self.pending)
        STATE.marks.append((t, kind))
        if near:
            return self.add_moment(kind, t, strength, detail)
        if time.time() - self._sig_log.get(kind, 0) > 60:
            self._sig_log[kind] = time.time()
            log(f"{kind} spike ignored: nothing matching your brief was said (loudness alone does not make a clip)")

    def add_focus_moment(self, t, strength, detail):
        self.add_moment("focus", t, strength, detail)
        with self.lock:
            near = [s for s in self.signals if abs(s["t"] - t) <= 20.0]
        for s in near:  # a shout/chat spike right there makes it rank higher
            self.add_moment(s["kind"], s["t"], s["strength"], s["detail"])

    def focus_unavailable(self, why: str):
        if getattr(self.cfg.focus, "loud_fallback", False):
            if not self.focus_fallback:
                self.focus_fallback = True
                lamp("focus", "warn", "fallback: loudness")
                log(f"cannot read the speech live ({why}), falling back to loud-moment clipping (loud_fallback = true)")
        else:
            lamp("focus", "bad", "cannot read speech")
            log(f"cannot read the speech live ({why}). No clips will be made from loudness. Fix speech recognition (pip install faster-whisper) or use Clip it now.")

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
        opts = dict(self.current_options or {})
        pre_s, post_s, _, _ = _clip_window(self.cfg, opts)
        self.n += 1
        cid = time.strftime("%Y%m%d-%H%M%S", time.localtime()) + f"-{self.n:03d}"
        d = CLIPS_DIR / cid
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": cid, "status": "processing", "stage": "queued", "kinds": sorted(item["kinds"]), "t": round(item["t"], 1),
            "strength": round(float(item.get("strength", 1.0)), 3),
            "title": item.get("title") or item.get("join_title") or "Making this clip...",
            "hashtags": list(item.get("hashtags") or []),
            "score": int(item.get("score") or 0),
            "score_source": str(item.get("score_source") or ""),
            "reason": str(item.get("why") or item.get("reason") or ""),
            "category": str(item.get("category") or ""),
            "hook": str(item.get("hook") or ""),
            "transcript_snippet": str(item.get("transcript_snippet") or item.get("snippet_hinglish") or ""),
            "needs_censoring": bool(item.get("needs_censoring", False)),
            "created": time.time(), "layout": self.cfg.layout.style,
            "detail": item["detail"], "joined": bool(item.get("joined")),
            "join_title": str(item.get("join_title") or ""),
            "join_segments": [], "options": opts, "broll": [],
            "hook_title_card": False, "hook_text": "",
        }
        if isinstance(self.source, FileSource):
            meta["source_path"] = str(self.source.path)
        elif isinstance(self.source, RemoteStreamSource):
            meta["source_url"] = self.source.url
            meta["source_duration"] = self.source.duration
        self.save_meta(meta)
        if not STATE.busy:
            STATE.busy = "Pulling the footage for a new clip"
        if item.get("segments") and isinstance(self.source, (FileSource, RemoteStreamSource)):
            a2, b2, seg_meta = self.source.extract_segments(item["segments"], d / "raw.mp4")
            from .media import probe_duration
            raw_dur = probe_duration(d / "raw.mp4") or sum(s["out_end"] - s["out_start"] for s in seg_meta)
            meta["raw_start"], meta["raw_dur"] = round(a2, 2), round(raw_dur, 2)
            meta["join_segments"] = seg_meta
        else:
            a, b = item["win"] if item["win"] else (item["t"] - pre_s, item["t"] + post_s)
            a2, b2 = self.source.extract(a, b, d / "raw.mp4")
            meta["raw_start"], meta["raw_dur"] = round(a2, 2), round(b2 - a2, 2)
        meta["at"] = (time.strftime("%H:%M:%S", time.localtime(STATE.t0 + item["t"])) if not self.vod_mode
                      else f"{int(item['t'] // 60)}:{int(item['t'] % 60):02d} into the video")
        self.save_meta(meta)
        self.render_q.put({"type": "new", "id": cid, "item": item})

    def worker_loop(self):
        while not self.quitting.is_set():
            try:
                job = self.render_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if self.quitting.is_set():
                self.render_q.task_done()
                break
            jtype = job["type"]
            if self.window_hidden:
                bg = getattr(self.cfg, "background", None)
                allow_upload = bool(getattr(bg, "continue_uploads", True))
                allow_render = bool(getattr(bg, "continue_render_queue", True))
                if (jtype == "upload" and not allow_upload) or (jtype != "upload" and not allow_render):
                    with self._job_lock:
                        self._deferred_renders.append(job)
                    self.render_q.task_done()
                    continue
            try:
                if jtype == "new":
                    self.process_new(job)
                elif jtype == "remake":
                    self.process_remake(job)
                elif jtype == "upload":
                    self.process_upload(job)
                elif jtype == "hf_render":
                    self.process_hf_render(job)
                else:
                    self.process_rerender(job)
            except Exception as e:
                log(f"clip failed: {e}")
                self.record_bg_error(f"Clip {job.get('id', '')} failed: {e}")
                meta = self.clips.get(job["id"])
                if meta:
                    meta["status"], meta["stage"], meta["error"] = "error", "", str(e)[-300:]
                    self.save_meta(meta)
            finally:
                STATE.busy = ""
                self.render_q.task_done()

    def process_new(self, job):
        cfg = self.cfg
        meta, item = self.clips[job["id"]], job["item"]
        opts = dict(meta.get("options") or {})
        d = CLIPS_DIR / meta["id"]
        raw = d / "raw.mp4"
        dur = meta["raw_dur"]
        words: list[dict] = []
        meta["stage"] = "transcribing"
        STATE.busy = f"Listening to clip {meta['id']}"
        cap_enabled = opts.get("captions_enabled", cfg.captions.enabled)
        if cap_enabled and has_audio(raw):
            try:
                words = transcribe(cfg, raw)
            except ImportError:
                lamp("whisper", "bad", "faster-whisper not installed")
                log("captions skipped: run 'pip install faster-whisper'")
            except Exception as e:
                lamp("whisper", "bad", "speech model failed")
                log(f"speech recognition failed: {e}")
        meta["stage"] = "analyzing"
        STATE.busy = f"Scoring clip {meta['id']}"
        ai, score_src, words = analyze_clip_ai(cfg, raw, item, words, dur, options=opts)
        meta["score_source"] = score_src
        meta.update({k: ai.get(k, meta.get(k)) for k in ("title", "hashtags", "mood", "score", "reason")})
        if item.get("join_title") and not meta.get("title"):
            meta["title"] = item["join_title"]
        (d / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")

        _, _, min_dur, max_dur = _clip_window(cfg, opts)
        cs = snap_point(words, 0.0, 0.0, min(3.0, dur / 3)) if words else 0.0
        ce = snap_point(words, dur, max(dur - 3.0, dur * 2 / 3), dur) if words else dur
        cs, ce = max(0.0, cs), min(dur, ce)
        if ce - cs > max_dur:
            ce = min(dur, cs + max_dur)

        # Open on the hook: trim leading throat-clearing to the hook line
        open_hook = bool(opts.get("open_on_hook"))
        want_broll = bool(opts.get("ai_broll"))
        fb = heuristic_extras(words, dur, open_hook, want_broll, title=str(meta.get("title") or ""))
        if open_hook:
            hs = ai.get("hook_start") if ai.get("hook_start") is not None else fb.get("hook_start")
            ht = str(ai.get("hook_text") or fb.get("hook_text") or meta.get("title") or "").strip()
            meta["hook_text"] = ht[:60]
            if hs is not None:
                try:
                    hs_f = float(hs)
                    if 0.4 <= hs_f < dur * 0.55 and (ce - hs_f) >= max(8.0, min(min_dur, dur * 0.5)):
                        cs = snap_point(words, hs_f, max(0.0, hs_f - 0.5), min(dur - 8.0, hs_f + 0.8)) if words else hs_f
                        meta["hook_start"] = round(cs, 2)
                except (TypeError, ValueError):
                    pass

        if ce - cs < 8:
            cs, ce = 0.0, dur

        # AI B-roll images
        broll_list = []
        if want_broll:
            raw_broll = ai.get("broll") if isinstance(ai.get("broll"), list) and ai.get("broll") else fb.get("broll", [])
            clip_len = max(1.0, ce - cs)
            for idx, b in enumerate((raw_broll or [])[:4]):
                if not isinstance(b, dict) or not b.get("keyword"):
                    continue
                kw = str(b["keyword"]).strip()[:50]
                bs = max(0.0, float(b.get("start") or 0.0) - cs)
                be = min(clip_len, max(bs + 1.2, float(b.get("end") or (bs + 2.5)) - cs))
                if bs >= clip_len - 0.3:
                    continue
                fname = f"broll_{idx + 1}.png"
                try:
                    resolve_broll_image(kw, d / fname)
                    broll_list.append({
                        "id": f"br{idx + 1}",
                        "keyword": kw,
                        "start": round(bs, 2),
                        "end": round(be, 2),
                        "image_file": fname,
                        "enabled": True,
                    })
                except Exception as e:
                    log(f"B-roll image skipped ({kw}): {str(e)[:80]}")
        meta["broll"] = broll_list
        meta["broll_rev"] = int(time.time() * 1000)

        meta["cut_start"], meta["cut_end"] = round(cs, 2), round(ce, 2)
        meta["stage"] = "rendering"
        STATE.busy = f"Cutting clip {meta['id']}"
        eff_layout = render_clip(cfg, d, words, cs, ce, meta["layout"], options=opts, broll_items=broll_list)
        meta.update({"status": "ready", "stage": "", "duration": round(ce - cs, 1), "layout": eff_layout, "error": ""})
        self.save_meta(meta)
        self._run_clips_count += 1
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
        opts = dict(meta.get("options") or {})
        opts["hook_title_card"] = bool(meta.get("hook_title_card"))
        opts["hook_text"] = meta.get("hook_text") or meta.get("title") or ""
        meta["stage"] = "rendering"
        STATE.busy = f"Cutting clip {meta['id']} again"
        eff_layout = render_clip(cfg=self.cfg, d=d, words=words, cs=job["start"], ce=job["end"],
                                 layout=job["layout"], options=opts, broll_items=meta.get("broll") or [])
        meta.update({"status": "ready", "stage": "", "cut_start": round(job["start"], 2), "cut_end": round(job["end"], 2),
                     "duration": round(job["end"] - job["start"], 1), "layout": eff_layout,
                     "voice_rev": int(time.time() * 1000), "error": ""})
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

    def _can_remake_meta(self, meta: dict) -> bool:
        d = CLIPS_DIR / meta["id"]
        if (d / "raw.mp4").exists():
            return True
        src = meta.get("source_path") or ""
        if src and Path(str(src)).exists():
            return True
        return bool(meta.get("source_url"))

    def _rebuild_item_from_meta(self, meta: dict) -> dict:
        return {
            "t": float(meta.get("t") or 0.0),
            "kinds": set(meta.get("kinds") or ["shout"]),
            "strength": float(meta.get("strength", 2.0)),
            "detail": list(meta.get("detail") or []),
            "join_title": str(meta.get("join_title") or ""),
        }

    def _ensure_raw_for_remake(self, meta: dict):
        d = CLIPS_DIR / meta["id"]
        d.mkdir(parents=True, exist_ok=True)
        raw = d / "raw.mp4"
        raw_dur = probe_duration(raw) if raw.exists() and raw.stat().st_size >= 1024 else 0.0
        if raw_dur > 0.5:
            if not meta.get("raw_dur"):
                meta["raw_dur"] = round(raw_dur, 2)
                self.save_meta(meta)
            return
        src_path = Path(str(meta.get("source_path") or ""))
        src_url = str(meta.get("source_url") or "")
        if src_path.exists():
            fs = FileSource(src_path)
        elif src_url:
            fs = RemoteStreamSource(src_url, duration=float(meta.get("source_duration") or 0.0))
        else:
            raise RuntimeError("original footage (raw.mp4) and source video are no longer available")
        STATE.busy = f"Recovering footage for clip {meta['id']}"
        segs = meta.get("join_segments") or []
        if segs:
            pairs = [(float(s["src_start"]), float(s["src_end"])) for s in segs]
            a2, b2, seg_meta = fs.extract_segments(pairs, raw)
            dur = probe_duration(raw) or sum(s["out_end"] - s["out_start"] for s in seg_meta)
            meta["raw_start"], meta["raw_dur"] = round(a2, 2), round(dur, 2)
            meta["join_segments"] = seg_meta
        else:
            opts = dict(meta.get("options") or {})
            pre_s, post_s, _, _ = _clip_window(self.cfg, opts)
            if meta.get("raw_start") is not None and meta.get("raw_dur"):
                a = float(meta["raw_start"])
                b = a + float(meta["raw_dur"])
            else:
                t = float(meta.get("t") or 0.0)
                a, b = t - pre_s, t + post_s
            a2, b2 = fs.extract(a, b, raw)
            meta["raw_start"], meta["raw_dur"] = round(a2, 2), round(b2 - a2, 2)
        if not raw.exists() or probe_duration(raw) <= 0.5:
            raise RuntimeError("could not extract raw footage from source video")
        self.save_meta(meta)

    def process_remake(self, job):
        meta = self.clips[job["id"]]
        d = CLIPS_DIR / meta["id"]
        self._ensure_raw_for_remake(meta)
        needs_full = (
            meta.get("cut_start") is None
            or meta.get("cut_end") is None
            or not (d / "words.json").exists()
            or not meta.get("score_source")
            or meta.get("title") in ("", "Making this clip...", "Remaking this clip...")
        )
        if needs_full:
            self.process_new({"type": "new", "id": meta["id"], "item": self._rebuild_item_from_meta(meta)})
        else:
            self.process_rerender({
                "type": "rerender",
                "id": meta["id"],
                "start": float(meta["cut_start"]),
                "end": float(meta["cut_end"]),
                "layout": meta.get("layout") or self.cfg.layout.style,
            })

    def remake_clip(self, cid: str):
        if self.quitting.is_set():
            raise RuntimeError("application is shutting down")
        meta = self.clips.get(cid)
        if not meta:
            raise ValueError("unknown clip")
        if meta.get("status") == "processing":
            raise ValueError("this clip is already being made")
        if not self._can_remake_meta(meta):
            raise ValueError("the original footage for this clip is no longer available")
        self.ensure_worker()
        meta["status"] = "processing"
        meta["stage"] = "queued"
        meta["error"] = ""
        if not meta.get("title") or meta.get("title") == "Making this clip...":
            meta["title"] = "Remaking this clip..."
        self.save_meta(meta)
        self.render_q.put({"type": "remake", "id": cid})
        log(f"queued clip remake: {cid}")

    def remake_all_failed(self) -> dict:
        failed = sorted(
            (m for m in self.clips.values() if m.get("status") == "error"),
            key=lambda m: m.get("created", 0),
        )
        queued, skipped = 0, 0
        for m in failed:
            try:
                self.remake_clip(m["id"])
                queued += 1
            except Exception:
                skipped += 1
        if queued == 0 and skipped > 0:
            raise ValueError("none of the failed clips have original footage left to remake")
        return {"queued": queued, "skipped": skipped}

    def rerender(self, cid, start, end, layout):
        meta = self.clips.get(cid)
        if not meta or not (CLIPS_DIR / cid / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        if not (0 <= start < end <= meta["raw_dur"] + 0.01) or end - start < 3:
            raise ValueError(f"start and end must be inside 0 and {meta['raw_dur']} seconds, at least 3 seconds apart")
        valid = ("auto", "facecam_top", "blur", "split", "crop", "longform", "vertical", "podcast", "webinar", "talking_head", "product_demo")
        if layout not in valid:
            raise ValueError("unknown layout")
        self.queue_rerender(cid, start, end, layout)

    def update_broll(self, cid: str, items: list[dict]):
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        cleaned = []
        for idx, b in enumerate(items or []):
            if not isinstance(b, dict):
                continue
            kw = str(b.get("keyword") or "").strip()[:50]
            if not kw:
                continue
            bid = str(b.get("id") or f"br{idx + 1}_{int(time.time()) % 1000}")
            fname = str(b.get("image_file") or f"{bid}.png")
            if not re.match(r"^[0-9A-Za-z_.-]+$", fname):
                fname = f"broll_{idx + 1}.png"
            target = d / fname
            if not target.exists() or b.get("regen"):
                resolve_broll_image(kw, target)
            s = max(0.0, float(b.get("start") or 0.0))
            e = max(s + 0.5, float(b.get("end") or (s + 2.5)))
            cleaned.append({
                "id": bid, "keyword": kw, "start": round(s, 2), "end": round(e, 2),
                "image_file": fname, "enabled": bool(b.get("enabled", True)),
            })
        meta["broll"] = cleaned
        meta["broll_rev"] = int(time.time() * 1000)
        self.queue_rerender(cid, meta["cut_start"], meta["cut_end"], meta["layout"])

    def upload_broll_image(self, cid: str, bid: str, data: bytes, filename: str):
        from PIL import Image
        import io
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        if not data:
            raise ValueError("empty image upload")
        fname = f"broll_custom_{re.sub(r'[^0-9A-Za-z_-]+', '', bid or 'img')}_{int(time.time()) % 10000}.png"
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        im.thumbnail((480, 480))
        im.save(d / fname, "PNG")
        broll = list(meta.get("broll") or [])
        found = False
        for b in broll:
            if b.get("id") == bid:
                b["image_file"] = fname
                b["enabled"] = True
                found = True
                break
        if not found:
            broll.append({"id": bid or f"br{len(broll) + 1}", "keyword": Path(filename).stem[:30],
                          "start": 1.0, "end": 3.5, "image_file": fname, "enabled": True})
        meta["broll"] = broll
        meta["broll_rev"] = int(time.time() * 1000)
        self.queue_rerender(cid, meta["cut_start"], meta["cut_end"], meta["layout"])

    def update_hook(self, cid: str, hook_title_card: bool, hook_text: str):
        meta = self.clips.get(cid)
        if not meta or not (CLIPS_DIR / cid / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        meta["hook_title_card"] = bool(hook_title_card)
        meta["hook_text"] = (hook_text or meta.get("title") or "").strip()[:70]
        self.queue_rerender(cid, meta["cut_start"], meta["cut_end"], meta["layout"])

    def update_join(self, cid: str, segments: list[list[float]] | None = None, undo: bool = False):
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        if undo:
            segs = meta.get("join_segments") or []
            src_path = Path(meta.get("source_path") or "")
            if segs and src_path.exists():
                s0 = float(segs[0]["src_start"])
                e0 = min(float(segs[-1]["src_end"]), s0 + 75.0)
                fs = FileSource(src_path)
                a2, b2 = fs.extract(s0, e0, d / "raw.mp4")
                meta["raw_start"], meta["raw_dur"] = round(a2, 2), round(b2 - a2, 2)
                meta["joined"] = False
                meta["join_segments"] = []
                if self.cfg.captions.enabled and has_audio(d / "raw.mp4"):
                    try:
                        words = transcribe(self.cfg, d / "raw.mp4")
                        (d / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        pass
                self.queue_rerender(cid, 0.0, meta["raw_dur"], meta["layout"])
                return
            if segs:
                s0, e0 = float(segs[0]["out_start"]), float(segs[0]["out_end"])
                meta["joined"] = False
                meta["join_segments"] = []
                self.queue_rerender(cid, s0, min(meta["raw_dur"], max(s0 + 3.0, e0)), meta["layout"])
                return
            meta["joined"] = False
            self.save_meta(meta)
            return

        if not segments or not isinstance(segments, list):
            raise ValueError("provide segments to join")
        src_path = Path(meta.get("source_path") or "")
        if not src_path.exists():
            raise ValueError("original source video is no longer available on disk to re-join segments")
        fs = FileSource(src_path)
        clean_pairs = [(float(s[0]), float(s[1])) for s in segments if isinstance(s, (list, tuple)) and len(s) >= 2]
        a2, b2, seg_meta = fs.extract_segments(clean_pairs, d / "raw.mp4")
        from .media import probe_duration
        raw_dur = probe_duration(d / "raw.mp4") or sum(s["out_end"] - s["out_start"] for s in seg_meta)
        meta["raw_start"], meta["raw_dur"] = round(a2, 2), round(raw_dur, 2)
        meta["joined"] = len(seg_meta) > 1
        meta["join_segments"] = seg_meta
        if self.cfg.captions.enabled and has_audio(d / "raw.mp4"):
            try:
                words = transcribe(self.cfg, d / "raw.mp4")
                (d / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        self.queue_rerender(cid, 0.0, meta["raw_dur"], meta["layout"])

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
        v_words = build_voiceover_words(self.cfg, d / "voice_track.wav", voice_text=text)
        if v_words:
            (d / "voice_words.json").write_text(json.dumps(v_words, ensure_ascii=False), encoding="utf-8")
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
        v_words = build_voiceover_words(self.cfg, d / "voice_track.wav", voice_text=str(meta.get("voice_text") or ""))
        if v_words:
            (d / "voice_words.json").write_text(json.dumps(v_words, ensure_ascii=False), encoding="utf-8")
        meta["voice_source"] = "mic"
        meta["voice_rev"] = int(time.time() * 1000)
        self.queue_rerender(cid, meta["cut_start"], meta["cut_end"], meta["layout"])

    def clear_voice(self, cid: str):
        meta = self.clips.get(cid)
        d = CLIPS_DIR / cid
        if not meta or not (d / "raw.mp4").exists():
            raise ValueError("the original footage for this clip has been deleted")
        (d / "voice_track.wav").unlink(missing_ok=True)
        (d / "voice_words.json").unlink(missing_ok=True)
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
