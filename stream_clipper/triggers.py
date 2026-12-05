"""Audio loudness and live/VOD chat hype triggers."""
from __future__ import annotations

import collections
import re
import statistics
import threading
import time

from .state import STATE, lamp, log, now_rel


class AudioTrigger:
    """Fires when the stream gets much louder than its own normal level, for a few seconds in a row."""

    def __init__(self, c, emit):
        self.c, self.emit = c, emit
        self.hist = collections.deque()
        self.run_ = []
        self.cool_until = -1e9

    def baseline(self):
        if len(self.hist) < self.c.min_baseline_seconds:
            return None
        return statistics.median(d for _, d in self.hist)

    def feed(self, t0: float, dbs):
        c = self.c
        for i, db in enumerate(dbs):
            t, db = t0 + i, float(db)
            base = self.baseline()
            STATE.hype.append((t, db, base))
            loud = base is not None and db >= base + c.shout_over_db and db > c.min_loud_db
            if loud:
                self.run_.append((t, db))
            else:
                self.run_ = []
                if db > c.talk_floor_db:
                    self.hist.append((t, db))
            if len(self.run_) >= c.sustain_seconds and t > self.cool_until:
                peak = max(d for _, d in self.run_)
                self.emit("shout", self.run_[0][0], (peak - base) / c.shout_over_db,
                          f"{peak - base:.0f} dB over normal volume")
                self.cool_until = t + c.cooldown_seconds
                self.run_ = []
            while self.hist and self.hist[0][0] < t - c.baseline_seconds:
                self.hist.popleft()


class ChatTrigger:
    """Counts chat messages in buckets; a bucket far above normal (or full of 'LOL/OMG/clip') is a moment."""

    def __init__(self, c, emit, t_start: float):
        self.c, self.emit = c, emit
        self.B = float(c.chat_bucket_seconds)
        self.t_start = t_start
        self.counts = collections.defaultdict(int)
        self.hype = collections.defaultdict(int)
        self.done = int(t_start // self.B) - 1
        words = sorted((w.lower() for w in c.hype_words), key=len, reverse=True)
        alpha = [re.escape(w) for w in words if re.fullmatch(r"[\w ]+", w)]
        other = [re.escape(w) for w in words if not re.fullmatch(r"[\w ]+", w)]
        parts = ([r"\b(?:%s)\b" % "|".join(alpha)] if alpha else []) + other
        self.rx = re.compile("|".join(parts)) if parts else None
        self.lock = threading.Lock()

    def msg(self, t: float, text: str):
        with self.lock:
            b = int(t // self.B)
            self.counts[b] += 1
            if self.rx and self.rx.search((text or "").lower()):
                self.hype[b] += 1

    def close_through(self, t: float):
        with self.lock:
            last = int(t // self.B) - 1
            for b in range(self.done + 1, last + 1):
                self._eval(b)
                self.done = b

    def _eval(self, b: int):
        c, B = self.c, self.B
        n = self.counts.get(b, 0)
        tb = b * B
        STATE.chat_hist.append((tb, n))
        nb = max(1, int(c.baseline_seconds // B))
        prev = [self.counts.get(k, 0) for k in range(b - nb, b)]
        normal = max(statistics.median(prev) if prev else 0, 1)
        if tb - self.t_start >= c.chat_warmup_seconds:
            at = tb + B / 2 - c.chat_delay_seconds
            if n >= c.chat_min_messages and n >= c.chat_ratio * normal:
                self.emit("chat", at, n / (c.chat_ratio * normal), f"{n} chat messages vs about {normal:.0f} normally")
            elif self.hype[b] >= c.hype_min_messages and self.hype[b] * 3 >= n:
                self.emit("hype", at, 1.0, f"{self.hype[b]} chat messages with LOL/OMG/clip")
        for k in [k for k in self.counts if k < b - nb - 5]:
            self.counts.pop(k, None)
            self.hype.pop(k, None)


def chat_live_loop(app, url: str):
    if not app.cfg.triggers.chat_enabled:
        lamp("chat", "off", "turned off in config.toml")
        return
    try:
        from chat_downloader import ChatDownloader
    except ImportError:
        lamp("chat", "warn", "chat-downloader not installed")
        log("chat reading skipped: run 'pip install chat-downloader'")
        return
    while not STATE.stop.is_set():
        try:
            lamp("chat", "warn", "connecting")
            for msg in ChatDownloader().get_chat(url):
                if STATE.stop.is_set():
                    return
                lamp("chat", "ok", "listening")
                if msg.get("message_type", "text_message") == "text_message":
                    app.chat.msg(now_rel(), msg.get("message") or "")
        except Exception as e:
            lamp("chat", "warn", "chat not available")
            log(f"chat problem: {str(e)[:120]} (retrying in 15 s)")
        for _ in range(15):
            if STATE.stop.is_set():
                return
            time.sleep(1)


def chat_vod_times(url: str) -> list[tuple[float, str]]:
    from chat_downloader import ChatDownloader
    out = []
    for msg in ChatDownloader().get_chat(url):
        t = msg.get("time_in_seconds")
        if t is not None and t >= 0 and msg.get("message_type", "text_message") == "text_message":
            out.append((float(t), msg.get("message") or ""))
            if len(out) % 2000 == 0:
                lamp("chat", "warn", f"read {len(out)} messages")
    return sorted(out)


def chat_ticker(app):
    while not STATE.stop.is_set():
        if app.chat:
            app.chat.close_through(now_rel())
        time.sleep(1)
