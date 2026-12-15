"""Shared runtime state, lamps, and logging."""
from __future__ import annotations

import collections
import threading
import time

from .config import DATA

T0 = time.time()
SR = 16000


class State:
    def __init__(self):
        self.lock = threading.RLock()
        self.lamps = {k: ("off", "not started") for k in ("recorder", "audio", "chat", "focus", "whisper", "ai", "youtube")}
        self.log = collections.deque(maxlen=80)
        self.hype = collections.deque(maxlen=3600)
        self.chat_hist = collections.deque(maxlen=400)
        self.marks = collections.deque(maxlen=300)
        self.stop = threading.Event()
        self.t0 = time.time()
        self.rec_end = 0.0
        self.busy = ""
        self.mode = "idle"
        self.source = ""
        self.stop_recorder_done = False

    def reset_run(self, mode: str, source: str):
        with self.lock:
            self.stop.clear()
            self.t0 = time.time()
            self.rec_end = 0.0
            self.stop_recorder_done = False
            self.busy = ""
            self.mode = mode
            self.source = source
            self.hype.clear()
            self.chat_hist.clear()
            self.marks.clear()
            for k in ("recorder", "audio", "chat", "focus"):
                self.lamps[k] = ("off", "not started")


STATE = State()


def log(msg: str):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    STATE.log.append(line)
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        with open(DATA / "clipper.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def lamp(name: str, state: str, text: str = ""):
    STATE.lamps[name] = (state, text)


def now_rel() -> float:
    return time.time() - STATE.t0
