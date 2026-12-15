"""Focus brief: decide WHAT counts as a moment (your words, or the built-in story categories),
instead of clipping every loud spot. Also listens to live audio so live mode can read the story."""
from __future__ import annotations

import collections
import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .hinglish import has_devanagari, transliterate_to_hinglish
from .moments import (
    _COMPILED_RULES,
    _LAUGH_MARKER_RX,
    _SCREAM_MARKER_RX,
    CANONICAL_CATEGORIES,
    _norm_text,
    _panic_repeat_score,
)
from .state import STATE, lamp, log

# Words in a brief that point at one of the built-in categories
_HINTS = {
    "getting_caught": r"caught|police|cops?|arrest\w*|busted|jail|guards?|security|chase\w*|wanted|pakd\w*|पकड़|पुलिस|जेल",
    "mission_fail": r"fail\w*|mission\w*|wasted|impound\w*|stolen|फेल|मिशन",
    "accident": r"crash\w*|accident\w*|wreck\w*|flip\w*|collision|collid\w*|fall|fell|falling|टक्कर|पलट",
    "fight_action": r"fight\w*|shoot\w*|gun\w*|headshot\w*|kill\w*|action|attack\w*|shootout|gang|battle|गोली",
    "funny": r"funn\w*|laugh\w*|hilarious|jokes?|comed\w*|roast\w*|lol|lmao|मज़ाक|मजाक|हंसी",
    "panic": r"panic\w*|scream\w*|shout\w*|reaction\w*|freak\w*|scared|fear\w*|चीख|बचाओ",
}
_HINT_RX = {k: re.compile(r"(?<![A-Za-z])(?:%s)" % v, re.I | re.U) for k, v in _HINTS.items()}
_NEG_RX = re.compile(r"\b(?:ignore|skip|avoid|exclude|except|never clip|don'?t clip|do not clip|not interested in)\b[:\s-]*", re.I)
_GENERIC = {
    "moment", "moments", "clip", "clips", "part", "parts", "scene", "scenes", "when", "where", "the", "and", "with",
    "for", "that", "this", "get", "gets", "got", "getting", "please", "want", "only", "find", "pick", "show", "any",
    "all", "from", "into", "have", "has", "his", "her", "while", "after", "before", "stuff", "things", "some", "my",
    "mine", "are", "was", "were", "you", "your", "can", "will", "like", "bit", "bits", "time", "times",
}
_WORD = re.compile(r"[A-Za-z0-9\u0900-\u097F']+")


def _content_words(phrase: str) -> list[str]:
    return [w for w in _WORD.findall(phrase.lower()) if len(w) >= 3 and w not in _GENERIC]


def _word_rx(w: str) -> re.Pattern:
    if not w.isascii():
        return re.compile(re.escape(w), re.U)
    if len(w) >= 5:
        return re.compile(r"\b" + re.escape(w) + r"\w*", re.I)
    return re.compile(r"\b" + re.escape(w) + r"\b", re.I)


@dataclass
class _Kw:
    phrase: str
    words: list
    rxs: list
    weight: float


@dataclass
class FocusBrief:
    text: str = ""
    categories: set = field(default_factory=lambda: set(CANONICAL_CATEGORIES) - {"focus"})
    keywords: list = field(default_factory=list)
    ignore: list = field(default_factory=list)
    mode: str = "strict"           # strict | boost | off
    shout_alone: bool = False
    min_score: float = 2.5
    from_brief: bool = False       # True when the user typed something
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def strict(self) -> bool:
        return self.mode == "strict"

    @property
    def gates_signals(self) -> bool:
        """True when loud/chat spikes alone may NOT create a clip."""
        return self.mode == "strict" and not self.shout_alone

    def describe(self) -> str:
        if self.text:
            return self.text if len(self.text) <= 60 else self.text[:57] + "..."
        return "the built-in story moments (caught, fail, crash, fight, funny, panic)"

    def add_phrase(self, phrase: str, weight: float):
        words = _content_words(phrase)
        if not words:
            return
        with self.lock:
            if any(k.phrase == phrase.lower() for k in self.keywords):
                return
            self.keywords.append(_Kw(phrase.lower(), words, [_word_rx(w) for w in words], weight))

    def _variants(self, text: str) -> list[str]:
        norm = _norm_text(text)
        out = [norm]
        if has_devanagari(norm):
            try:
                out.append(transliterate_to_hinglish(norm))
            except Exception:
                pass
        return out

    def is_ignored(self, text: str) -> bool:
        if not self.ignore:
            return False
        return any(rx.search(v) for v in self._variants(text) for rx in self.ignore)

    def custom_hits(self, text: str) -> tuple[float, list[str]]:
        with self.lock:
            kws = list(self.keywords)
        if not kws or not text:
            return 0.0, []
        variants = self._variants(text)
        pts, terms = 0.0, []
        for k in kws:
            if any(all(rx.search(v) for rx in k.rxs) for v in variants):
                pts += k.weight
                terms.append(k.phrase)
        return min(6.0, pts), terms

    def cue_mentions_custom(self, text: str) -> bool:
        with self.lock:
            kws = list(self.keywords)
        variants = self._variants(text)
        return any(rx.search(v) for k in kws for rx in k.rxs for v in variants)

    def score_text(self, text: str) -> tuple[float, list[str]]:
        """Score a stretch of speech against what the user wants. Returns (score, matched terms)."""
        if not text or self.is_ignored(text):
            return 0.0, []
        variants = self._variants(text)
        cat_scores: dict[str, float] = {}
        terms: list[str] = []
        for cat, rx, w in _COMPILED_RULES:
            if cat not in self.categories:
                continue
            best = 0
            for v in variants:
                ms = rx.findall(v)
                if len(ms) > best:
                    best = len(ms)
                    m = rx.search(v)
                    if m and m.group(0).strip() and m.group(0).strip() not in terms:
                        terms.append(m.group(0).strip())
            if best:
                cat_scores[cat] = cat_scores.get(cat, 0.0) + w * min(2.0, 0.8 + 0.35 * best)
        norm = variants[0]
        if "funny" in self.categories:
            cat_scores["funny"] = cat_scores.get("funny", 0.0) + min(4.0, len(_LAUGH_MARKER_RX.findall(norm)) * 1.4)
        if "panic" in self.categories:
            cat_scores["panic"] = cat_scores.get("panic", 0.0) + min(4.0, len(_SCREAM_MARKER_RX.findall(norm)) * 1.3)
            rep, _ = _panic_repeat_score(norm)
            cat_scores["panic"] += rep * 0.7
        cat_sum = sum(sorted(cat_scores.values(), reverse=True)[:2])
        cpts, cterms = self.custom_hits(text)
        return cat_sum + cpts, terms[:5] + cterms


def parse_brief(text: str, mode: str = "strict", shout_alone: bool = False, min_score: float = 2.5) -> FocusBrief:
    """Turn 'police chases, car crashes, funny reactions; ignore menus' into rules."""
    text = re.sub(r"\s+", " ", (text or "")).strip()
    brief = FocusBrief(text=text, mode=mode, shout_alone=shout_alone, min_score=min_score)
    if not text:
        return brief
    m = _NEG_RX.search(text)
    pos, neg = (text[:m.start()], text[m.end():]) if m else (text, "")
    cats: set[str] = set()
    for raw in re.split(r"[\n;,|]|\s+and\s+|\s+or\s+", pos):
        phrase = raw.strip(" .:-")
        if not phrase:
            continue
        words = _content_words(phrase)
        hit_cats = {c for c, rx in _HINT_RX.items() if rx.search(phrase)}
        cats |= hit_cats
        if not words:
            continue
        all_hint = all(any(rx.fullmatch(w) for rx in _HINT_RX.values()) for w in words)
        if len(words) >= 2 or not all_hint:
            brief.add_phrase(phrase, 3.2 if len(words) >= 2 else 3.0)
    for raw in re.split(r"[\n;,|]|\s+and\s+|\s+or\s+", neg):
        w = _content_words(raw)
        if w:
            brief.ignore.append(re.compile(r"\b" + r"\b.*\b".join(re.escape(x) for x in w) + r"\b", re.I | re.S))
    if brief.keywords or cats:
        brief.from_brief = True
        brief.categories = cats  # only the categories the user asked for
    return brief


def resolve_brief(cfg, opts: dict | None) -> FocusBrief:
    """Job/CLI option 'focus' wins over [focus] brief in config.toml."""
    fc = getattr(cfg, "focus", None)
    mode = str(getattr(fc, "mode", "strict") or "strict").lower()
    if mode not in ("strict", "boost", "off"):
        mode = "strict"
    text = str((opts or {}).get("focus") or getattr(fc, "brief", "") or "").strip()
    return parse_brief(
        text, mode=mode,
        shout_alone=bool(getattr(fc, "shout_alone", False)),
        min_score=float(getattr(fc, "min_match_score", 2.5) or 2.5),
    )


def expand_brief_async(cfg, brief: FocusBrief):
    """Ask the AI (if one is set up) for words people would SAY in such a moment. Best-effort, background."""
    if not brief.from_brief or not getattr(cfg.ai, "enabled", False):
        return

    def _run():
        try:
            from .ai import _call_ai_text_for_list
            prompt = (
                f'A streamer wants to auto-clip these moments from a {cfg.stream.game} livestream: "{brief.text}".\n'
                f"Speech is {cfg.stream.language} (Hindi written in Roman letters, plus English). "
                "List 12 to 24 short words or phrases the streamer or friends would actually SAY during such a moment "
                "(Hinglish spellings and English). Single words preferred. Return ONLY a JSON list of strings."
            )
            txt, src = _call_ai_text_for_list(cfg, prompt, temperature=0.3)
            m = re.search(r"\[.*\]", txt, flags=re.S)
            data = json.loads(m.group(0)) if m else json.loads(txt)
            if isinstance(data, dict):
                data = next((v for v in data.values() if isinstance(v, list)), [])
            added = 0
            for t in data[:24]:
                if isinstance(t, str) and 2 < len(t) < 40:
                    brief.add_phrase(t, 2.0)
                    added += 1
            if added:
                log(f"AI added {added} related words to your brief ({src})")
        except Exception as e:
            log(f"could not expand your brief with AI (still using your own words): {str(e)[:100]}")

    threading.Thread(target=_run, daemon=True, name="brief-expand").start()


# ----------------------------------------------------------------------------- speech to text (segment level)

def _whisper_segments(cfg, pcm: np.ndarray, offset: float = 0.0) -> list[dict]:
    from . import ai
    for attempt in range(2):
        force_cpu = attempt == 1
        with ai._WHISPER_LOCK:
            try:
                model = ai.get_whisper(cfg, force_cpu=force_cpu)
                segs, _ = model.transcribe(
                    pcm, language=ai.whisper_language(cfg), initial_prompt=ai.whisper_initial_prompt(cfg),
                    vad_filter=True, beam_size=1, condition_on_previous_text=False,
                )
                out = []
                for s in segs:
                    txt = (s.text or "").replace("\ufffd", "").strip()
                    if not txt or (float(getattr(s, "no_speech_prob", 0) or 0) > 0.85
                                   and float(getattr(s, "avg_logprob", 0) or 0) < -1.1):
                        continue
                    out.append({"start": offset + float(s.start), "end": offset + float(s.end), "text": txt})
                return out
            except Exception as e:
                low = str(e).lower()
                if attempt == 0 and any(k in low for k in ("cublas", "cudnn", "cuda", "out of memory", "library")):
                    ai._CUDA_DISABLED = True
                    ai._WHISPER = None
                    log(f"CUDA speech recognition failed ({str(e)[:80]}), switching to CPU")
                    continue
                raise
    return []


def transcribe_cues(cfg, media_path, offset: float = 0.0) -> list[dict]:
    from .media import audio_chunks
    pcm = np.frombuffer(b"".join(audio_chunks(media_path)), dtype=np.float32)
    return _whisper_segments(cfg, pcm, offset) if pcm.size else []


def vod_cues_from_whisper(cfg, path, duration: float, max_minutes: float = 240.0) -> list[dict]:
    """No subtitles? Transcribe the whole video in 5-minute blocks (slow on CPU) so the brief can be matched."""
    from .media import audio_chunks
    if duration and duration / 60.0 > max_minutes:
        log(f"video is {duration / 60:.0f} min, longer than focus.vod_transcribe_max_minutes ({max_minutes:.0f}); skipping transcription")
        return []
    cues: list[dict] = []
    t = 0.0
    for chunk in audio_chunks(path, chunk_s=300):
        if STATE.stop.is_set():
            break
        pcm = np.frombuffer(chunk[: len(chunk) // 4 * 4], dtype=np.float32)
        if pcm.size:
            STATE.busy = f"Listening to the video for your brief ({int(100 * t / duration) if duration else 0}%)..."
            cues.extend(_whisper_segments(cfg, pcm, t))
        t += 300.0
    return cues


# ----------------------------------------------------------------------------- live trigger

class LiveFocusTrigger:
    """Listens to each 10 s piece of the live recording, keeps a rolling transcript and fires a moment
    when the last ~40 s match the brief."""

    def __init__(self, app, brief: FocusBrief, window_s: float = 40.0, cooldown_s: float = 45.0, transcriber=None):
        self.app, self.brief = app, brief
        self.window_s, self.cooldown_s = window_s, cooldown_s
        self.transcriber = transcriber or (lambda seg: transcribe_cues(app.cfg, seg.path, seg.gs))
        self.q: queue.Queue = queue.Queue(maxsize=4)
        self.cues: collections.deque = collections.deque()
        self.cool_until = -1e9
        self.dropped = 0
        self.failed = False
        self.thread = threading.Thread(target=self._loop, daemon=True, name="focus-live")

    def start(self):
        lamp("focus", "warn", "starting")
        self.thread.start()

    def feed(self, seg):
        try:
            self.q.put_nowait(seg)
        except queue.Full:
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.q.put_nowait(seg)
            self.dropped += 1
            if self.dropped in (1, 10, 50):
                log("speech model cannot keep up with the live stream, skipping some audio (try a smaller whisper model)")

    def _loop(self):
        while not STATE.stop.is_set() or not self.q.empty():
            try:
                seg = self.q.get(timeout=1)
            except queue.Empty:
                continue
            try:
                cues = self.transcriber(seg)
                lamp("focus", "ok", f"listening for: {self.brief.describe()[:40]}")
            except Exception as e:
                if not self.failed:
                    self.failed = True
                    lamp("focus", "bad", "speech model failed")
                    log(f"live speech reading failed ({str(e)[:120]}).")
                    self.app.focus_unavailable(str(e)[:80])
                continue
            self.add_cues(cues, seg.ge)

    def add_cues(self, cues: list[dict], now_t: float):
        for c in cues:
            self.cues.append(c)
        while self.cues and self.cues[0]["end"] < now_t - 120:
            self.cues.popleft()
        self.evaluate(now_t)

    def evaluate(self, now_t: float):
        if now_t < self.cool_until:
            return
        win = [c for c in self.cues if c["end"] >= now_t - self.window_s]
        if not win:
            return
        score, terms = self.brief.score_text(" ".join(c["text"] for c in win))
        if score < self.brief.min_score:
            return
        # the moment = the cue that matches best by itself (fallback: last cue)
        best = max(win, key=lambda c: (self.brief.score_text(c["text"])[0], c["start"]))
        detail = "heard: " + (", ".join(terms[:4]) or best["text"][:40])
        self.cool_until = now_t + self.cooldown_s
        self.app.add_focus_moment(float(best["start"]), score / max(self.brief.min_score, 0.1), detail)
