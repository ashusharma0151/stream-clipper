"""Whisper transcription, Gemini analysis, Ollama local fallback, and Hinglish cleanup."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .hinglish import has_devanagari, transliterate_to_hinglish
from .media import FFMPEG, audio_chunks, run
from .state import lamp, log

_WHISPER = None


def whisper_language(cfg):
    lang = cfg.stream.language.lower()
    if lang == "hinglish":
        have_ai = cfg.ai.enabled and (bool(os.environ.get("GEMINI_API_KEY")) or cfg.ai.local_enabled)
        return "hi" if have_ai else "en"
    return {"hindi": "hi", "english": "en"}.get(lang, lang)


def get_whisper(cfg):
    global _WHISPER
    if _WHISPER is None:
        from faster_whisper import WhisperModel
        device, ctype = "cpu", "int8"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                device, ctype = "cuda", "float16"
        except Exception:
            pass
        size = cfg.whisper.model
        if size == "auto":
            size = "large-v3" if device == "cuda" else "small"
        lamp("whisper", "warn", f"loading {size} on {device}")
        log(f"loading the speech model ({size} on {device}), first time downloads it")
        _WHISPER = WhisperModel(size, device=device, compute_type=ctype)
        lamp("whisper", "ok", f"{size} on {device}")
    return _WHISPER


def transcribe(cfg, media: Path) -> list[dict]:
    model = get_whisper(cfg)
    pcm = np.frombuffer(b"".join(audio_chunks(media)), dtype=np.float32)
    if pcm.size == 0:
        return []
    segs, _ = model.transcribe(pcm, word_timestamps=True, language=whisper_language(cfg),
                               initial_prompt=cfg.whisper.prompt or None, vad_filter=True, beam_size=5)
    words = []
    for s in segs:
        for w in (s.words or []):
            t = w.word.strip()
            if t:
                words.append({"start": float(w.start), "end": float(w.end), "text": t})
    return words


def ai_prompt(cfg, item, words, dur, audio: bool = True) -> str:
    lang = {"hinglish": "Hinglish (Hindi written in Roman/English letters)", "hindi": "Hindi (Devanagari script)",
            "english": "English"}.get(cfg.stream.language.lower(), cfg.stream.language)
    numbered = "\n".join(f"{i}: {w['text']}" for i, w in enumerate(words)) or "(no speech was recognised)"
    return f"""You are the editor of a YouTube Shorts gaming channel.
The game is {cfg.stream.game}. Always use exactly this name in titles. Never guess the game from the sound.
Channel style: {cfg.stream.style_hint}
{'You hear' if audio else 'You cannot hear the audio. You only get the transcript of'} a {dur:.0f}-second clip from a live stream. It was picked because of: {', '.join(sorted(item['kinds']))} ({'; '.join(item.get('detail', []))}).

Do these jobs:
1. score: integer 1-10 answering "will this work as a YouTube Short today?". Plain driving, a small shout, or chat just saying something is 1-4. A clear funny, shocking or skillful moment with build-up and a reaction is 7-10.
2. title: at most 70 characters, written in {lang}, includes the game name.
3. hashtags: 3 to 5 words without the # sign.
4. mood: one of funny, hype, fail, shock, wholesome, skill, other.
5. reason: one short sentence on why you gave that score.
6. words: for EVERY numbered word below return {{"i": its number, "text": the word written in {lang}, "speaker": "me" | "friend" | "game"}}.
   Same count, same order. {'"me" is the streamer, "friend" is another real person, "game" is a character, NPC or radio inside the game.' if audio else 'Use "me" for every word.'}

Speech recognition output (it can contain mistakes):
{numbered}

Reply with a single JSON object filling every field (do not leave title, hashtags, mood, reason, or words empty), with keys: score (1-10 integer), title (string), hashtags (3-5 strings), mood (string), reason (short sentence), words (array of {{"i": index, "text": word, "speaker": "me"|"friend"|"game"}})."""


def parse_ai_json(text: str) -> dict:
    txt = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    out = json.loads(txt)
    if "score" in out:
        out["score"] = max(1, min(10, int(round(float(out.get("score", 5))))))
    return out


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


def ollama_chat_json(cfg, prompt: str) -> dict:
    import urllib.request
    ensure_ollama(cfg)
    payload = {"model": cfg.ai.local_model, "stream": False, "format": "json", "options": {"temperature": 0.4},
               "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(cfg.ai.local_url.rstrip("/") + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=cfg.ai.local_timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    return parse_ai_json(body["message"]["content"])


def _normalize_hinglish(cfg, out: dict):
    if cfg.stream.language.lower() == "hinglish" and has_devanagari(out.get("title", "")):
        out["title"] = transliterate_to_hinglish(out["title"])
    return out


def local_analyze(cfg, item, words, dur) -> dict:
    out = ollama_chat_json(cfg, ai_prompt(cfg, item, words, dur, audio=False))
    out["score"] = max(1, min(10, int(round(float(out.get("score", 5))))))
    return _normalize_hinglish(cfg, out)


def gemini_analyze(cfg, media: Path, item, words, dur) -> dict:
    from google import genai
    from google.genai import types
    wav = media.with_suffix(".wav")
    run([FFMPEG, "-y", "-v", "error", "-i", media, "-vn", "-ac", "1", "-ar", "16000", wav])
    data = wav.read_bytes()
    wav.unlink(missing_ok=True)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last = None
    for attempt in range(cfg.ai.retries + 1):
        try:
            r = client.models.generate_content(
                model=cfg.ai.model,
                contents=[types.Part.from_bytes(data=data, mime_type="audio/wav"), ai_prompt(cfg, item, words, dur)],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3))
            return _normalize_hinglish(cfg, parse_ai_json(r.text))
        except Exception as e:
            last = e
            if attempt < cfg.ai.retries:
                wait = 5 * (attempt + 1) ** 2
                log(f"Gemini is busy ({str(e)[:90]}), trying again in {wait}s")
                time.sleep(wait)
    raise RuntimeError(str(last))


def heuristic(cfg, item) -> dict:
    kinds = item["kinds"]
    score = 7 if "manual" in kinds else 3 + 2 * (len(kinds) - 1) + min(2, max(0, item["strength"] - 1)) + 1
    g = cfg.stream.game
    title = (f"{g}: chat went crazy" if "chat" in kinds else f"{g}: huge reaction" if "shout" in kinds
             else f"{g}: wild moment")
    return {"score": max(1, min(10, int(round(score)))), "title": title, "hashtags": [g.replace(" ", ""), "shorts", "gaming"],
            "mood": "other", "reason": "Built-in score from the triggers (add a Gemini key or Ollama for a real rating)."}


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
