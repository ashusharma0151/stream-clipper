"""Commentary drafting, edge-tts synthesis, mic upload normalization, and non-cutting audio ducking."""
from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path

from .ai import ai_text_json, ollama_chat_json, parse_ai_json
from .credentials import get_api_key
from .hinglish import transliterate_to_hinglish
from .media import FFMPEG, has_audio, probe_duration, run
from .state import log


def draft_commentary(cfg, meta: dict, words: list[dict], raw: Path | None = None) -> str:
    """Draft 1-2 short spoken commentary sentences for the user to edit before voicing."""
    lang = {"hinglish": "Hinglish (Hindi written in Roman/English letters)", "hindi": "Hindi (Devanagari script)",
            "english": "English"}.get(cfg.stream.language.lower(), cfg.stream.language)
    transcript = " ".join(w.get("text", "") for w in words).strip() or "(no speech recognised)"
    reason = meta.get("reason") or ""
    if "Built-in score from the triggers" in reason:
        reason = ", ".join(meta.get("kinds") or [])
    prompt = f"""You are helping a creator write a short spoken commentary line to add over a {cfg.stream.game} YouTube Short.
Clip title: {meta.get('title') or cfg.stream.game}
Context: {reason or ', '.join(meta.get('kinds') or [])}
Transcript: {transcript[:600]}

Write 1 or 2 punchy spoken sentences (12-28 words total) in {lang} reacting to this moment with humor, hype, or an observation.
Do NOT repeat the transcript word-for-word, and do NOT include hashtags, emojis, or technical details like dB numbers — write only natural spoken words.
Reply with JSON only: {{"text": "your commentary line here"}}"""

    provider = (getattr(cfg.ai, "provider", "gemini") or "gemini").strip().lower()
    gem_key = get_api_key("gemini")
    if cfg.ai.enabled and provider == "gemini" and gem_key:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=gem_key)
            parts = [prompt]
            if raw and raw.exists() and has_audio(raw):
                wav = raw.with_suffix(".draft.wav")
                try:
                    run([FFMPEG, "-y", "-v", "error", "-i", raw, "-vn", "-ac", "1", "-ar", "16000", wav])
                    parts = [types.Part.from_bytes(data=wav.read_bytes(), mime_type="audio/wav"), prompt]
                finally:
                    wav.unlink(missing_ok=True)
            r = client.models.generate_content(
                model=cfg.ai.model, contents=parts,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.7))
            txt = str(parse_ai_json(r.text).get("text") or "").strip()
            if txt:
                return transliterate_to_hinglish(txt) if cfg.stream.language.lower() == "hinglish" else txt
        except Exception as e:
            log(f"Gemini commentary draft failed, trying fallback: {str(e)[:120]}")

    try:
        res, _ = ai_text_json(cfg, prompt, temperature=0.7)
        txt = str(res.get("text") or "").strip()
        if txt:
            return transliterate_to_hinglish(txt) if cfg.stream.language.lower() == "hinglish" else txt
    except Exception as e:
        log(f"commentary draft fallback failed: {str(e)[:120]}")

    if cfg.stream.language.lower() in ("hinglish", "hindi"):
        return f"Bhai {cfg.stream.game} mein ye scene dekho, bilkul out of control ho gaya!"
    return f"Wait for what happens next in {cfg.stream.game} — total chaos!"


def synth_voiceover(text: str, voice: str, out_wav: Path):
    """Synthesize spoken commentary with edge-tts and convert to 44.1kHz stereo WAV."""
    import edge_tts
    tmp_mp3 = out_wav.with_suffix(".tmp.mp3")
    try:
        asyncio.run(edge_tts.Communicate(text, voice).save(str(tmp_mp3)))
        run([FFMPEG, "-y", "-v", "error", "-i", tmp_mp3, "-ar", "44100", "-ac", "2", out_wav])
    except Exception as e:
        raise RuntimeError(f"Could not generate AI voice (check your internet connection): {str(e)[:160]}")
    finally:
        tmp_mp3.unlink(missing_ok=True)


def save_mic_voiceover(audio_b64: str, mime: str, out_wav: Path):
    """Decode browser-recorded audio and normalize it to 44.1kHz stereo WAV."""
    ext = ".ogg" if "ogg" in mime else ".wav" if "wav" in mime else ".mp4" if "mp4" in mime else ".webm"
    tmp_raw = out_wav.with_suffix(f".mic{ext}")
    try:
        raw_bytes = base64.b64decode(audio_b64)
        if len(raw_bytes) < 256:
            raise ValueError("recording was empty")
        tmp_raw.write_bytes(raw_bytes)
        run([FFMPEG, "-y", "-v", "error", "-i", tmp_raw, "-ar", "44100", "-ac", "2", out_wav])
        if probe_duration(out_wav) < 0.25:
            out_wav.unlink(missing_ok=True)
            raise ValueError("recording was too short")
    finally:
        tmp_raw.unlink(missing_ok=True)


def build_voiceover_words(cfg, voice_wav: Path, voice_text: str = "") -> list[dict]:
    """Build caption word timings aligned to the commentary voiceover audio (relative to voice_wav start + delay)."""
    if not voice_wav.exists():
        return []
    delay = max(0.0, float(getattr(getattr(cfg, "voice", None), "delay_seconds", 0.4) or 0.0))
    words: list[dict] = []
    try:
        from .ai import transcribe
        words = transcribe(cfg, voice_wav)
    except Exception:
        words = []
    if words:
        return [
            {
                "start": round(delay + float(w["start"]), 3),
                "end": round(delay + max(float(w["start"]) + 0.08, float(w["end"])), 3),
                "text": str(w["text"]),
                "speaker": "me",
            }
            for w in words
            if str(w.get("text") or "").strip()
        ]
    tokens = [t.strip() for t in (voice_text or "").split() if t.strip()]
    if not tokens:
        return []
    dur = max(0.6, probe_duration(voice_wav) or (len(tokens) * 0.32))
    step = dur / len(tokens)
    return [
        {
            "start": round(delay + i * step, 3),
            "end": round(delay + (i + 1) * step, 3),
            "text": tok,
            "speaker": "me",
        }
        for i, tok in enumerate(tokens)
    ]


def build_voice_audio_filter(cfg, raw_has_audio: bool, dur_s: float) -> str:
    """Build filter_complex audio segment that keeps full-duration game audio audible under voiceover."""
    delay_ms = max(0, int(round(cfg.voice.delay_seconds * 1000)))
    if raw_has_audio:
        return (
            f";[0:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100,aformat=channel_layouts=stereo[ga];"
            f"[1:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100,aformat=channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},apad=whole_dur={dur_s:.3f},asplit=2[vsc][vmix];"
            f"[ga][vsc]sidechaincompress=threshold=0.025:ratio=3.5:attack=60:release=350[ducked];"
            f"[ducked][vmix]amix=inputs=2:duration=first:normalize=0[aout]"
        )
    return (
        f";[1:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100,aformat=channel_layouts=stereo,"
        f"adelay={delay_ms}|{delay_ms},apad=whole_dur={dur_s:.3f}[aout]"
    )
