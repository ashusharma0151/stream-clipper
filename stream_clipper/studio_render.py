"""FFmpeg detection, video probing, speed-fitted TTS voiceover mixing, preview & MP4 export."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

from .subtitles_ass import build_ass

FFMPEG_INSTALL_HELP = (
    "FFmpeg was not found on your system PATH.\n"
    "Install it on Windows by opening PowerShell and running:\n"
    "  winget install Gyan.FFmpeg\n"
    "Then close and reopen your terminal / app."
)


def detect_ffmpeg() -> tuple[str | None, str | None, str | None]:
    """Return (ffmpeg_path, ffprobe_path, error_message)."""
    ff = shutil.which("ffmpeg")
    fp = shutil.which("ffprobe")
    if not ff:
        return None, None, FFMPEG_INSTALL_HELP
    return ff, fp or "ffprobe", None


def _run(cmd: list) -> subprocess.CompletedProcess:
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip()[-700:] or f"{cmd[0]} exited with code {p.returncode}")
    return p


def probe_video(video_path: Path) -> dict:
    """Inspect resolution, duration, FPS, and audio presence using ffprobe."""
    ff, fp, err = detect_ffmpeg()
    if err:
        raise RuntimeError(err)
    p = subprocess.run(
        [fp, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
         "-of", "json", str(video_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if p.returncode != 0:
        raise RuntimeError(f"Unsupported or unreadable video file: {p.stderr.strip()[-300:]}")
    import json
    info = json.loads(p.stdout or "{}")
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not v_stream:
        raise RuntimeError("No video stream found in this file.")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    fps_raw = str(v_stream.get("r_frame_rate") or "30/1")
    try:
        num, den = fps_raw.split("/")
        fps = round(float(num) / max(1.0, float(den)), 3)
    except Exception:
        fps = 30.0
    return {
        "width": int(v_stream.get("width") or 1080),
        "height": int(v_stream.get("height") or 1920),
        "duration": dur,
        "fps": fps,
        "has_audio": a_stream is not None,
    }


def _probe_audio_duration(path: Path, fp: str) -> float:
    p = subprocess.run(
        [fp, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        return float(p.stdout.strip())
    except ValueError:
        return 0.0


def _atempo_chain(speed: float) -> str:
    """Build chained FFmpeg atempo filters (each stage supports 0.5..2.0)."""
    stages = []
    s = max(0.5, min(4.0, speed))
    while s > 2.0:
        stages.append("atempo=2.0")
        s /= 2.0
    stages.append(f"atempo={s:.3f}")
    return ",".join(stages)


def _synth_line_tts(text: str, voice: str, engine: str, out_raw: Path):
    if engine == "offline":
        ps_text = text.replace("'", "''")
        ps_out = str(out_raw).replace("'", "''")
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{ps_out}'); $s.Speak('{ps_text}'); $s.Dispose()"
        )
        _run(["powershell", "-NoProfile", "-Command", ps])
        return
    import edge_tts
    asyncio.run(edge_tts.Communicate(text, voice).save(str(out_raw)))


def _synth_with_fallback(text: str, voice: str, engine: str, work_dir: Path, idx: int, fp: str) -> tuple[Path, float]:
    """Synthesize a line using the chosen TTS engine (with offline fallback) and measure duration."""
    ext = ".wav" if engine == "offline" else ".mp3"
    raw_tts = work_dir / f"tts_raw_{idx}{ext}"
    try:
        _synth_line_tts(text, voice, engine, raw_tts)
    except Exception as e:
        if engine == "edge-tts":
            raw_tts = work_dir / f"tts_raw_{idx}.wav"
            try:
                _synth_line_tts(text, voice, "offline", raw_tts)
            except Exception:
                raise RuntimeError(f"TTS failed on line {idx + 1} (check internet or try Offline TTS): {e}")
        else:
            raise RuntimeError(f"Offline TTS failed on line {idx + 1}: {e}")
    return raw_tts, _probe_audio_duration(raw_tts, fp)


def auto_adjust_timings(
    rows: list[dict],
    work_dir: Path,
    voice: str = "en-IN-PrabhatNeural",
    engine: str = "edge-tts",
    video_duration: float | None = None,
    gap: float = 0.15,
) -> tuple[list[dict], int]:
    """Measure each line's 1.0x TTS duration and expand/shift [start, end] slots so none rush or overlap."""
    _, fp, err = detect_ffmpeg()
    if err:
        raise RuntimeError(err)
    work_dir.mkdir(parents=True, exist_ok=True)
    updated: list[dict] = []
    changed = 0
    prev_end = 0.0

    for idx, row in enumerate(rows):
        text = str(row.get("text") or "").strip()
        orig_s = max(0.0, float(row.get("start", 0.0)))
        orig_e = max(orig_s + 0.3, float(row.get("end", orig_s + 2.0)))
        start = round(max(orig_s, prev_end + (gap if idx > 0 else 0.0)), 2)

        if text:
            _, tts_dur = _synth_with_fallback(text, voice, engine, work_dir, idx, fp)
            needed = max(0.5, tts_dur + 0.15)
        else:
            needed = orig_e - orig_s

        slot = max(orig_e - orig_s, needed)
        end = round(start + slot, 2)
        if video_duration and video_duration > 0:
            if start >= video_duration:
                start = round(max(0.0, video_duration - 0.5), 2)
            end = round(min(video_duration, max(start + 0.3, end)), 2)
        if abs(start - orig_s) > 0.02 or abs(end - orig_e) > 0.02:
            changed += 1
        updated.append({"start": start, "end": end, "text": text})
        prev_end = end

    return updated, changed


def _rewrite_shorter_line(text: str, target_words: int, cfg) -> str:
    """Use Gemini or local Ollama (qwen2.5:3b) to tighten a line to <= target_words."""
    import os
    from .ai import ollama_chat_json, parse_ai_json
    from .hinglish import has_devanagari, transliterate_to_hinglish

    lang = getattr(cfg.stream, "language", "hinglish")
    prompt = (
        f"Shorten this video voiceover line to at most {target_words} words so it can be spoken naturally inside a tight time slot. "
        f"Keep the exact meaning, punchy tone, and language/script ({lang}). Return JSON only: {{\"text\": \"shortened line\"}}\n\n"
        f"Line: {text}"
    )
    if cfg.ai.enabled and os.environ.get("GEMINI_API_KEY"):
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            r = client.models.generate_content(
                model=cfg.ai.model, contents=[prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3),
            )
            out = str(parse_ai_json(r.text).get("text") or "").strip()
            if out:
                return transliterate_to_hinglish(out) if lang.lower() == "hinglish" and has_devanagari(out) else out
        except Exception:
            pass

    if cfg.ai.enabled and cfg.ai.local_enabled:
        res = ollama_chat_json(cfg, prompt)
        out = str(res.get("text") or "").strip()
        if out:
            return transliterate_to_hinglish(out) if lang.lower() == "hinglish" and has_devanagari(out) else out

    raise RuntimeError("No AI model available (add GEMINI_API_KEY in .env or make sure Ollama is running).")


def ai_shorten_rows_to_fit(
    rows: list[dict],
    work_dir: Path,
    voice: str = "en-IN-PrabhatNeural",
    engine: str = "edge-tts",
) -> tuple[list[dict], int]:
    """Keep timestamps fixed and shorten any line whose 1.0x TTS duration exceeds its slot."""
    from .config import load_config, load_env

    _, fp, err = detect_ffmpeg()
    if err:
        raise RuntimeError(err)
    load_env()
    cfg = load_config()
    work_dir.mkdir(parents=True, exist_ok=True)
    updated: list[dict] = []
    shortened = 0

    for idx, row in enumerate(rows):
        s = float(row.get("start", 0.0))
        e = float(row.get("end", s + 2.0))
        text = str(row.get("text") or "").strip()
        slot_dur = max(0.3, e - s)
        if not text:
            updated.append({"start": s, "end": e, "text": text})
            continue
        _, tts_dur = _synth_with_fallback(text, voice, engine, work_dir, idx, fp)
        if tts_dur > slot_dur + 0.05:
            target_words = max(3, int(round(slot_dur * 2.2)))
            new_text = _rewrite_shorter_line(text, target_words, cfg)
            if new_text and new_text != text:
                text = new_text
                shortened += 1
        updated.append({"start": s, "end": e, "text": text})

    return updated, shortened


def build_fitted_voiceover_track(
    rows: list[dict],
    work_dir: Path,
    total_dur: float,
    voice: str = "en-IN-PrabhatNeural",
    engine: str = "edge-tts",
    clip_start: float = 0.0,
    clip_end: float | None = None,
) -> Path | None:
    """Synthesize each caption line, speed-fit it to its slot if needed, and mix to a single WAV."""
    ff, fp, err = detect_ffmpeg()
    if err:
        raise RuntimeError(err)

    end_limit = total_dur if clip_end is None else min(total_dur, float(clip_end))
    slice_dur = max(0.2, end_limit - clip_start)
    fitted_items: list[tuple[float, Path]] = []

    for idx, row in enumerate(rows):
        rs = float(row["start"])
        re_ = float(row["end"])
        text = str(row.get("text") or "").strip()
        if not text or re_ <= clip_start or rs >= end_limit:
            continue
        s_rel = max(0.0, rs - clip_start)
        e_rel = min(slice_dur, re_ - clip_start)
        slot_dur = max(0.25, e_rel - s_rel)

        raw_tts, tts_dur = _synth_with_fallback(text, voice, engine, work_dir, idx, fp)
        fit_wav = work_dir / f"tts_fit_{idx}.wav"
        af_parts = ["aresample=44100", "aformat=channel_layouts=stereo"]
        if tts_dur > slot_dur and tts_dur > 0.1:
            speed = (tts_dur / slot_dur) * 1.03
            af_parts.insert(0, _atempo_chain(speed))
        _run([ff, "-y", "-v", "error", "-i", raw_tts, "-af", ",".join(af_parts), "-t", f"{slot_dur:.3f}", fit_wav])
        fitted_items.append((s_rel, fit_wav))

    if not fitted_items:
        return None

    out_wav = work_dir / "voiceover_mix.wav"
    cmd = [ff, "-y", "-v", "error"]
    fc_parts = []
    labels = []
    for i, (delay_s, wav_path) in enumerate(fitted_items):
        cmd += ["-i", str(wav_path)]
        delay_ms = max(0, int(round(delay_s * 1000)))
        fc_parts.append(f"[{i}:a]adelay={delay_ms}|{delay_ms},apad=whole_dur={slice_dur:.3f}[v{i}]")
        labels.append(f"[v{i}]")
    if len(labels) == 1:
        fc_parts.append(f"{labels[0]}loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
    else:
        fc_parts.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
    cmd += ["-filter_complex", ";".join(fc_parts), "-map", "[aout]", "-ar", "44100", "-ac", "2", str(out_wav)]
    _run(cmd)
    return out_wav


def _watermark_xy(corner: str, w: int, h: int) -> tuple[str, str]:
    pad_x = max(24, int(w * 0.04))
    pad_y = max(24, int(h * 0.04))
    if corner == "top-left":
        return f"{pad_x}", f"{pad_y}"
    if corner == "bottom-left":
        return f"{pad_x}", f"H-h-{pad_y}"
    if corner == "bottom-right":
        return f"W-w-{pad_x}", f"H-h-{pad_y}"
    return f"W-w-{pad_x}", f"{pad_y}"


def render_caption_video(
    video_path: Path,
    rows: list[dict],
    style: dict,
    out_mp4: Path,
    work_dir: Path,
    crf: int = 19,
    enable_voiceover: bool = False,
    voice_name: str = "en-IN-PrabhatNeural",
    voice_engine: str = "edge-tts",
    orig_volume: float = 1.0,
    watermark_image: Path | None = None,
    watermark_opacity: float = 0.9,
    watermark_scale_pct: int = 18,
    preview_start: float = 0.0,
    preview_duration: float | None = None,
) -> Path:
    """Burn .ass subtitles, optional image watermark, and optional speed-fitted voiceover via FFmpeg."""
    ff, _, err = detect_ffmpeg()
    if err:
        raise RuntimeError(err)

    video_path = Path(video_path).resolve()
    out_mp4 = Path(out_mp4).resolve()
    work_dir = Path(work_dir).resolve()
    if watermark_image is not None:
        watermark_image = Path(watermark_image).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_video(video_path)
    dur = meta["duration"]
    if dur <= 0:
        raise RuntimeError("Could not determine video duration.")

    clip_start = max(0.0, min(dur - 0.5, float(preview_start))) if preview_duration else 0.0
    clip_end = min(dur, clip_start + float(preview_duration)) if preview_duration else dur
    slice_dur = max(0.2, clip_end - clip_start)

    ass_text = build_ass(rows, meta["width"], meta["height"], dur, style, clip_start=clip_start, clip_end=clip_end)
    ass_path = work_dir / "captions.ass"
    ass_path.write_text(ass_text, encoding="utf-8-sig")

    voice_wav = None
    if enable_voiceover:
        voice_wav = build_fitted_voiceover_track(
            rows, work_dir, dur, voice=voice_name, engine=voice_engine,
            clip_start=clip_start, clip_end=clip_end,
        )

    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error"]
    if preview_duration:
        cmd += ["-ss", f"{clip_start:.3f}", "-t", f"{slice_dur:.3f}"]
    cmd += ["-i", str(video_path)]

    next_idx = 1
    wm_idx = None
    if watermark_image and watermark_image.exists():
        wm_idx = next_idx
        next_idx += 1
        cmd += ["-i", str(watermark_image)]

    vo_idx = None
    if voice_wav and voice_wav.exists():
        vo_idx = next_idx
        next_idx += 1
        cmd += ["-i", str(voice_wav)]

    # Build video filter chain (preserving original resolution & FPS)
    fc = []
    if wm_idx is not None:
        wm_w = max(48, int(meta["width"] * (max(5, min(50, int(watermark_scale_pct))) / 100.0)))
        alpha = max(0.1, min(1.0, float(watermark_opacity)))
        ox, oy = _watermark_xy(str(style.get("watermark_corner", "top-right")).lower(), meta["width"], meta["height"])
        fc.append(f"[{wm_idx}:v]scale={wm_w}:-1,format=rgba,colorchannelmixer=aa={alpha:.2f}[wm]")
        fc.append(f"[0:v][wm]overlay={ox}:{oy}[vwm]")
        v_in = "[vwm]"
    else:
        v_in = "[0:v]"
    fc.append(f"{v_in}subtitles=captions.ass[vout]")

    # Build audio filter chain (supports original volume slider, mute at 0.0, and videos with no audio)
    orig_vol = max(0.0, min(1.5, float(orig_volume)))
    has_orig = meta["has_audio"] and orig_vol > 0.001
    map_audio: list[str] = []

    if vo_idx is not None and has_orig:
        fc.append(f"[0:a]volume={orig_vol:.2f},aresample=44100,aformat=channel_layouts=stereo[ga]")
        fc.append(f"[{vo_idx}:a]aresample=44100,aformat=channel_layouts=stereo,apad=whole_dur={slice_dur:.3f}[vo]")
        fc.append("[ga][vo]amix=inputs=2:duration=first:normalize=0[aout]")
        map_audio = ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    elif vo_idx is not None:
        fc.append(f"[{vo_idx}:a]aresample=44100,aformat=channel_layouts=stereo,apad=whole_dur={slice_dur:.3f}[aout]")
        map_audio = ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    elif meta["has_audio"] and orig_vol <= 0.001:
        # Muted explicitly
        map_audio = ["-an"]
    elif meta["has_audio"]:
        if abs(orig_vol - 1.0) > 0.01:
            fc.append(f"[0:a]volume={orig_vol:.2f}[aout]")
            map_audio = ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
        else:
            map_audio = ["-map", "0:a?", "-c:a", "copy"]
    else:
        map_audio = ["-an"]

    crf_clamped = max(18, min(20, int(crf)))
    cmd += [
        "-filter_complex", ";".join(fc),
        "-map", "[vout]",
        *map_audio,
        "-c:v", "libx264", "-crf", str(crf_clamped), "-preset", "medium", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    # Run inside work_dir so `subtitles=captions.ass` never hits Windows drive-letter escaping quirks.
    p = subprocess.run([str(x) for x in cmd], cwd=work_dir, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed: {p.stderr.strip()[-700:]}")
    return out_mp4
