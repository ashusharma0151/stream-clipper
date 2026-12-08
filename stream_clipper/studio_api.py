"""Backend API helpers for the unified Caption & Voice-Over Studio on port 8770."""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from .config import BASE, BUNDLE, CLIPS_DIR, DATA
from .script_parser import parse_script, validate_rows
from .studio_render import (
    ai_shorten_rows_to_fit,
    auto_adjust_timings,
    probe_video,
    render_caption_video,
)
from .subtitles_ass import build_srt

STUDIO_DIR = DATA / "caption_studio"
SAFE_NAME_RX = re.compile(r"^[0-9A-Za-z_.-]+$")
CLIP_ID_RX = re.compile(r"^[0-9A-Za-z_-]+$")


def _studio_dir() -> Path:
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    return STUDIO_DIR


def save_uploaded_stream(rfile, length: int, filename: str, kind: str) -> dict:
    """Stream an uploaded video or image directly to disk in 1MB chunks without buffering in RAM."""
    if length <= 0:
        raise ValueError("uploaded file is empty")
    kind = "image" if kind == "image" else "video"
    orig_name = Path(filename or ("image.png" if kind == "image" else "video.mp4")).name
    ext = Path(orig_name).suffix.lower()
    if kind == "video" and ext not in (".mp4", ".mov", ".mkv", ".webm", ".ts", ".flv", ".avi", ".m4v"):
        ext = ".mp4"
    elif kind == "image" and ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    prefix = "wm" if kind == "image" else "src"
    tmp = _studio_dir() / f".tmp_{prefix}_{int(time.time() * 1000)}{ext}"
    h = hashlib.sha1()
    left = length
    bytes_written = 0
    try:
        with open(tmp, "wb") as fh:
            while left > 0:
                chunk = rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                fh.write(chunk)
                if bytes_written < 65536:
                    h.update(chunk[:max(0, 65536 - bytes_written)])
                bytes_written += len(chunk)
                left -= len(chunk)
        if bytes_written == 0:
            raise ValueError("uploaded file is empty")
        h.update(str(bytes_written).encode())
        dest = _studio_dir() / f"{prefix}_{h.hexdigest()[:10]}{ext}"
        if dest.exists():
            tmp.unlink(missing_ok=True)
        else:
            tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    if kind == "image":
        return {"ok": True, "image_id": dest.name, "name": orig_name, "path": str(dest.resolve())}
    meta = probe_video(dest)
    return {"ok": True, "video_id": dest.name, "name": orig_name, "path": str(dest.resolve()), "meta": meta}


def save_uploaded_file(data: bytes, filename: str, kind: str) -> dict:
    """Save an uploaded video or watermark image into STUDIO_DIR and return metadata."""
    if not data:
        raise ValueError("uploaded file is empty")
    kind = "image" if kind == "image" else "video"
    orig_name = Path(filename or ("image.png" if kind == "image" else "video.mp4")).name
    ext = Path(orig_name).suffix.lower()
    if kind == "video" and ext not in (".mp4", ".mov", ".mkv", ".webm", ".ts", ".flv", ".avi"):
        ext = ".mp4"
    elif kind == "image" and ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    digest = hashlib.sha1(data[:65536] + str(len(data)).encode()).hexdigest()[:10]
    prefix = "wm" if kind == "image" else "src"
    dest = _studio_dir() / f"{prefix}_{digest}{ext}"
    if not dest.exists():
        dest.write_bytes(data)
    if kind == "image":
        return {"ok": True, "image_id": dest.name, "name": orig_name}
    meta = probe_video(dest)
    return {"ok": True, "video_id": dest.name, "name": orig_name, "meta": meta}


def resolve_video_path(body: dict) -> tuple[Path, str]:
    """Resolve video source from video_id, clip_id, or local file path."""
    vid = str(body.get("video_id") or "").strip()
    if vid:
        if not SAFE_NAME_RX.match(vid):
            raise ValueError("invalid video_id")
        p = _studio_dir() / vid
        if not p.exists():
            raise ValueError("uploaded video was not found; please upload it again")
        return p, p.stem

    cid = str(body.get("clip_id") or "").strip()
    if cid:
        if not CLIP_ID_RX.match(cid):
            raise ValueError("invalid clip_id")
        p = CLIPS_DIR / cid / "clip.mp4"
        if not p.exists():
            raise ValueError("clip file not found")
        return p, cid

    raw_path = str(body.get("path") or "").strip().strip('"')
    if raw_path:
        p = Path(raw_path)
        if not p.exists() or not p.is_file():
            raise ValueError(f"file not found: {raw_path}")
        return p, p.stem

    raise ValueError("choose, upload, or load a video first")


def resolve_image_path(image_id: str) -> Path | None:
    iid = str(image_id or "").strip()
    if not iid:
        return None
    if not SAFE_NAME_RX.match(iid):
        raise ValueError("invalid image_id")
    p = _studio_dir() / iid
    return p if p.exists() else None


def resolve_studio_file(run_id: str, filename: str) -> Path | None:
    if not SAFE_NAME_RX.match(run_id) or not SAFE_NAME_RX.match(filename):
        return None
    p = _studio_dir() / run_id / filename
    return p if p.exists() and p.is_file() else None


def probe_source(body: dict) -> dict:
    """Probe a video from clip_id, video_id, or local path."""
    path, stem = resolve_video_path(body)
    meta = probe_video(path)
    return {"ok": True, "name": path.name, "stem": stem, "meta": meta}


def parse_script_request(body: dict) -> dict:
    raw = str(body.get("script_text") or "")
    dur = body.get("video_duration")
    vdur = float(dur) if dur not in (None, "", 0, 0.0) else None
    rows, errors = parse_script(raw, video_duration=vdur)
    warnings = validate_rows(rows, video_duration=vdur) if rows else []
    return {"ok": True, "rows": rows, "errors": errors, "warnings": warnings}


def load_sample_script(body: dict) -> dict:
    sample = BASE / "sample_script.txt"
    if not sample.exists():
        sample = BUNDLE / "sample_script.txt"
    if sample.exists():
        text = sample.read_text(encoding="utf-8")
    else:
        text = (
            "# Sample timestamped script for Caption & Voice-Over Studio\n"
            "0:00 - 0:08 | Wait until you see what happens right here!\n"
            "0:09-0:17 | Everybody thought this run was completely over.\n"
            "00:18 - 00:27 Watch how he pulls off the cleanest escape in seconds.\n"
            "0:29 | Drop a comment if you saw that coming!\n"
        )
    dur = body.get("video_duration")
    vdur = float(dur) if dur not in (None, "", 0, 0.0) else None
    rows, errors = parse_script(text, video_duration=vdur)
    warnings = validate_rows(rows, video_duration=vdur) if rows else []
    return {"ok": True, "script_text": text, "rows": rows, "errors": errors, "warnings": warnings}


def validate_request(body: dict) -> dict:
    rows = list(body.get("rows") or [])
    dur = body.get("video_duration")
    vdur = float(dur) if dur not in (None, "", 0, 0.0) else None
    return {"ok": True, "warnings": validate_rows(rows, video_duration=vdur)}


def auto_adjust_request(body: dict) -> dict:
    rows = list(body.get("rows") or [])
    if not rows:
        raise ValueError("add or parse script rows first")
    dur = body.get("video_duration")
    vdur = float(dur) if dur not in (None, "", 0, 0.0) else None
    voice = str(body.get("voice_name") or "en-IN-PrabhatNeural")
    engine = str(body.get("voice_engine") or "edge-tts")
    work = _studio_dir() / f"fit_{int(time.time() * 1000)}"
    adjusted, changed = auto_adjust_timings(
        rows, work, voice=voice, engine=engine, video_duration=vdur,
    )
    warnings = validate_rows(adjusted, video_duration=vdur)
    return {"ok": True, "rows": adjusted, "changed": changed, "warnings": warnings}


def ai_shorten_request(body: dict) -> dict:
    rows = list(body.get("rows") or [])
    if not rows:
        raise ValueError("add or parse script rows first")
    dur = body.get("video_duration")
    vdur = float(dur) if dur not in (None, "", 0, 0.0) else None
    voice = str(body.get("voice_name") or "en-IN-PrabhatNeural")
    engine = str(body.get("voice_engine") or "edge-tts")
    work = _studio_dir() / f"shorten_{int(time.time() * 1000)}"
    shortened, count = ai_shorten_rows_to_fit(rows, work, voice=voice, engine=engine)
    warnings = validate_rows(shortened, video_duration=vdur)
    return {"ok": True, "rows": shortened, "shortened": count, "warnings": warnings}


def render_studio_request(body: dict) -> dict:
    video_path, stem = resolve_video_path(body)
    rows = list(body.get("rows") or [])
    if not rows:
        raise ValueError("add or parse at least one caption line first")
    style = dict(body.get("style") or {})
    preview = bool(body.get("preview", False))
    run_id = f"{'preview' if preview else 'export'}_{int(time.time() * 1000)}"
    work = _studio_dir() / run_id
    work.mkdir(parents=True, exist_ok=True)

    safe_stem = re.sub(r"[^\w-]+", "_", stem).strip("_") or "video"
    out_name = "preview.mp4" if preview else f"{safe_stem}_captioned.mp4"
    out_mp4 = work / out_name
    wm_img = resolve_image_path(str(body.get("watermark_image_id") or ""))

    render_caption_video(
        video_path,
        rows,
        style,
        out_mp4,
        work,
        crf=int(body.get("crf", 19)),
        enable_voiceover=bool(body.get("enable_voiceover", False)),
        voice_name=str(body.get("voice_name") or "en-IN-PrabhatNeural"),
        voice_engine=str(body.get("voice_engine") or "edge-tts"),
        orig_volume=float(body.get("orig_volume", 0.35)),
        watermark_image=wm_img,
        watermark_opacity=float(body.get("watermark_opacity", 0.95)),
        watermark_scale_pct=int(body.get("watermark_scale_pct", 18)),
        preview_start=float(body.get("preview_start", 0.0)),
        preview_duration=float(body.get("preview_duration", 7.0)) if preview else None,
    )

    resp = {
        "ok": True,
        "preview": preview,
        "video_url": f"/studio/{run_id}/{out_name}",
        "download_url": f"/studio/{run_id}/{out_name}?dl=1",
        "filename": out_name,
    }
    if not preview:
        meta = probe_video(video_path)
        srt_name = f"{safe_stem}_captioned.srt"
        (work / srt_name).write_text(build_srt(rows, style, meta["duration"]), encoding="utf-8")
        resp["srt_url"] = f"/studio/{run_id}/{srt_name}?dl=1"
        resp["srt_filename"] = srt_name
    return resp
