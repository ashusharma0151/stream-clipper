"""Smart 9:16 portrait reframing using YuNet face detection and FFmpeg layouts.
Face/webcam detection adapted from DipeshBisen/viral-clipper-by-mrbitblox.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .config import MODELS_DIR
from .media import FFMPEG, probe_size
from .state import log

_YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


def _find_faces(frame: np.ndarray, cv2) -> list[tuple[float, float, float, float, float]]:
    fh, fw = frame.shape[:2]
    if _YUNET_PATH.exists() and hasattr(cv2, "FaceDetectorYN"):
        try:
            det = cv2.FaceDetectorYN.create(str(_YUNET_PATH), "", (fw, fh), 0.75, 0.3, 50)
            _, faces = det.detect(frame)
            if faces is not None:
                return [(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])) for f in faces]
            return []
        except Exception:
            pass
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    found = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(max(36, fh // 28),) * 2)
    return [(float(x), float(y), float(w), float(h), 0.6) for (x, y, w, h) in found]


def _grab_frames(path: Path, cs: float, ce: float, count: int, src_w: int, src_h: int, scale: float):
    d = max(0.5, ce - cs)
    out_w = max(2, int(src_w * scale) // 2 * 2)
    out_h = max(2, int(src_h * scale) // 2 * 2)
    cmd = [FFMPEG, "-v", "error", "-ss", f"{cs:.2f}", "-t", f"{d:.2f}", "-i", str(path), "-an", "-sn",
           "-vf", f"fps={count / d:.4f},scale={out_w}:{out_h}", "-frames:v", str(count),
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return
    size = out_w * out_h * 3
    for k in range(len(res.stdout) // size):
        yield np.frombuffer(res.stdout[k * size:(k + 1) * size], dtype=np.uint8).reshape(out_h, out_w, 3)


def detect_clip_layout(raw_path: Path, cs: float, ce: float) -> dict:
    """Inspect sampled frames with YuNet to pick split (webcam), crop (speaker), or blur."""
    try:
        import cv2
    except ImportError:
        return {"layout": "blur"}
    w, h = probe_size(raw_path)
    det_scale = min(1.0, 960.0 / max(w, 1))
    faces_detected = []
    valid_frames = 0
    try:
        for frame in _grab_frames(raw_path, cs, ce, 10, w, h, det_scale):
            if float(frame.mean()) < 12:
                continue
            valid_frames += 1
            for fx, fy, fw, fh, score in _find_faces(frame, cv2):
                fx, fy, fw, fh = (v / det_scale for v in (fx, fy, fw, fh))
                faces_detected.append({
                    "cx": (fx + fw / 2.0) / w, "cy": (fy + fh / 2.0) / h,
                    "rel_area": (fw * fh) / (w * h), "fw": fw / w, "fh": fh / h, "score": score,
                })
    except Exception as e:
        log(f"face detection skipped: {str(e)[:80]}")
        return {"layout": "blur"}

    if not faces_detected or valid_frames == 0:
        return {"layout": "blur"}

    clusters: list[list[dict]] = []
    for f in faces_detected:
        for c in clusters:
            if abs(c[0]["cx"] - f["cx"]) < 0.08 and abs(c[0]["cy"] - f["cy"]) < 0.10:
                c.append(f)
                break
        else:
            clusters.append([f])
    best = max(clusters, key=lambda c: (len(c), sum(x["score"] for x in c)))
    if len(best) < max(2, int(0.3 * valid_frames)):
        return {"layout": "blur"}

    cx = float(np.median([f["cx"] for f in best]))
    cy = float(np.median([f["cy"] for f in best]))
    fw = float(np.median([f["fw"] for f in best]))
    area = float(np.median([f["rel_area"] for f in best]))
    if area >= 0.045:
        return {"layout": "crop", "mean_x": cx}

    box_w = min(1.0, max(0.24, fw * 2.6))
    box_h = min(1.0, max(0.24, box_w * (w / max(1, h)) * (960 / 1080)))
    rx = max(0.0, min(1.0 - box_w, cx - box_w / 2))
    ry = max(0.0, min(1.0 - box_h, cy - box_h * 0.42))
    return {"layout": "split", "face_region": [round(rx, 3), round(ry, 3), round(box_w, 3), round(box_h, 3)]}


def resolve_layout(cfg, layout: str, raw_path: Path | None = None, cs: float = 0.0, ce: float = 0.0) -> tuple[str, dict]:
    if layout == "auto":
        if raw_path and raw_path.exists():
            info = detect_clip_layout(raw_path, cs, ce)
            return info["layout"], info
        return "blur", {}
    return layout, {}


def layout_filter(cfg, layout: str, info: dict | None = None) -> str:
    fps = "fps=30,subtitles=subs.ass[v]"
    info = info or {}
    if layout == "split":
        g = cfg.layout.game_region
        f = info.get("face_region") or cfg.layout.face_region
        if f and f[2] > 0 and f[3] > 0:
            return (f"[0:v]split=2[a][b];"
                    f"[a]crop=iw*{g[2]}:ih*{g[3]}:iw*{g[0]}:ih*{g[1]},scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960[top];"
                    f"[b]crop=iw*{f[2]}:ih*{f[3]}:iw*{f[0]}:ih*{f[1]},scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960[bot];"
                    f"[top][bot]vstack,{fps}")
    if layout == "crop":
        mx = info.get("mean_x")
        if mx is not None:
            return (f"[0:v]crop='min(iw,ih*9/16)':ih:'min(max(0,iw*{mx:.3f}-(ih*9/32)),iw-min(iw,ih*9/16))':0,"
                    f"scale=1080:1920,{fps}")
        return f"[0:v]crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale=1080:1920,{fps}"
    return ("[0:v]split=2[bg][fg];"
            "[bg]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,scale=1080:1920[b];"
            "[fg]scale=1080:-2[f];"
            f"[b][f]overlay=(W-w)/2:(H-h)/2,{fps}")
