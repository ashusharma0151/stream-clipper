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

    def _box_for(cluster, top_aspect: bool = False):
        ccx = float(np.median([f["cx"] for f in cluster]))
        ccy = float(np.median([f["cy"] for f in cluster]))
        cfw = float(np.median([f["fw"] for f in cluster]))
        if top_aspect:
            bw = min(0.46, max(0.28, cfw * 3.1))
            bh = min(0.55, max(0.28, bw * (w / max(1, h)) * (576 / 1080)))
        else:
            bw = min(1.0, max(0.24, cfw * 2.6))
            bh = min(1.0, max(0.24, bw * (w / max(1, h)) * (960 / 1080)))
        rx = max(0.0, min(1.0 - bw, ccx - bw / 2))
        ry = max(0.0, min(1.0 - bh, ccy - bh * 0.42))
        return [round(rx, 3), round(ry, 3), round(bw, 3), round(bh, 3)]

    cx = float(np.median([f["cx"] for f in best]))
    cy = float(np.median([f["cy"] for f in best]))
    fw = float(np.median([f["fw"] for f in best]))
    area = float(np.median([f["rel_area"] for f in best]))

    # Multi-speaker cluster info for podcast / multi-cam
    strong_clusters = sorted([c for c in clusters if len(c) >= max(2, int(0.2 * valid_frames))], key=len, reverse=True)
    second_box = _box_for(strong_clusters[1]) if len(strong_clusters) >= 2 else None

    # Prefer corner/periphery webcam cluster for small facecams when multiple face clusters appear
    webcam_cands = [
        c for c in strong_clusters
        if float(np.median([f["rel_area"] for f in c])) < 0.06
        and (abs(float(np.median([f["cx"] for f in c])) - 0.5) >= 0.14 or float(np.median([f["cy"] for f in c])) >= 0.55)
    ]
    webcam_cluster = webcam_cands[0] if webcam_cands else best
    top_box = _box_for(webcam_cluster, top_aspect=True)

    if area >= 0.045:
        return {
            "layout": "crop",
            "mean_x": cx,
            "face_region": _box_for(best),
            "facecam_top_region": top_box,
            "second_face_region": second_box,
        }

    return {
        "layout": "split",
        "mean_x": cx,
        "face_region": _box_for(best),
        "facecam_top_region": top_box,
        "second_face_region": second_box,
    }


def resolve_layout(cfg, layout: str, raw_path: Path | None = None, cs: float = 0.0, ce: float = 0.0, video_type: str = "auto") -> tuple[str, dict]:
    vtype = (video_type or "auto").lower()
    if layout == "longform":
        return "longform", {}
    if layout == "vertical":
        return "vertical", {}
    if layout == "auto":
        if raw_path and raw_path.exists():
            w, h = probe_size(raw_path)
            if h > w * 1.1:
                return "vertical", {}
            info = detect_clip_layout(raw_path, cs, ce)
            if vtype == "talking_head":
                return "crop", info
            if vtype == "podcast":
                if info.get("second_face_region"):
                    return "podcast", info
                return ("crop" if info.get("mean_x") is not None else "blur"), info
            if vtype in ("webinar", "product_demo"):
                return ("webinar" if info.get("face_region") else "blur"), info
            if vtype == "sports":
                return "blur", info
            return info["layout"], info
        return "blur", {}
    if layout in ("facecam_top", "split", "podcast", "webinar", "product_demo", "talking_head"):
        info = detect_clip_layout(raw_path, cs, ce) if (raw_path and raw_path.exists()) else {}
        if layout == "talking_head":
            return "crop", info
        if layout == "product_demo":
            return ("webinar" if info.get("face_region") else "blur"), info
        return layout, info
    return layout, {}


def layout_filter(cfg, layout: str, info: dict | None = None, out_label: str = "v") -> str:
    fps = f"fps=30,subtitles=subs.ass[{out_label}]"
    info = info or {}
    if layout == "longform":
        return (f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
                f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,{fps}")
    if layout == "vertical":
        return f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,{fps}"
    if layout == "podcast" and info.get("face_region") and info.get("second_face_region"):
        f1 = info["face_region"]
        f2 = info["second_face_region"]
        return (f"[0:v]split=2[a][b];"
                f"[a]crop=iw*{f1[2]}:ih*{f1[3]}:iw*{f1[0]}:ih*{f1[1]},scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960[top];"
                f"[b]crop=iw*{f2[2]}:ih*{f2[3]}:iw*{f2[0]}:ih*{f2[1]},scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960[bot];"
                f"[top][bot]vstack,{fps}")
    if layout == "webinar" and info.get("face_region"):
        f = info["face_region"]
        return (f"[0:v]split=2[a][b];"
                f"[a]scale=1080:1120:force_original_aspect_ratio=decrease,pad=1080:1120:(ow-iw)/2:(oh-ih)/2:#0c121e[top];"
                f"[b]crop=iw*{f[2]}:ih*{f[3]}:iw*{f[0]}:ih*{f[1]},scale=1080:800:force_original_aspect_ratio=increase,crop=1080:800[bot];"
                f"[top][bot]vstack,{fps}")
    if layout == "facecam_top":
        g = cfg.layout.game_region
        f = info.get("facecam_top_region") or info.get("face_region") or cfg.layout.face_region
        if f and len(f) >= 4 and f[2] > 0 and f[3] > 0:
            return (
                "[0:v]split=2[a][b];"
                f"[a]crop=iw*{f[2]}:ih*{f[3]}:iw*{f[0]}:ih*{f[1]},scale=1080:576:force_original_aspect_ratio=increase,crop=1080:576[cam];"
                f"[b]crop=iw*{g[2]}:ih*{g[3]}:iw*{g[0]}:ih*{g[1]},scale=1080:984:force_original_aspect_ratio=increase,crop=1080:984[game];"
                f"[cam][game]vstack,pad=1080:1920:0:0:#0b101b,{fps}"
            )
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


def append_broll_overlays(fc: str, broll_items: list[dict], start_input_idx: int, is_longform: bool = False) -> str:
    """Chain timed B-roll PNG overlays onto [vbase] -> [v]."""
    if not broll_items:
        return fc
    cur = "vbase"
    max_w = 420 if is_longform else 460
    y_expr = "H*0.10" if is_longform else "H*0.14"
    parts = [fc]
    for i, b in enumerate(broll_items):
        in_idx = start_input_idx + i
        s = max(0.0, float(b.get("start") or 0.0))
        e = max(s + 0.3, float(b.get("end") or (s + 2.5)))
        nxt = "v" if i == len(broll_items) - 1 else f"vb{i}"
        parts.append(f"[{in_idx}:v]scale='min({max_w},iw)':-1[br{i}]")
        parts.append(f"[{cur}][br{i}]overlay=(W-w)/2:{y_expr}:enable='between(t,{s:.2f},{e:.2f})'[{nxt}]")
        cur = nxt
    return ";".join(parts)
