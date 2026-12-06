"""ASS and SRT subtitle builders for Caption Studio (safe-margin wrapping, styles, watermark, CTA)."""
from __future__ import annotations

import textwrap


def _ass_color(rgb_hex: str, alpha: int = 0) -> str:
    """Convert '#RRGGBB' to ASS '&HAABBGGRR&' (alpha 0 = opaque, 255 = invisible)."""
    h = (rgb_hex or "#FFFFFF").strip().lstrip("#")
    if len(h) != 6:
        h = "FFFFFF"
    return f"&H{alpha:02X}{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _srt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _escape_ass(text: str) -> str:
    return str(text or "").replace("\\", "/").replace("{", "(").replace("}", ")").strip()


def wrap_for_frame(text: str, width: int, font_size: int) -> str:
    """Wrap caption text to stay cleanly inside 9:16 (or any) safe margins."""
    safe_px = max(200.0, width * 0.82)
    chars_per_line = max(14, int(safe_px / max(12.0, font_size * 0.56)))
    lines = textwrap.wrap(_escape_ass(text), width=chars_per_line, break_long_words=False, break_on_hyphens=True)
    return "\\N".join(lines) if lines else _escape_ass(text)


_POS_MAP = {
    "top": (8, 0.10),
    "middle": (5, 0.0),
    "bottom": (2, 0.14),
}

_CORNER_MAP = {
    "top-left": 7,
    "top-right": 9,
    "bottom-left": 1,
    "bottom-right": 3,
}


def build_ass(
    rows: list[dict],
    video_w: int,
    video_h: int,
    video_dur: float,
    style: dict,
    clip_start: float = 0.0,
    clip_end: float | None = None,
) -> str:
    """Generate a complete .ass subtitle file for full export or a preview time slice."""
    w = max(320, int(video_w or 1080))
    h = max(320, int(video_h or 1920))
    end_limit = video_dur if clip_end is None else min(video_dur, float(clip_end))
    slice_dur = max(0.1, end_limit - clip_start)

    font = style.get("font", "Arial Black")
    size = int(style.get("size", 58))
    primary = _ass_color(style.get("color", "#FFFFFF"), 0)
    outline_col = _ass_color(style.get("outline_color", "#000000"), 0)
    outline_w = float(style.get("outline", 4))
    shadow_w = float(style.get("shadow", 2))
    bg_box = bool(style.get("bg_box", False))
    border_style = 3 if bg_box else 1
    back_col = "&H64000000&" if bg_box else "&H80000000&"
    if bg_box:
        outline_col = "&H64000000&"
        outline_w = max(10.0, outline_w)

    pos_key = str(style.get("position", "bottom")).lower()
    align, v_frac = _POS_MAP.get(pos_key, (2, 0.14))
    margin_lr = max(36, int(w * 0.07))
    margin_v = int(h * v_frac)

    wm_corner = str(style.get("watermark_corner", "top-right")).lower()
    wm_align = _CORNER_MAP.get(wm_corner, 9)
    wm_size = max(24, int(w * 0.032))
    wm_box = 3 if style.get("watermark_bg", True) else 1
    wm_back = "&HAA000000&" if wm_box == 3 else "&H64000000&"
    wm_ol_col = "&HAA000000&" if wm_box == 3 else "&H00000000&"

    cta_size = max(30, int(size * 0.9))
    cta_align = 2 if pos_key != "bottom" else 8
    cta_margin_v = int(h * 0.10)

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
        "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
        "Alignment,MarginL,MarginR,MarginV,Encoding",
        f"Style: Main,{font},{size},{primary},{primary},{outline_col},{back_col},"
        f"-1,0,0,0,100,100,0,0,{border_style},{outline_w:.1f},{shadow_w:.1f},{align},{margin_lr},{margin_lr},{margin_v},1",
        f"Style: Watermark,Arial,{wm_size},&H00FFFFFF,&H00FFFFFF,{wm_ol_col},{wm_back},"
        f"-1,0,0,0,100,100,0,0,{wm_box},{10 if wm_box == 3 else 3},0,{wm_align},{margin_lr},{margin_lr},{int(h * 0.04)},1",
        f"Style: CTA,{font},{cta_size},&H0000DDFF,&H0000DDFF,&HAA000000,&HAA000000,"
        f"-1,0,0,0,100,100,0,0,3,12,0,{cta_align},{margin_lr},{margin_lr},{cta_margin_v},1",
        "",
        "[Events]",
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]

    anim = str(style.get("animation", "pop")).lower()
    anim_tag = ""
    if anim == "fade":
        anim_tag = "{\\fad(180,120)}"
    elif anim == "pop":
        anim_tag = "{\\fscx86\\fscy86\\t(0,110,\\fscx106\\fscy106)\\t(110,210,\\fscx100\\fscy100)}"

    for row in rows:
        rs = float(row["start"])
        re_ = float(row["end"])
        text = str(row.get("text") or "").strip()
        if not text or re_ <= clip_start or rs >= end_limit:
            continue
        s_rel = max(0.0, rs - clip_start)
        e_rel = min(slice_dur, re_ - clip_start)
        if e_rel <= s_rel:
            continue
        wrapped = wrap_for_frame(text, w, size)
        lines.append(f"Dialogue: 1,{_ass_time(s_rel)},{_ass_time(e_rel)},Main,,0,0,0,,{anim_tag}{wrapped}")

    wm_text = str(style.get("watermark_text") or "").strip()
    if wm_text:
        lines.append(f"Dialogue: 2,{_ass_time(0)},{_ass_time(slice_dur)},Watermark,,0,0,0,,{_escape_ass(wm_text)}")

    cta_text = str(style.get("cta_text") or "").strip()
    cta_secs = float(style.get("cta_seconds") or 0.0)
    if cta_text and cta_secs > 0 and video_dur > 0:
        cta_abs_s = max(0.0, video_dur - cta_secs)
        cta_abs_e = video_dur
        if cta_abs_e > clip_start and cta_abs_s < end_limit:
            cs_rel = max(0.0, cta_abs_s - clip_start)
            ce_rel = min(slice_dur, cta_abs_e - clip_start)
            wrapped_cta = wrap_for_frame(cta_text, w, cta_size)
            lines.append(f"Dialogue: 3,{_ass_time(cs_rel)},{_ass_time(ce_rel)},CTA,,0,0,0,,{{\\fad(200,150)}}{wrapped_cta}")

    return "\n".join(lines) + "\n"


def build_srt(rows: list[dict], style: dict | None = None, video_dur: float | None = None) -> str:
    """Export caption lines (plus optional CTA) in standard .srt format."""
    items = [
        {"start": float(r["start"]), "end": float(r["end"]), "text": str(r.get("text") or "").strip()}
        for r in rows
        if str(r.get("text") or "").strip() and float(r["end"]) > float(r["start"])
    ]
    style = style or {}
    cta_text = str(style.get("cta_text") or "").strip()
    cta_secs = float(style.get("cta_seconds") or 0.0)
    if cta_text and cta_secs > 0 and video_dur and video_dur > 0:
        items.append({"start": max(0.0, video_dur - cta_secs), "end": video_dur, "text": cta_text})

    blocks = []
    for idx, item in enumerate(items, start=1):
        blocks.append(f"{idx}\n{_srt_time(item['start'])} --> {_srt_time(item['end'])}\n{item['text']}\n")
    return "\n".join(blocks)
