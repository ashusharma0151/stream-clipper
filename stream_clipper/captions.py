"""Word-by-word ASS captions, continuation-word merging, and pause-aware cut snapping."""
from __future__ import annotations

import re

CAPTION_STYLES = {
    "streamer": {"font": "Arial", "size": 86, "outline": 7, "shadow": 0, "border_style": 1, "upper": False, "pop": 110},
    "hormozi": {"font": "Arial Black", "size": 84, "outline": 6, "shadow": 3, "border_style": 1, "upper": True, "pop": 112},
    "beast": {"font": "Impact", "size": 108, "outline": 8, "shadow": 4, "border_style": 1, "upper": True, "pop": 115},
    "neon": {"font": "Segoe UI", "size": 84, "outline": 5, "shadow": 0, "border_style": 1, "upper": True, "pop": 112, "outline_col": "&H0000C84B&"},
    "clean": {"font": "Segoe UI", "size": 76, "outline": 2, "shadow": 3, "border_style": 1, "upper": False, "pop": 104},
}


def merge_continuation_words(words: list[dict]) -> list[dict]:
    """Glue faster-whisper subword/apostrophe/punctuation fragments onto the previous word."""
    merged: list[dict] = []
    for w in words:
        text = str(w.get("text") or "").strip()
        if not text:
            continue
        is_frag = text[0] in ("'", "\u2019") or all(not c.isalnum() for c in text)
        if merged and is_frag:
            prev = merged[-1]
            prev["text"] = f"{prev['text']}{text}"
            if float(w["end"]) > float(prev["end"]):
                prev["end"] = float(w["end"])
        else:
            merged.append({**w, "text": text})
    return merged


def snap_point(words: list[dict], t: float, lo: float, hi: float, min_gap=0.25) -> float:
    """Move a cut point to a pause so no spoken word is chopped in half."""
    if not words:
        return t
    inside = next((w for w in words if w["start"] < t < w["end"]), None)
    cands, prev = [], None
    for w in words:
        if prev is not None and w["start"] - prev >= min_gap:
            cands.append((prev + w["start"]) / 2)
        prev = w["end"]
    cands += [words[0]["start"] - 0.1, words[-1]["end"] + 0.1]
    cands = [c for c in cands if lo <= c <= hi]
    if cands:
        best = min(cands, key=lambda c: abs(c - t))
        if inside or abs(best - t) < 1.0:
            return best
    if inside:
        return inside["start"] - 0.05 if t - inside["start"] < inside["end"] - t else inside["end"] + 0.05
    return t


def star(word: str, swears: set[str]) -> str:
    clean = re.sub(r"[^a-z0-9]", "", word.lower())
    if clean in swears and len(clean) >= 2:
        return re.sub(r"[A-Za-z0-9]", lambda m, _s=[0]: (_s.__setitem__(0, _s[0] + 1), m.group(0) if _s[0] == 1 else "*")[1], word)
    return word


def ass_color(rgb_hex: str) -> str:
    h = rgb_hex.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&" if len(h) == 6 else "&H0000DDFF&"


def ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    cs = round(sec * 100)
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass(cfg, words: list[dict], cs: float, ce: float, layout: str) -> str:
    dur = max(0.1, ce - cs)
    hl = ass_color(cfg.captions.highlight)
    swears = {s.lower() for s in cfg.captions.swear_words}
    st_name = (getattr(cfg.captions, "style", "streamer") or "streamer").lower()
    st = CAPTION_STYLES.get(st_name, CAPTION_STYLES["streamer"])
    al, mv = (5, 960) if layout == "split" else (2, 420)
    ol_col = st.get("outline_col", "&H00000000&")
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        f"Style: Cap,{st['font']},{st['size']},&H00FFFFFF,&H00FFFFFF,{ol_col},&H64000000,-1,0,0,0,100,100,0,0,{st['border_style']},{st['outline']},{st['shadow']},{al},70,70,{mv},1",
        "Style: Handle,Arial,42,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,0,2,60,60,330,1",
        "Style: Tag,Arial,52,&H00FFFFFF,&H00FFFFFF,&H00000000,&H78000000,-1,0,0,0,100,100,0,0,3,10,0,8,60,60,130,1",
        "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    if cfg.stream.handle:
        lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(dur)},Handle,,0,0,0,,{cfg.stream.handle}")
    if cfg.stream.game:
        lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(min(2.0, dur))},Tag,,0,0,0,,{{\\fad(150,300)}}{cfg.stream.game}")
    if cfg.captions.enabled:
        clean_words = merge_continuation_words([w for w in words if w["end"] > cs and w["start"] < ce])
        n = max(1, cfg.captions.words_per_group)
        pop = st.get("pop", 100)
        for g in range(0, len(clean_words), n):
            grp = clean_words[g:g + n]
            texts = [star(w["text"], swears).replace("{", "(").replace("}", ")") for w in grp]
            if st.get("upper"):
                texts = [t.upper() for t in texts]
            nxt_group = clean_words[g + n]["start"] - cs if g + n < len(clean_words) else 1e9
            for k, w in enumerate(grp):
                start = max(w["start"] - cs, 0.0)
                if k + 1 < len(grp):
                    end = min(grp[k + 1]["start"] - cs, w["end"] - cs + 0.5)
                else:
                    end = min(w["end"] - cs + 0.15, nxt_group)
                end = min(end, dur)
                if end <= start:
                    continue
                pop_tag = f"\\t(0,90,\\fscx{pop}\\fscy{pop})\\t(90,180,\\fscx100\\fscy100)" if pop > 100 else ""
                parts = [(f"{{\\1c{hl}{pop_tag}}}{t}{{\\1c&H00FFFFFF&\\fscx100\\fscy100}}" if j == k else t)
                         for j, t in enumerate(texts)]
                lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{' '.join(parts)}")
    return "\n".join(lines) + "\n"
