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


def filter_low_confidence_words(words: list[dict], min_prob: float = 0.30) -> list[dict]:
    """Drop low-probability Whisper hallucinations while keeping words without prob metadata."""
    kept: list[dict] = []
    for w in words:
        text = str(w.get("text") or "").strip()
        if not text:
            continue
        prob = w.get("prob")
        if prob is not None:
            try:
                if float(prob) < min_prob:
                    continue
            except (TypeError, ValueError):
                pass
        kept.append(w)
    return kept


def merge_continuation_words(words: list[dict]) -> list[dict]:
    """Glue faster-whisper subword/apostrophe/punctuation fragments onto the previous word."""
    merged: list[dict] = []
    for w in words:
        text = str(w.get("text") or "").strip()
        if not text:
            continue
        is_frag = text[0] in ("'", "\u2019", "-") or all(not c.isalnum() for c in text)
        if merged and is_frag:
            prev = merged[-1]
            prev["text"] = f"{prev['text']}{text}"
            if float(w["end"]) > float(prev["end"]):
                prev["end"] = float(w["end"])
        else:
            merged.append({**w, "text": text})
    return merged


def group_caption_phrases(
    words: list[dict],
    max_words: int = 3,
    max_pause: float = 0.55,
    max_chars: int = 26,
) -> list[list[dict]]:
    """Group caption words by natural pauses and punctuation instead of fixed chunks."""
    if not words:
        return []
    limit = max(1, int(max_words or 3))
    groups: list[list[dict]] = []
    cur: list[dict] = []
    cur_chars = 0
    for w in words:
        txt = str(w.get("text") or "").strip()
        if not txt:
            continue
        if cur:
            prev = cur[-1]
            gap = float(w["start"]) - float(prev["end"])
            prev_txt = str(prev.get("text") or "")
            ends_clause = bool(prev_txt and prev_txt[-1] in ".!?,।")
            too_long = (cur_chars + 1 + len(txt)) > max_chars
            if len(cur) >= limit or gap >= max_pause or (ends_clause and len(cur) >= 2) or (too_long and len(cur) >= 2):
                groups.append(cur)
                cur = []
                cur_chars = 0
        cur.append(w)
        cur_chars += (1 if cur_chars else 0) + len(txt)
    if cur:
        groups.append(cur)
    return groups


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


def build_ass(cfg, words: list[dict], cs: float, ce: float, layout: str, options: dict | None = None) -> str:
    opts = options or {}
    dur = max(0.1, ce - cs)
    hl = ass_color(cfg.captions.highlight)
    swears = {s.lower() for s in cfg.captions.swear_words}
    st_name = (opts.get("caption_style") or getattr(cfg.captions, "style", "streamer") or "streamer").lower()
    st = CAPTION_STYLES.get(st_name, CAPTION_STYLES["streamer"])
    is_longform = layout == "longform"
    is_fcam_top = layout == "facecam_top"
    res_x, res_y = (1920, 1080) if is_longform else (1080, 1920)
    fsize = int(round(st["size"] * 0.72)) if is_longform else (int(round(st["size"] * 0.88)) if is_fcam_top else st["size"])
    if is_longform:
        al, mv = 2, 95
        handle_al, handle_mv, handle_size = 2, 40, 42
        tag_al, tag_mv, hook_mv = 8, 48, 120
    elif is_fcam_top:
        # Dedicated bottom caption strip (y=1560..1920) + top-right watermark + top-left tag
        al, mv = 2, 125
        handle_al, handle_mv, handle_size = 9, 28, 38
        tag_al, tag_mv, hook_mv = 7, 28, 600
    elif layout == "split":
        al, mv = 5, 960
        handle_al, handle_mv, handle_size = 2, 330, 42
        tag_al, tag_mv, hook_mv = 8, 130, 230
    else:
        al, mv = 2, 420
        handle_al, handle_mv, handle_size = 2, 330, 42
        tag_al, tag_mv, hook_mv = 8, 130, 230
    ol_col = st.get("outline_col", "&H00000000&")
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {res_x}", f"PlayResY: {res_y}", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        f"Style: Cap,{st['font']},{fsize},&H00FFFFFF,&H00FFFFFF,{ol_col},&H64000000,-1,0,0,0,100,100,0,0,{st['border_style']},{st['outline']},{st['shadow']},{al},65,65,{mv},1",
        f"Style: Handle,Arial,{handle_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,0,{handle_al},40,40,{handle_mv},1",
        f"Style: Tag,Arial,46,&H00FFFFFF,&H00FFFFFF,&H00000000,&H78000000,-1,0,0,0,100,100,0,0,3,10,0,{tag_al},40,40,{tag_mv},1",
        f"Style: HookCard,Arial,58,&H00101828,&H00101828,&H00FFFFFF,&HFAFFFFFF,-1,0,0,0,100,100,0,0,3,18,0,8,80,80,{hook_mv},1",
        "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    watermark_on = opts.get("watermark_enabled", True)
    if watermark_on and cfg.stream.handle:
        lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(dur)},Handle,,0,0,0,,{cfg.stream.handle}")
    if cfg.stream.game:
        lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(min(2.0, dur))},Tag,,0,0,0,,{{\\fad(150,300)}}{cfg.stream.game}")
    if opts.get("hook_title_card") and opts.get("hook_text"):
        ht = str(opts["hook_text"]).replace("{", "(").replace("}", ")")
        lines.append(f"Dialogue: 2,{ass_time(0)},{ass_time(min(2.6, dur))},HookCard,,0,0,0,,{{\\fad(120,260)}}{ht}")
    cap_on = opts.get("captions_enabled", cfg.captions.enabled)
    if cap_on:
        min_prob = float(getattr(getattr(cfg, "whisper", None), "min_word_prob", 0.30) or 0.30)
        sliced = filter_low_confidence_words([w for w in words if w["end"] > cs and w["start"] < ce], min_prob=min_prob)
        clean_words = merge_continuation_words(sliced)
        n = max(1, cfg.captions.words_per_group)
        groups = group_caption_phrases(clean_words, max_words=n)
        pop = st.get("pop", 100)
        for g_idx, grp in enumerate(groups):
            texts = [star(w["text"], swears).replace("{", "(").replace("}", ")") for w in grp]
            if st.get("upper"):
                texts = [t.upper() for t in texts]
            nxt_group = groups[g_idx + 1][0]["start"] - cs if g_idx + 1 < len(groups) else 1e9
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
