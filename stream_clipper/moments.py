"""Transcript-first category moment detection, YouTube VTT/heatmap parsing, and diverse clip selection."""
from __future__ import annotations

import html
import json
import math
import re
import unicodedata
from pathlib import Path

from .hinglish import has_devanagari, transliterate_to_hinglish

_TS_RX = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2}[.,]\d+|\d{2})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2}[.,]\d+|\d{2})"
)
_TAG_RX = re.compile(r"<[^>]+>")
_WORD_RX = re.compile(r"[A-Za-z0-9\u0900-\u097F']{2,}")

CANONICAL_CATEGORIES = (
    "getting_caught",
    "mission_fail",
    "accident",
    "fight_action",
    "funny",
    "panic",
    "focus",
)

_CATEGORY_ALIASES = {
    "caught": "getting_caught",
    "getting_caught": "getting_caught",
    "getting caught": "getting_caught",
    "police": "getting_caught",
    "arrest": "getting_caught",
    "mission_fail": "mission_fail",
    "mission fail": "mission_fail",
    "fail": "mission_fail",
    "accident": "accident",
    "crash": "accident",
    "fight": "fight_action",
    "action": "fight_action",
    "fight_action": "fight_action",
    "fight/action": "fight_action",
    "funny": "funny",
    "humor": "funny",
    "comedy": "funny",
    "panic": "panic",
    "reaction": "panic",
    "scream": "panic",
    "shout": "panic",
    "focus": "focus",
    "custom": "focus",
}

_STOP_REPEAT_WORDS = {
    "the", "and", "that", "this", "with", "for", "you", "are", "was", "have", "just",
    "like", "what", "when", "they", "from", "your", "bro", "guy", "guys", "dude",
    "है", "हैं", "था", "थी", "थे", "का", "की", "के", "को", "में", "से", "पर",
    "तो", "भी", "ही", "ये", "वो", "इस", "उस", "हम", "मैं", "क्या", "कर", "रहा",
    "गाइस", "मतलब", "देखो", "यार",
}


def normalize_category(cat: str | None) -> str:
    c = re.sub(r"\s+", " ", str(cat or "").strip().lower()).replace("-", "_")
    return _CATEGORY_ALIASES.get(c, _CATEGORY_ALIASES.get(c.replace("_", " "), "panic"))


def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFC", html.unescape(text or ""))


def _ts_to_sec(h: str | None, m: str, s: str) -> float:
    hh = int(h) if h else 0
    return hh * 3600.0 + int(m) * 60.0 + float(s.replace(",", "."))


def parse_vtt(source: str | Path) -> list[dict]:
    """Parse WebVTT (or YouTube rolling VTT) into clean deduplicated timestamped cues."""
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and len(source) < 400 and Path(source).exists()):
        raw = Path(source).read_text(encoding="utf-8", errors="replace")
    else:
        raw = str(source or "")
    raw = _norm_text(raw)
    if not raw.strip():
        return []

    cues: list[dict] = []
    last_line = ""
    blocks = re.split(r"\r?\n\s*\r?\n", raw)
    for blk in blocks:
        lines = blk.splitlines()
        ts_idx = -1
        m = None
        for idx, ln in enumerate(lines):
            m = _TS_RX.search(ln)
            if m:
                ts_idx = idx
                break
        if m is None:
            continue
        start = _ts_to_sec(m.group(1), m.group(2), m.group(3))
        end = max(start + 0.1, _ts_to_sec(m.group(4), m.group(5), m.group(6)))
        body_lines = lines[ts_idx + 1:]
        kept_parts: list[str] = []
        for ln in body_lines:
            cleaned = _TAG_RX.sub("", ln)
            cleaned = re.sub(r"\[\s*__\s*\]", "[*]", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if not cleaned:
                continue
            low = cleaned.lower()
            if low in ("[संगीत]", "[music]", "[applause]", "[तालियां]", "[__]"):
                continue
            # Strip music-only wrapper while preserving dialogue on the same line
            cleaned = re.sub(r"\[(?:संगीत|music)\]", "", cleaned, flags=re.I).strip()
            if not cleaned or cleaned == last_line:
                continue
            # Deduplicate rolling overlapping suffix/prefix lines
            if last_line and cleaned.startswith(last_line) and len(cleaned) > len(last_line):
                diff = cleaned[len(last_line):].strip()
                last_line = cleaned
                if diff:
                    kept_parts.append(diff)
                continue
            last_line = cleaned
            kept_parts.append(cleaned)
        txt = " ".join(kept_parts).strip()
        if txt:
            cues.append({"start": round(start, 2), "end": round(end, 2), "text": txt})
    return cues


def parse_info_json(source: str | Path | dict) -> dict:
    """Extract normalized yt-dlp heatmap buckets and metadata from an info-json object or path."""
    if isinstance(source, dict):
        data = source
    else:
        p = Path(source)
        if not p.exists():
            return {"heatmap": [], "duration": 0.0, "title": ""}
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    raw_hm = data.get("heatmap") or []
    heatmap: list[dict] = []
    max_val = max((float(b.get("value") or 0.0) for b in raw_hm if isinstance(b, dict)), default=0.0)
    scale = 1.0 if max_val <= 1.0 else (max_val or 1.0)
    for b in raw_hm:
        if not isinstance(b, dict):
            continue
        s = float(b.get("start_time") or 0.0)
        e = float(b.get("end_time") or s)
        v = max(0.0, float(b.get("value") or 0.0) / scale)
        if e > s:
            heatmap.append({"start_time": s, "end_time": e, "value": v})
    return {
        "heatmap": heatmap,
        "duration": float(data.get("duration") or 0.0),
        "title": str(data.get("title") or ""),
        "live_status": str(data.get("live_status") or ("is_live" if data.get("is_live") else "")),
    }


def find_local_sidecars(video_path: Path, subs_path: Path | None = None, info_path: Path | None = None) -> tuple[Path | None, Path | None]:
    """Locate VTT subtitles (prefer hi, fallback en, fallback generic .vtt) and .info.json sidecars."""
    vp = Path(video_path)
    sub_found: Path | None = None
    if subs_path is not None and Path(subs_path).exists():
        sub_found = Path(subs_path)
    else:
        stem = vp.stem
        parent = vp.parent
        candidates = [
            parent / f"{stem}.hi.vtt",
            *sorted(parent.glob(f"{stem}.hi*.vtt")),
            parent / f"{stem}.en.vtt",
            *sorted(parent.glob(f"{stem}.en*.vtt")),
            parent / f"{stem}.vtt",
            *sorted(parent.glob(f"{stem}.*.vtt")),
        ]
        if stem == "source":
            candidates.extend([
                *sorted(parent.glob("source*.hi*.vtt")),
                *sorted(parent.glob("source*.en*.vtt")),
                *sorted(parent.glob("*.vtt")),
            ])
        for c in candidates:
            if c.exists() and c.is_file():
                sub_found = c
                break

    info_found: Path | None = None
    if info_path is not None and Path(info_path).exists():
        info_found = Path(info_path)
    else:
        stem = vp.stem
        parent = vp.parent
        for c in (
            parent / f"{stem}.info.json",
            vp.with_suffix(".info.json"),
            *(sorted(parent.glob("source*.info.json")) if stem == "source" else []),
        ):
            if c.exists() and c.is_file():
                info_found = c
                break
    return sub_found, info_found


def heatmap_peak(heatmap: list[dict], t0: float, t1: float) -> float:
    """Return peak normalized most-replayed value overlapping [t0, t1]."""
    if not heatmap:
        return 0.0
    best = 0.0
    for b in heatmap:
        if b["end_time"] >= t0 and b["start_time"] <= t1:
            if b["value"] > best:
                best = b["value"]
    return min(1.0, max(0.0, best))


_CAT_RULES: list[tuple[str, str, float]] = [
    # Funny
    ("funny", r"\[(?:हंसी|हँसी|laughter|laughing)\]", 3.2),
    ("funny", r"(?:hahaha+|lmao|lol|hilarious|comedy|मजाक|मज़ाक|पागल)", 1.9),
    # Getting caught
    ("getting_caught", r"(?:पुलिस|\bpolice\b|\bcops?\b|\bjail\b|जेल|\bbusted\b|\barrest\w*\b)", 2.8),
    ("getting_caught", r"(?:पकड़|\bpakad\w*\b|भागो|\bbhago\b|गार्ड|\bguard\b|\bsecurity\b|सिक्योरिटी)", 2.2),
    ("getting_caught", r"(?:सॉरी\s+सॉरी|\bsorry\s+sorry\b|सॉरी\s+भाई|\bsorry\s+bhai\b|गलती\s+से|\bgalti\s+se\b|sorry\s+yaar)", 2.6),
    ("getting_caught", r"(?:caught|\bcheckpoint\b|\bairport\b|एयरपोर्ट)", 1.7),
    # Accident (crash words are rare & high-signal compared to general police chatter)
    ("accident", r"(?:ठोक|\bthok\w*\b|ठुक|\bcrash(?:ed|ing)?\b|\bwreck(?:ed)?\b|\bflip(?:ped)?\b|पलट|टक्कर|\baccident\b)", 4.8),
    ("accident", r"(?:गिर\b|गिरा|गया\s+नीचे|\bgir(?:a|i|e)?\b|fell\s+(?:off|down)|उड़\s+गया)", 2.5),
    # Fight / Action
    ("fight_action", r"(?:गोली|गोलियां|\bgoli\w*\b|हेडशॉट|\bheadshot\w*\b|बंदूक|\bgunfight\b|\bshooting\b|\bfiring\b)", 2.8),
    ("fight_action", r"(?:\bमार(?:ो|ा|े|ना)?\b|\bmaar\w*\b|\bkill(?:ed|s)?\b|\bfight(?:ing)?\b|\battack\b|लड़|रशियंस|\bgang\b|\bgun\b)", 2.0),
    # Mission fail
    ("mission_fail", r"(?:फेल|\bfail(?:ed|s|ure)?\b|\bwasted\b|\bimpound(?:ed)?\b|missing\s+item)", 3.0),
    ("mission_fail", r"(?:क्लोन\s+की|clone\s+key|चाबी|नहीं\s+ले\s+सकते|नहीं\s+है\s+मेरे\s+पास|mission\s+fail|\bmission\b|मिशन)", 2.2),
    ("mission_fail", r"(?:गाड़ी\s+ले\s+गए|चोरी|\bstolen\b|गलत\s+जगह)", 2.2),
    # Panic / Reaction
    ("panic", r"\[(?:चीख[^\]]*|scream[^\]]*)\]", 2.8),
    ("panic", r"(?:अरे\s+अरे|रुको\s+रुको|नहीं\s+नहीं\s+नहीं|कहां\s+है\s+कहां\s+है|बचाओ|\bbachao\b|\boh\s+no\b|\bno\s+no\s+no\b|\bwait\s+wait\b)", 2.3),
]
_COMPILED_RULES = [(cat, re.compile(rx, re.I | re.U), w) for cat, rx, w in _CAT_RULES]
_LAUGH_MARKER_RX = re.compile(r"\[(?:हंसी|हँसी|laughter|laughing)\]", re.I | re.U)
_SCREAM_MARKER_RX = re.compile(r"\[(?:चीख[^\]]*|scream[^\]]*)\]", re.I | re.U)
_FILLER_CHAT_RX = re.compile(r"(?:लाइक\s+मारो|सब्सक्राइब|subscribe|superchat|giveaway|member|ब्राइटनेस)", re.I | re.U)

# Compact scene keywords used to enrich non-AI fallback titles (concept -> display label)
_SCENE_TOPICS = (
    (r"airport|एयरपोर्ट", "at Airport"),
    (r"गार्ड|\bguard\b|security|सिक्योरिटी", "by Guard"),
    (r"clone\s*key|क्लोन\s*की|चाबी", "Clone Key"),
    (r"पुलिस|\bpolice\b|\bcops?\b", "& Police"),
    (r"रशियंस|russians?", "vs Russians"),
    (r"headshot|हेडशॉट", "Headshot"),
    (r"पानी|water|waterfall|असासिंस", "Water Fall"),
    (r"गाड़ी\s+ले\s+गए|stolen|चोरी", "Car Stolen"),
    (r"lamborghini|लैंबॉर्गिनी", "Lambo"),
    (r"impound", "Impounded"),
    (r"jail|जेल", "in Jail"),
)
_SCENE_TOPICS_RX = [(re.compile(rx, re.I | re.U), lbl) for rx, lbl in _SCENE_TOPICS]


def _panic_repeat_score(text: str) -> tuple[float, list[str]]:
    """Detect panic/excitement word repetitions like 'sorry sorry sorry' or 'अरे अरे अरे'."""
    norm = _norm_text(text).lower()
    words = _WORD_RX.findall(norm)
    if not words:
        return 0.0, []
    counts: dict[str, int] = {}
    consec: dict[str, int] = {}
    prev = ""
    run = 1
    for w in words:
        if w in _STOP_REPEAT_WORDS or w.isdigit():
            prev = ""
            run = 1
            continue
        counts[w] = counts.get(w, 0) + 1
        if w == prev:
            run += 1
            consec[w] = max(consec.get(w, 1), run)
        else:
            prev = w
            run = 1

    repeats: list[str] = []
    pts = 0.0
    for w, c in counts.items():
        r = consec.get(w, 1)
        if r >= 3 or c >= 4:
            repeats.append(f"{w} x{max(c, r)}")
            pts += 1.6 if r >= 3 else 1.2
        elif r == 2 and w in ("sorry", "सॉरी", "अरे", "are", "arey", "रुको", "ruko", "भागो", "bhago", "नहीं", "wait", "help"):
            repeats.append(f"{w} x2")
            pts += 0.9
    return min(4.5, pts), repeats[:4]


def _compact_snippet(cues: list[dict], max_chars: int = 360) -> str:
    """Join cues cleanly for AI prompt & human inspection, keeping [हंसी]/[चीख] intact."""
    parts: list[str] = []
    total = 0
    for c in cues:
        txt = _SCREAM_MARKER_RX.sub("[चीख]", str(c["text"]))
        txt = re.sub(r"\s+", " ", txt).strip()
        if not txt:
            continue
        if parts and txt == parts[-1]:
            continue
        parts.append(txt)
        total += len(txt) + 1
        if total >= max_chars:
            break
    out = " ".join(parts).strip()
    return out[:max_chars].strip()


def _max_signal_in_window(signals: list[dict], t0: float, t1: float, pad: float = 15.0) -> tuple[float, list[str]]:
    best = 0.0
    details: list[str] = []
    for s in signals:
        st = float(s.get("t") or 0.0)
        if t0 - pad <= st <= t1 + pad:
            val = float(s.get("strength") or 0.0)
            if val > best:
                best = val
            d = str(s.get("detail") or "").strip()
            if d and d not in details:
                details.append(d)
    return best, details[:2]


def _clip_window_for_center(center: float, onset: float, dur: float, pre_s: float = 14.0, post_s: float = 28.0) -> tuple[float, float]:
    """Build a 30-60s clip window starting 5-10s before trigger onset and ending on payoff."""
    start = max(0.0, onset - 8.0)
    end = max(start + 34.0, center + post_s)
    if end - start > 58.0:
        end = start + 56.0
    if dur > 0 and end > dur:
        end = dur
        if end - start < 32.0:
            start = max(0.0, end - 42.0)
    if end - start < 30.0 and dur >= 30.0:
        end = min(dur, start + 38.0)
    return round(start, 2), round(end, 2)


def score_candidate_1_to_10(cand: dict, ref_peak: float = 28.0) -> int:
    """Convert raw multi-signal candidate score into an expressive 1-10 integer."""
    raw = float(cand.get("raw_score") or 0.0)
    cats = len(cand.get("cat_scores") or {})
    hm = float(cand.get("heatmap") or 0.0)
    boost = (0.5 if cats >= 2 else 0.0) + (0.7 if hm >= 0.45 else 0.3 if hm >= 0.28 else 0.0)
    eff = max(0.0, raw + boost)
    denom = max(12.0, float(ref_peak or 28.0) * 1.06)
    scaled = 3.2 + 6.8 * min(1.0, eff / denom)
    return max(1, min(10, int(round(scaled))))


def calibrate_candidate_scores(candidates: list[dict]) -> list[dict]:
    """Calibrate batch candidate scores across 4-10 so picks have varied ratings (never flat 6)."""
    if not candidates:
        return candidates
    peak = max(
        max((float(c.get("raw_score") or 0.0) for c in candidates), default=12.0),
        12.0,
    )
    for c in candidates:
        c["score"] = score_candidate_1_to_10(c, ref_peak=peak)
    return candidates


def fallback_title_and_hook(cand: dict, game: str = "GTA 6", language: str = "hinglish") -> tuple[str, str, str]:
    """Generate a varied, specific <=50 char title, hook, and reason without AI."""
    cat = normalize_category(cand.get("category"))
    snippet = _norm_text(str(cand.get("snippet") or ""))
    matched_txt = _norm_text(" ".join(str(x) for x in (cand.get("matched_terms") or [])))
    search_txt = f"{snippet} {matched_txt}".strip()
    g = (game or "Game").strip()
    topic = ""
    for rx, lbl in _SCENE_TOPICS_RX:
        if rx.search(search_txt):
            topic = lbl
            break

    templates = {
        "getting_caught": (f"Caught {topic} 😂 {g}" if topic else f"Caught & Panicking 😂 {g}", "Caught red-handed and begging"),
        "mission_fail": (f"{topic} Mission Fail 💀 {g}" if topic else f"Disaster Mission Fail 💀 {g}", "Mission falls apart completely"),
        "accident": (f"Crazy Crash {topic} 🚨 {g}" if topic else f"Sudden Crash & Chaos 🚨 {g}", "Unexpected wreck triggers chaos"),
        "fight_action": (f"Insane Fight {topic} 🔥 {g}" if topic else f"All-Out Gunfight 🔥 {g}", "Intense combat erupts suddenly"),
        "funny": (f"{topic} Comedy Gold 😂 {g}" if topic else f"Hilarious {g} Moment 😂", "Streamer loses it laughing"),
        "panic": (f"{topic} Total Panic 😱 {g}" if topic else f"Total Panic Mode 😱 {g}", "Loud panic reaction and chaos"),
        "focus": (f"{(cand.get('matched_terms') or ['Wild'])[-1].title()} Moment 🔥 {g}", "Exactly the moment you asked for"),
    }
    title, hook = templates.get(cat, (f"Wild {g} Highlight 🔥", "Unexpected highlight moment"))
    title = re.sub(r"\s+", " ", title).strip()
    if len(title) > 50:
        title = title[:49].rstrip()
    if language.lower() == "hinglish" and has_devanagari(title):
        title = transliterate_to_hinglish(title)[:50].strip()

    reasons = []
    if cand.get("matched_terms"):
        reasons.append("matched " + ", ".join(cand["matched_terms"][:3]))
    if cand.get("laugh_count"):
        reasons.append(f"{cand['laugh_count']} laugh cue(s)")
    if cand.get("scream_count"):
        reasons.append(f"{cand['scream_count']} scream cue(s)")
    if cand.get("repeats"):
        reasons.append("panic repeat (" + cand["repeats"][0] + ")")
    if cand.get("heatmap", 0.0) >= 0.25:
        reasons.append(f"heatmap {cand['heatmap']:.2f}")
    if cand.get("audio_peak", 0.0) > 0:
        reasons.append("loud reaction")
    if cand.get("chat_peak", 0.0) > 0:
        reasons.append("chat spike")
    why = "; ".join(reasons) or f"Category: {cat}"
    return title, hook, why


def scan_transcript_candidates(
    cues: list[dict],
    dur: float,
    heatmap: list[dict] | None = None,
    audio_signals: list[dict] | None = None,
    chat_signals: list[dict] | None = None,
    window_s: float = 45.0,
    step_s: float = 15.0,
    top_candidates: int = 30,
    focus=None,
) -> list[dict]:
    """Scan transcript in ~45s sliding windows and fuse audio/chat/heatmap into ranked candidates."""
    heatmap = heatmap or []
    audio_signals = audio_signals or []
    chat_signals = chat_signals or []

    total_dur = max(
        float(dur or 0.0),
        max((c["end"] for c in cues), default=0.0),
        max((float(s.get("t") or 0.0) for s in audio_signals), default=0.0),
    )
    if total_dur <= 0:
        return []

    allowed = focus.categories if focus is not None else None
    strict = bool(focus is not None and focus.strict)
    raw_windows: list[dict] = []
    if cues:
        t0 = 0.0
        while t0 < total_dur:
            t1 = min(total_dur, t0 + window_s)
            win_cues = [c for c in cues if c["end"] >= t0 and c["start"] <= t1]
            if win_cues:
                joined = " ".join(c["text"] for c in win_cues)
                norm = _norm_text(joined)
                cat_scores: dict[str, float] = {}
                matched_terms: list[str] = []
                hit_times: list[float] = []

                # Per-cue rule scoring to anchor trigger onset accurately
                for c in win_cues:
                    cnorm = _norm_text(c["text"])
                    cue_hit = False
                    if focus is not None and focus.cue_mentions_custom(cnorm):
                        cue_hit = True
                    for cat, rx, w in _COMPILED_RULES:
                        if allowed is not None and cat not in allowed:
                            continue
                        m = rx.search(cnorm)
                        if m:
                            cue_hit = True
                            term = m.group(0).strip()
                            if term and term not in matched_terms:
                                matched_terms.append(term)
                            cat_scores[cat] = cat_scores.get(cat, 0.0) + w * 0.65
                    if cue_hit:
                        hit_times.append(float(c["start"]))

                # Also score whole window once per distinct rule so multi-word phrasing counts cleanly
                if focus is not None and focus.is_ignored(norm):
                    t0 += step_s
                    continue
                for cat, rx, w in _COMPILED_RULES:
                    if allowed is not None and cat not in allowed:
                        continue
                    matches = rx.findall(norm)
                    if matches:
                        # Cap repeated counts of the same pattern inside a single 45s window
                        cat_scores[cat] = cat_scores.get(cat, 0.0) + w * min(2.0, 0.8 + 0.35 * len(matches))

                laugh_cnt = len(_LAUGH_MARKER_RX.findall(norm)) if (allowed is None or "funny" in allowed) else 0
                scream_cnt = len(_SCREAM_MARKER_RX.findall(norm)) if (allowed is None or "panic" in allowed or "accident" in allowed) else 0
                if focus is not None:
                    c_pts, c_terms = focus.custom_hits(norm)
                    if c_pts:
                        cat_scores["focus"] = cat_scores.get("focus", 0.0) + c_pts
                        matched_terms = c_terms + [x for x in matched_terms if x not in c_terms]
                if scream_cnt > 0 and cat_scores.get("accident", 0.0) >= 4.0:
                    cat_scores["accident"] += 1.5
                rep_pts, repeats = _panic_repeat_score(norm)
                if allowed is not None and "panic" not in allowed:
                    rep_pts, repeats = 0.0, []
                if rep_pts > 0:
                    cat_scores["panic"] = cat_scores.get("panic", 0.0) + rep_pts * 0.7

                aud_peak, aud_det = _max_signal_in_window(audio_signals, t0, t1, pad=12.0)
                chat_peak, chat_det = _max_signal_in_window(chat_signals, t0, t1, pad=15.0)
                hm_val = heatmap_peak(heatmap, t0, t1)

                # Primary category: favor concrete story categories when panic co-occurs cleanly
                concrete = {k: v for k, v in cat_scores.items() if k != "panic" and v >= 1.8}
                if concrete:
                    primary = max(concrete.items(), key=lambda kv: kv[1])[0]
                elif cat_scores:
                    primary = max(cat_scores.items(), key=lambda kv: kv[1])[0]
                else:
                    primary = "panic"

                cat_sum = sum(sorted(cat_scores.values(), reverse=True)[:2])
                marker_pts = min(4.0, laugh_cnt * 1.4 + scream_cnt * 1.3)
                aud_pts = min(3.0, aud_peak * 1.2)
                chat_pts = min(3.5, chat_peak * 1.6)
                hm_pts = hm_val * 5.0

                penalty = 0.0
                if not concrete and laugh_cnt == 0 and scream_cnt == 0 and rep_pts == 0:
                    if _FILLER_CHAT_RX.search(norm):
                        penalty += 1.5
                    elif hm_val < 0.2:
                        penalty += 0.6

                raw_score = cat_sum + marker_pts + rep_pts + aud_pts + chat_pts + hm_pts - penalty
                focus_pts = cat_sum + marker_pts + rep_pts  # what you asked for; loud/chat/heatmap never count here
                if strict:
                    qualifies = focus_pts >= focus.min_score
                else:
                    qualifies = raw_score >= 1.5 and (cat_scores or laugh_cnt or scream_cnt or rep_pts or hm_val >= 0.30 or chat_peak >= 1.0)
                if qualifies:
                    onset = min(hit_times) if hit_times else float(win_cues[0]["start"])
                    mean_hit = (sum(hit_times) / len(hit_times)) if hit_times else (t0 + t1) / 2.0
                    # Anchor close to trigger onset while keeping the main reaction centered
                    center = onset + min(10.0, max(0.0, (mean_hit - onset) * 0.45))
                    win = _clip_window_for_center(center, onset, total_dur)
                    snippet = _compact_snippet(win_cues)
                    if has_devanagari(snippet):
                        rom = transliterate_to_hinglish(snippet)
                        # Preserve [हंसी] and [चीख] markers alongside Romanized snippet for clarity
                        rom = rom.replace("[hansi]", "[हंसी]").replace("[cheekh]", "[चीख]")
                    else:
                        rom = snippet

                    kinds = {primary}
                    if aud_peak > 0:
                        kinds.add("shout")
                    if chat_peak > 0:
                        kinds.add("chat")
                    if hm_val >= 0.25:
                        kinds.add("heatmap")

                    cand = {
                        "t": round(center, 1),
                        "onset": round(onset, 1),
                        "win": win,
                        "category": primary,
                        "cat_scores": cat_scores,
                        "kinds": kinds,
                        "matched_terms": matched_terms[:6],
                        "laugh_count": laugh_cnt,
                        "scream_count": scream_cnt,
                        "repeats": repeats,
                        "audio_peak": round(aud_peak, 2),
                        "chat_peak": round(chat_peak, 2),
                        "heatmap": round(hm_val, 3),
                        "raw_score": round(raw_score, 3),
                        "strength": round(raw_score, 3),
                        "focus_score": round(focus_pts, 2),
                        "snippet": snippet,
                        "snippet_hinglish": rom,
                        "detail": [*aud_det, *chat_det, *([f"heatmap {hm_val:.2f}"] if hm_val >= 0.2 else [])],
                    }
                    cand["score"] = score_candidate_1_to_10(cand)
                    raw_windows.append(cand)
            t0 += step_s

    # Add non-transcript fallback candidates (e.g. local files with no .vtt subs or strong standalone heatmap/chat)
    # Loud/chat-only spots are NOT moments when a brief is active (they only boosted matches above)
    for sig_list, default_cat in (() if strict else ((chat_signals, "funny"), (audio_signals, "panic"))):
        for s in sig_list:
            st = float(s.get("t") or 0.0)
            if any(abs(w["t"] - st) < 35.0 for w in raw_windows):
                continue
            val = float(s.get("strength") or 1.0)
            hm_val = heatmap_peak(heatmap, max(0.0, st - 20.0), min(total_dur, st + 20.0))
            raw_score = min(4.2, val * 1.35) + hm_val * 4.5
            win = _clip_window_for_center(st, st, total_dur)
            cand = {
                "t": round(st, 1),
                "onset": round(st, 1),
                "win": win,
                "category": default_cat,
                "cat_scores": {default_cat: val},
                "kinds": {s.get("kind") or "shout"},
                "matched_terms": [],
                "laugh_count": 0,
                "scream_count": 0,
                "repeats": [],
                "audio_peak": round(val if s.get("kind") == "shout" else 0.0, 2),
                "chat_peak": round(val if s.get("kind") in ("chat", "hype") else 0.0, 2),
                "heatmap": round(hm_val, 3),
                "raw_score": round(raw_score, 3),
                "strength": round(raw_score, 3),
                "snippet": str(s.get("detail") or ""),
                "snippet_hinglish": str(s.get("detail") or ""),
                "detail": [str(s.get("detail") or "")],
            }
            cand["score"] = score_candidate_1_to_10(cand)
            raw_windows.append(cand)

    # Add standalone heatmap peak candidates when transcript cues produced little/no coverage (and not custom-brief blocked)
    allow_hm_peaks = bool(heatmap) and (not strict or not focus.from_brief) and len(raw_windows) < 4
    if allow_hm_peaks:
        for b in sorted(heatmap, key=lambda x: -float(x.get("value") or 0.0))[:12]:
            val = float(b.get("value") or 0.0)
            if val < 0.30:
                continue
            st = (float(b["start_time"]) + float(b["end_time"])) / 2.0
            if any(abs(w["t"] - st) < 45.0 for w in raw_windows):
                continue
            win = _clip_window_for_center(st, max(0.0, st - 6.0), total_dur)
            raw_score = 3.0 + val * 6.5
            cand = {
                "t": round(st, 1),
                "onset": round(max(0.0, st - 6.0), 1),
                "win": win,
                "category": "funny",
                "cat_scores": {"funny": val * 4.0},
                "kinds": {"heatmap"},
                "matched_terms": ["most replayed"],
                "laugh_count": 0,
                "scream_count": 0,
                "repeats": [],
                "audio_peak": 0.0,
                "chat_peak": 0.0,
                "heatmap": round(val, 3),
                "raw_score": round(raw_score, 3),
                "strength": round(raw_score, 3),
                "snippet": f"Most-replayed peak ({val:.0%})",
                "snippet_hinglish": f"Most-replayed peak ({val:.0%})",
                "detail": [f"heatmap {val:.2f}"],
            }
            cand["score"] = score_candidate_1_to_10(cand)
            raw_windows.append(cand)

    # Collapse overlapping sliding windows (within 48s) keeping highest raw_score
    raw_windows.sort(key=lambda c: -c["raw_score"])
    merged: list[dict] = []
    for c in raw_windows:
        if any(abs(m["t"] - c["t"]) < 48.0 for m in merged):
            continue
        merged.append(c)

    # Keep top candidates while reserving timeline coverage across the whole VOD
    calibrate_candidate_scores(merged)
    if len(merged) <= top_candidates:
        return merged
    selected = select_diverse_moments(merged, total_dur, top_n=top_candidates, min_gap=60.0, max_per_category=top_candidates if (focus is not None and focus.from_brief) else max(4, top_candidates // 2))
    return calibrate_candidate_scores(selected)


def select_diverse_moments(
    candidates: list[dict],
    dur: float,
    top_n: int = 8,
    min_gap: float = 90.0,
    max_per_category: int = 2,
) -> list[dict]:
    """Select top_n non-overlapping moments spread across the VOD with per-category diversity."""
    if not candidates or top_n <= 0:
        return []
    ranked = sorted(
        candidates,
        key=lambda c: (-float(c.get("score") or 0.0), -float(c.get("raw_score") or c.get("strength") or 0.0)),
    )
    total_dur = max(float(dur or 0.0), max((float(c.get("t") or 0.0) for c in ranked), default=1.0), 1.0)
    n_bins = 3 if total_dur >= 600 else 2
    bin_w = total_dur / n_bins

    chosen: list[dict] = []
    cat_counts: dict[str, int] = {}
    used_bins: set[int] = set()

    def _can_pick(cand: dict, cat_cap: int) -> bool:
        t = float(cand.get("t") or 0.0)
        cat = normalize_category(cand.get("category"))
        if any(abs(t - float(x.get("t") or 0.0)) < min_gap for x in chosen):
            return False
        if cat_counts.get(cat, 0) >= cat_cap:
            return False
        return True

    def _add(cand: dict):
        cat = normalize_category(cand.get("category"))
        chosen.append(cand)
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        b = min(n_bins - 1, max(0, int(float(cand.get("t") or 0.0) // bin_w)))
        used_bins.add(b)

    def _effective_rank_key(cand: dict) -> float:
        cat = normalize_category(cand.get("category"))
        novelty_bonus = 3.0 if cat_counts.get(cat, 0) == 0 else (0.0 if cat_counts.get(cat, 0) == 1 else -4.0)
        return float(cand.get("raw_score") or cand.get("strength") or (float(cand.get("score") or 5.0) * 3.0)) + novelty_bonus

    # Pass 1: guarantee coverage across Early / Mid / Late VOD segments
    bin_indices = sorted(
        range(n_bins),
        key=lambda b: max(
            (float(c.get("raw_score") or c.get("strength") or float(c.get("score") or 0.0))
             for c in ranked if b * bin_w <= float(c.get("t") or 0.0) < (b + 1) * bin_w + 1e-6),
            default=-1.0,
        ),
        reverse=True,
    )

    for b in bin_indices:
        if len(chosen) >= top_n:
            break
        if b in used_bins:
            continue
        b_start, b_end = b * bin_w, (b + 1) * bin_w + 1e-6
        in_bin = [c for c in ranked if b_start <= float(c.get("t") or 0.0) < b_end and _can_pick(c, max_per_category)]
        if in_bin:
            _add(max(in_bin, key=_effective_rank_key))

    # Pass 2: fill remaining slots globally by combined score + unused-category preference
    while len(chosen) < top_n:
        avail = [c for c in ranked if c not in chosen and _can_pick(c, max_per_category)]
        if not avail:
            break
        _add(max(avail, key=_effective_rank_key))

    # Pass 3: if strict max_per_category left slots empty, fill best remaining with min_gap
    if len(chosen) < top_n:
        for c in ranked:
            if len(chosen) >= top_n:
                break
            if c not in chosen and _can_pick(c, top_n):
                _add(c)

    return sorted(chosen, key=lambda c: (-float(c.get("score") or 0.0), -float(c.get("raw_score") or 0.0), float(c.get("t") or 0.0)))
