"""Timestamped script parser and timing/length validator for Caption Studio."""
from __future__ import annotations

import re

# Matches timestamps like 0:11, 00:24, 1:02:05, or 12.5
_TS_PART = r"(?:\d+(?::\d{1,2}){1,2}|\d+)(?:\.\d+)?"
_RANGE_RE = re.compile(rf"^\s*({_TS_PART})\s*[-–—]+\s*({_TS_PART})\s*(?:\|\s*)?(.+?)\s*$")
_SINGLE_RE = re.compile(rf"^\s*({_TS_PART})\s*(?:\|\s*|\s+)(.+?)\s*$")


def parse_timestamp(token: str) -> float:
    """Convert M:SS, H:MM:SS, or seconds string into float seconds."""
    s = (token or "").strip()
    if not s:
        raise ValueError("empty timestamp")
    parts = s.split(":")
    if len(parts) == 1:
        val = float(parts[0])
        if val < 0:
            raise ValueError(f"negative timestamp: {s}")
        return round(val, 3)
    if len(parts) == 2:
        m, sec = int(parts[0]), float(parts[1])
        if m < 0 or sec < 0 or sec >= 60:
            raise ValueError(f"invalid MM:SS timestamp: {s}")
        return round(m * 60 + sec, 3)
    if len(parts) == 3:
        h, m, sec = int(parts[0]), int(parts[1]), float(parts[2])
        if h < 0 or m < 0 or m >= 60 or sec < 0 or sec >= 60:
            raise ValueError(f"invalid H:MM:SS timestamp: {s}")
        return round(h * 3600 + m * 60 + sec, 3)
    raise ValueError(f"unrecognized timestamp: {s}")


def format_timestamp(seconds: float) -> str:
    """Format float seconds as M:SS (or M:SS.d when fractional)."""
    sec = max(0.0, float(seconds))
    m = int(sec // 60)
    rem = sec - m * 60
    if abs(rem - round(rem)) < 0.05:
        s_int = int(round(rem))
        if s_int == 60:
            m += 1
            s_int = 0
        return f"{m}:{s_int:02d}"
    return f"{m}:{rem:05.2f}"


def parse_script(raw_text: str, video_duration: float | None = None) -> tuple[list[dict], list[str]]:
    """Parse pasted script lines into [{start, end, text}, ...] and line-level parse errors.

    Supported formats:
      0:00 - 0:11 | Line text here
      0:12-0:23 | Line text here
      00:24 - 00:36 Line text here
      0:38 | Line text
    """
    parsed: list[dict] = []
    errors: list[str] = []

    for lineno, raw_line in enumerate((raw_text or "").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m_range = _RANGE_RE.match(line)
        if m_range:
            t1, t2, text = m_range.groups()
            try:
                start = parse_timestamp(t1)
                end = parse_timestamp(t2)
                parsed.append({"start": start, "end": end, "text": text.strip()})
            except ValueError as e:
                errors.append(f"Line {lineno}: {e} -> {line}")
            continue

        m_single = _SINGLE_RE.match(line)
        if m_single:
            t1, text = m_single.groups()
            try:
                start = parse_timestamp(t1)
                parsed.append({"start": start, "end": None, "text": text.strip()})
            except ValueError as e:
                errors.append(f"Line {lineno}: {e} -> {line}")
            continue

        errors.append(f"Line {lineno}: could not find a valid timestamp -> {line}")

    # Fill end times for single-timestamp lines using the next line's start (or video end).
    for i, row in enumerate(parsed):
        if row["end"] is None:
            if i + 1 < len(parsed):
                next_start = parsed[i + 1]["start"]
                row["end"] = round(next_start if next_start > row["start"] else row["start"] + 3.0, 2)
            elif video_duration and video_duration > row["start"]:
                row["end"] = round(video_duration, 2)
            else:
                row["end"] = round(row["start"] + 4.0, 2)

    return parsed, errors


def validate_rows(rows: list[dict], video_duration: float | None = None) -> list[str]:
    """Return human-friendly warnings for overlaps, out-of-bounds times, or cramped text."""
    warnings: list[str] = []
    if not rows:
        return ["No caption lines yet. Paste a script or add rows in the table."]

    clean: list[tuple[int, float, float, str]] = []
    for idx, r in enumerate(rows, start=1):
        try:
            start = float(r.get("start", 0.0))
            end = float(r.get("end", 0.0))
        except (TypeError, ValueError):
            warnings.append(f"Row {idx}: start/end must be numbers.")
            continue
        text = str(r.get("text") or "").strip()
        if start < 0:
            warnings.append(f"Row {idx}: start time ({start:.2f}s) cannot be negative.")
        if end <= start:
            warnings.append(f"Row {idx}: end time ({end:.2f}s) must be greater than start ({start:.2f}s).")
        if not text:
            warnings.append(f"Row {idx}: caption text is empty.")
        if video_duration and video_duration > 0:
            if start >= video_duration:
                warnings.append(f"Row {idx}: starts at {start:.1f}s, past the video length ({video_duration:.1f}s).")
            elif end > video_duration + 0.05:
                warnings.append(f"Row {idx}: ends at {end:.1f}s, past the video length ({video_duration:.1f}s).")
        dur = end - start
        if dur > 0 and text:
            cps = len(text) / dur
            if cps > 22.0 or (len(text) > 95 and dur < 3.5):
                warnings.append(
                    f"Row {idx}: {len(text)} chars in {dur:.1f}s (~{cps:.0f} chars/s) may read or speak too fast."
                )
        clean.append((idx, start, end, text))

    ordered = sorted(clean, key=lambda x: (x[1], x[2]))
    for a, b in zip(ordered, ordered[1:]):
        if b[1] < a[2] - 0.01:
            warnings.append(
                f"Overlap: Row {a[0]} ({a[1]:.1f}s-{a[2]:.1f}s) overlaps Row {b[0]} ({b[1]:.1f}s-{b[2]:.1f}s)."
            )
    return warnings
