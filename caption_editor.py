"""Local Video Caption & Voice-Over Editor (Streamlit UI) inside Stream Clipper.

Run with:
    streamlit run caption_editor.py
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from stream_clipper.config import BASE, DATA, load_config
from stream_clipper.script_parser import parse_script, validate_rows
from stream_clipper.studio_render import (
    ai_shorten_rows_to_fit,
    auto_adjust_timings,
    detect_ffmpeg,
    probe_video,
    render_caption_video,
)
from stream_clipper.subtitles_ass import build_srt

st.set_page_config(page_title="Stream Clipper — Caption & Voice-Over Studio", layout="wide")

STUDIO_DIR = DATA / "caption_studio"
STUDIO_DIR.mkdir(parents=True, exist_ok=True)


def _default_handle() -> str:
    try:
        return str(load_config().stream.handle or "@yourhandle")
    except Exception:
        return "@yourhandle"


def _init_state():
    defaults = {
        "rows": [
            {"start": 0.0, "end": 5.0, "text": "Wait until you see what happens next!"},
            {"start": 5.5, "end": 11.0, "text": "Nobody expected that clutch move at the end."},
        ],
        "script_text": (
            "0:00 - 0:05 | Wait until you see what happens next!\n"
            "0:05.5 - 0:11 | Nobody expected that clutch move at the end.\n"
        ),
        "style": {
            "font": "Arial Black",
            "size": 58,
            "color": "#FFFFFF",
            "outline_color": "#000000",
            "outline": 4.0,
            "shadow": 2.0,
            "bg_box": False,
            "position": "bottom",
            "animation": "pop",
            "watermark_text": _default_handle(),
            "watermark_corner": "top-right",
            "watermark_bg": True,
            "cta_text": "Like, Share & Subscribe!",
            "cta_seconds": 3.5,
        },
        "crf": 19,
        "enable_voiceover": False,
        "voice_engine": "edge-tts",
        "voice_name": "en-IN-PrabhatNeural",
        "orig_volume": 0.35,
        "preview_bytes": None,
        "export_bytes": None,
        "export_srt": "",
        "export_name": "captioned_video.mp4",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _set_rows(new_rows: list[dict]):
    st.session_state["rows"] = new_rows
    st.session_state.pop("caption_table", None)


def _save_upload(uploaded, prefix: str) -> Path:
    data = uploaded.getvalue()
    digest = hashlib.sha1(data[:65536] + str(len(data)).encode()).hexdigest()[:10]
    ext = Path(uploaded.name).suffix.lower() or ".mp4"
    dest = STUDIO_DIR / f"{prefix}_{digest}{ext}"
    if not dest.exists():
        dest.write_bytes(data)
    return dest


def main():
    _init_state()
    st.title("Caption & Voice-Over Studio")
    st.caption("Upload a video, paste timestamped lines, style burned-in ASS captions, optionally add fitted AI voice-over, preview 5-10s, and export MP4 + SRT.")

    _, _, ff_err = detect_ffmpeg()
    if ff_err:
        st.error(ff_err)
        st.stop()

    # ---- Sidebar: Project Save/Load, Style, Voice-Over, Watermark, CTA
    with st.sidebar:
        st.header("Project")
        proj_up = st.file_uploader("Load project (.json)", type=["json"], key="proj_loader")
        if proj_up is not None and st.button("Apply loaded project", use_container_width=True):
            try:
                loaded = json.loads(proj_up.getvalue().decode("utf-8"))
                st.session_state["script_text"] = str(loaded.get("script_text") or "")
                _set_rows(list(loaded.get("rows") or []))
                if isinstance(loaded.get("style"), dict):
                    st.session_state["style"].update(loaded["style"])
                for k in ("crf", "enable_voiceover", "voice_engine", "voice_name", "orig_volume"):
                    if k in loaded:
                        st.session_state[k] = loaded[k]
                st.success("Project loaded!")
                st.rerun()
            except Exception as e:
                st.error(f"Invalid project JSON: {e}")

        project_blob = json.dumps({
            "script_text": st.session_state["script_text"],
            "rows": st.session_state["rows"],
            "style": st.session_state["style"],
            "crf": st.session_state["crf"],
            "enable_voiceover": st.session_state["enable_voiceover"],
            "voice_engine": st.session_state["voice_engine"],
            "voice_name": st.session_state["voice_name"],
            "orig_volume": st.session_state["orig_volume"],
        }, ensure_ascii=False, indent=2)
        st.download_button("Save project (.json)", data=project_blob, file_name="caption_project.json",
                           mime="application/json", use_container_width=True)

        st.divider()
        st.header("Caption Style")
        s = st.session_state["style"]
        fonts = ["Arial Black", "Arial", "Impact", "Segoe UI", "Verdana", "Comic Sans MS"]
        s["font"] = st.selectbox("Font", fonts, index=fonts.index(s["font"]) if s["font"] in fonts else 0)
        s["size"] = st.slider("Font size", 28, 110, int(s["size"]))
        c1, c2 = st.columns(2)
        s["color"] = c1.color_picker("Text color", s["color"])
        s["outline_color"] = c2.color_picker("Outline color", s["outline_color"])
        s["outline"] = st.slider("Outline", 0.0, 12.0, float(s["outline"]), 0.5)
        s["shadow"] = st.slider("Shadow", 0.0, 10.0, float(s["shadow"]), 0.5)
        s["bg_box"] = st.checkbox("Background box behind text", value=bool(s["bg_box"]))
        positions = ["bottom", "middle", "top"]
        s["position"] = st.selectbox("Position", positions, index=positions.index(s["position"]) if s["position"] in positions else 0)
        anims = ["pop", "fade", "none"]
        s["animation"] = st.selectbox("Animation", anims, index=anims.index(s["animation"]) if s["animation"] in anims else 0)
        st.session_state["crf"] = st.slider("Export quality (CRF, lower = sharper)", 18, 20, int(st.session_state["crf"]))

        st.divider()
        st.header("Voice-Over (Optional)")
        st.session_state["enable_voiceover"] = st.checkbox("Generate speech from lines", value=bool(st.session_state["enable_voiceover"]))
        engines = ["edge-tts", "offline"]
        st.session_state["voice_engine"] = st.selectbox(
            "TTS engine", engines,
            index=engines.index(st.session_state["voice_engine"]) if st.session_state["voice_engine"] in engines else 0,
            help="edge-tts uses natural online Microsoft voices (falls back to offline Windows voice if offline).",
        )
        voices = [
            "en-IN-PrabhatNeural",
            "en-IN-NeerjaNeural",
            "hi-IN-MadhurNeural",
            "hi-IN-SwaraNeural",
            "en-US-AndrewNeural",
            "en-US-AriaNeural",
        ]
        st.session_state["voice_name"] = st.selectbox(
            "Voice", voices,
            index=voices.index(st.session_state["voice_name"]) if st.session_state["voice_name"] in voices else 0,
        )
        st.session_state["orig_volume"] = st.slider("Original video audio volume (0 = mute)", 0.0, 1.0, float(st.session_state["orig_volume"]), 0.05)

        st.divider()
        st.header("Watermark & End CTA")
        s["watermark_text"] = st.text_input("Corner text watermark (blank = none)", value=s.get("watermark_text", ""))
        corners = ["top-right", "top-left", "bottom-right", "bottom-left"]
        s["watermark_corner"] = st.selectbox("Watermark corner", corners, index=corners.index(s["watermark_corner"]) if s["watermark_corner"] in corners else 0)
        s["watermark_bg"] = st.checkbox("Opaque badge behind text watermark", value=bool(s.get("watermark_bg", True)))
        wm_img_up = st.file_uploader("Optional image watermark (PNG/JPG)", type=["png", "jpg", "jpeg", "webp"])
        wm_scale = st.slider("Image watermark width (%)", 8, 40, 18)
        wm_opacity = st.slider("Image watermark opacity", 0.2, 1.0, 0.95, 0.05)
        s["cta_text"] = st.text_input("End-screen CTA (blank = none)", value=s.get("cta_text", ""))
        s["cta_seconds"] = st.slider("Show CTA for last N seconds", 0.0, 8.0, float(s.get("cta_seconds", 3.5)), 0.5)

    # ---- Step 1: Video Upload
    st.subheader("1. Upload Video")
    video_up = st.file_uploader("Choose an MP4 (or MOV/MKV/WEBM) video", type=["mp4", "mov", "mkv", "webm"])
    video_path: Path | None = None
    video_meta: dict | None = None

    if video_up is not None:
        try:
            video_path = _save_upload(video_up, "src")
            video_meta = probe_video(video_path)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Resolution", f"{video_meta['width']}x{video_meta['height']}")
            m2.metric("Duration", f"{video_meta['duration']:.1f} s")
            m3.metric("Frame Rate", f"{video_meta['fps']} fps")
            m4.metric("Original Audio", "Present" if video_meta["has_audio"] else "Missing (silent)")
            if not video_meta["has_audio"]:
                st.info("This video has no audio track. Captions and optional voice-over will still export cleanly.")
        except Exception as e:
            st.error(f"Could not read video: {e}")
            video_path = None

    # ---- Step 2: Script Input & Editable Table
    st.subheader("2. Paste Script & Edit Timings")
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.session_state["script_text"] = st.text_area(
            "Supported formats: `0:00 - 0:11 | text`, `0:12-0:23 | text`, `00:24 - 00:36 text`, `0:38 | text`",
            value=st.session_state["script_text"],
            height=160,
        )
    with col_b:
        st.write("")
        st.write("")
        if st.button("Parse script into table", type="primary", use_container_width=True):
            dur = video_meta["duration"] if video_meta else None
            rows, errs = parse_script(st.session_state["script_text"], video_duration=dur)
            if errs:
                for err in errs:
                    st.error(err)
            if rows:
                _set_rows(rows)
                st.success(f"Parsed {len(rows)} caption lines.")
                st.rerun()
        sample_file = BASE / "sample_script.txt"
        if sample_file.exists() and st.button("Load sample script", use_container_width=True):
            st.session_state["script_text"] = sample_file.read_text(encoding="utf-8")
            dur = video_meta["duration"] if video_meta else None
            rows, _ = parse_script(st.session_state["script_text"], video_duration=dur)
            if rows:
                _set_rows(rows)
            st.rerun()

    df = pd.DataFrame(st.session_state["rows"] or [{"start": 0.0, "end": 3.0, "text": ""}])
    edited_df = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "start": st.column_config.NumberColumn("Start (s)", min_value=0.0, step=0.1, format="%.2f"),
            "end": st.column_config.NumberColumn("End (s)", min_value=0.0, step=0.1, format="%.2f"),
            "text": st.column_config.TextColumn("Caption / Spoken Text", width="large"),
        },
        key="caption_table",
    )
    current_rows = edited_df.dropna(how="all").to_dict("records")
    st.session_state["rows"] = current_rows

    fit_c1, fit_c2, _ = st.columns([1, 1, 2])
    if fit_c1.button("Auto-adjust timings", use_container_width=True, help="Keep your words and expand/shift timestamps so 1.0x voiceover fits cleanly."):
        with st.spinner("Measuring voice durations and adjusting timestamps..."):
            try:
                work = STUDIO_DIR / f"fit_{int(time.time() * 1000)}"
                new_rows, n_changed = auto_adjust_timings(
                    current_rows, work,
                    voice=st.session_state["voice_name"],
                    engine=st.session_state["voice_engine"],
                    video_duration=video_meta["duration"] if video_meta else None,
                )
                _set_rows(new_rows)
                st.session_state["fit_notice"] = f"Adjusted timings on {n_changed} line(s) for natural 1.0x speech."
                st.rerun()
            except Exception as e:
                st.error(f"Could not auto-adjust timings: {e}")
    if fit_c2.button("AI shorten to fit", use_container_width=True, help="Keep your timestamps fixed and shorten long lines using Gemini or local qwen2.5:3b."):
        with st.spinner("Checking voice lengths and shortening long lines with AI..."):
            try:
                work = STUDIO_DIR / f"shorten_{int(time.time() * 1000)}"
                new_rows, n_short = ai_shorten_rows_to_fit(
                    current_rows, work,
                    voice=st.session_state["voice_name"],
                    engine=st.session_state["voice_engine"],
                )
                _set_rows(new_rows)
                st.session_state["fit_notice"] = (
                    f"Shortened {n_short} line(s) to fit their time slots." if n_short
                    else "All lines already fit inside their time slots!"
                )
                st.rerun()
            except Exception as e:
                st.error(f"Could not AI-shorten lines: {e}")

    if st.session_state.get("fit_notice"):
        st.success(st.session_state.pop("fit_notice"))

    warnings = validate_rows(current_rows, video_duration=video_meta["duration"] if video_meta else None)
    for w in warnings:
        st.warning(w)

    # ---- Step 3: Preview & Export
    st.subheader("3. Preview & Export")
    if video_path is None or video_meta is None:
        st.info("Upload a video above to enable Preview and Export.")
        return

    wm_img_path = _save_upload(wm_img_up, "wm") if wm_img_up is not None else None
    max_dur = max(1.0, float(video_meta["duration"]))

    p_col1, p_col2, p_col3 = st.columns([1, 1, 2])
    p_start = p_col1.number_input("Preview start (s)", min_value=0.0, max_value=max(0.0, max_dur - 1.0), value=0.0, step=0.5)
    p_len = p_col2.slider("Preview length (s)", 5, 10, min(7, max(5, int(max_dur))))

    with p_col3:
        st.write("")
        b_prev, b_exp = st.columns(2)
        if b_prev.button("Preview 5-10s", use_container_width=True):
            with st.spinner("Rendering quick preview..."):
                try:
                    work = STUDIO_DIR / f"preview_{int(time.time() * 1000)}"
                    out_prev = work / "preview.mp4"
                    render_caption_video(
                        video_path, current_rows, st.session_state["style"], out_prev, work,
                        crf=st.session_state["crf"],
                        enable_voiceover=st.session_state["enable_voiceover"],
                        voice_name=st.session_state["voice_name"],
                        voice_engine=st.session_state["voice_engine"],
                        orig_volume=st.session_state["orig_volume"],
                        watermark_image=wm_img_path,
                        watermark_opacity=wm_opacity,
                        watermark_scale_pct=wm_scale,
                        preview_start=p_start,
                        preview_duration=float(p_len),
                    )
                    st.session_state["preview_bytes"] = out_prev.read_bytes()
                    st.success("Preview ready!")
                except Exception as e:
                    st.error(f"Preview failed: {e}")

        if b_exp.button("Export Final MP4 + SRT", type="primary", use_container_width=True):
            with st.spinner("Rendering full video (preserving original resolution & FPS)..."):
                try:
                    work = STUDIO_DIR / f"export_{int(time.time() * 1000)}"
                    out_mp4 = work / f"{Path(video_up.name).stem}_captioned.mp4"
                    render_caption_video(
                        video_path, current_rows, st.session_state["style"], out_mp4, work,
                        crf=st.session_state["crf"],
                        enable_voiceover=st.session_state["enable_voiceover"],
                        voice_name=st.session_state["voice_name"],
                        voice_engine=st.session_state["voice_engine"],
                        orig_volume=st.session_state["orig_volume"],
                        watermark_image=wm_img_path,
                        watermark_opacity=wm_opacity,
                        watermark_scale_pct=wm_scale,
                    )
                    st.session_state["export_bytes"] = out_mp4.read_bytes()
                    st.session_state["export_name"] = out_mp4.name
                    st.session_state["export_srt"] = build_srt(current_rows, st.session_state["style"], video_meta["duration"])
                    st.success("Export complete!")
                except Exception as e:
                    st.error(f"Export failed: {e}")

    v_left, v_right = st.columns(2)
    with v_left:
        if st.session_state["preview_bytes"]:
            st.markdown("**Preview Clip**")
            st.video(st.session_state["preview_bytes"])
    with v_right:
        if st.session_state["export_bytes"]:
            st.markdown("**Final Export**")
            st.video(st.session_state["export_bytes"])
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download MP4",
                data=st.session_state["export_bytes"],
                file_name=st.session_state["export_name"],
                mime="video/mp4",
                use_container_width=True,
            )
            d2.download_button(
                "Download SRT",
                data=st.session_state["export_srt"],
                file_name=f"{Path(st.session_state['export_name']).stem}.srt",
                mime="text/plain",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
