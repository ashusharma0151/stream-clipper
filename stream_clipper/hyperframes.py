"""HeyGen HyperFrames HTML/GSAP composition exporter, Studio preview, and MP4 renderer."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from .config import BASE
from .media import probe_duration, run
from .state import log


def find_hyperframes() -> list[str]:
    local_bin = BASE / "node_modules" / ".bin" / ("hyperframes.cmd" if os.name == "nt" else "hyperframes")
    if local_bin.exists():
        return [str(local_bin)]
    exe = shutil.which("hyperframes")
    if exe:
        return [exe]
    npx = shutil.which("npx.cmd" if os.name == "nt" else "npx")
    if npx:
        return [npx, "--yes", "hyperframes@0.10.15"]
    raise RuntimeError("HyperFrames CLI not found. Install Node.js 22+ and run 'npm install' in the Stream Clipper folder.")


def _word_groups(words: list[dict], cs: float, ce: float, per_group: int) -> list[dict]:
    clipped = [w for w in words if float(w["end"]) > cs and float(w["start"]) < ce]
    groups = []
    n = max(1, per_group)
    for i in range(0, len(clipped), n):
        grp = clipped[i:i + n]
        start = max(0.0, float(grp[0]["start"]) - cs)
        end = min(max(0.1, ce - cs), float(grp[-1]["end"]) - cs + 0.18)
        groups.append({
            "start": round(start, 3),
            "end": round(max(start + 0.12, end), 3),
            "words": [
                {"text": str(w["text"]), "s": round(max(0.0, float(w["start"]) - cs), 3), "e": round(max(0.05, float(w["end"]) - cs), 3)}
                for w in grp
            ],
        })
    return groups


def _link_asset(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_hyperframes_project(cfg, d: Path, meta: dict, words: list[dict]) -> Path:
    """Create/refresh a self-contained HyperFrames HTML+GSAP project under d / 'hyperframes'."""
    hf_dir = d / "hyperframes"
    assets_dir = hf_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    _link_asset(d / "raw.mp4", assets_dir / "raw.mp4")

    cs = float(meta.get("cut_start") or 0.0)
    ce = float(meta.get("cut_end") or meta.get("raw_dur") or 30.0)
    dur = max(0.5, round(ce - cs, 3))
    groups = _word_groups(words, cs, ce, cfg.captions.words_per_group)
    hl = "#" + cfg.captions.highlight.lstrip("#")
    title = html.escape(str(meta.get("title") or cfg.stream.game))
    handle = html.escape(str(cfg.stream.handle or ""))
    game = html.escape(str(cfg.stream.game or ""))

    voice_wav = d / "voice_track.wav"
    voice_tag = ""
    vid_vol = "1"
    if voice_wav.exists():
        _link_asset(voice_wav, assets_dir / "voice_track.wav")
        vdur = max(0.2, round(probe_duration(voice_wav), 3))
        delay = round(float(cfg.voice.delay_seconds), 3)
        vid_vol = "0.55"
        voice_tag = f'<audio id="voiceover-audio" class="clip" src="assets/voice_track.wav" data-start="{delay}" data-duration="{vdur}" data-volume="1.25" data-track-index="1"></audio>'

    (hf_dir / "hyperframes.json").write_text(json.dumps({
        "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
        "paths": {"blocks": "compositions", "components": "compositions/components", "assets": "assets"},
        "media": {"autoProxy": False},
    }, indent=2), encoding="utf-8")
    (hf_dir / "package.json").write_text(json.dumps({
        "name": f"clip-{meta['id']}", "private": True, "type": "module",
        "scripts": {"dev": "hyperframes preview", "check": "hyperframes check", "render": "hyperframes render"},
    }, indent=2), encoding="utf-8")
    (hf_dir / "meta.json").write_text(json.dumps({"id": meta["id"], "name": meta.get("title") or meta["id"]}, indent=2), encoding="utf-8")

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=1080, height=1920" />
  <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    html, body {{ width: 1080px; height: 1920px; overflow: hidden; background: radial-gradient(circle at 50% 45%, #162033 0%, #07090f 75%); font-family: Arial, sans-serif; }}
    #root {{ position: relative; width: 1080px; height: 1920px; overflow: hidden; }}
    .fg-main {{ position: absolute; left: 0; top: 50%; width: 1080px; transform: translateY(-50%); object-fit: contain; z-index: 2; border-radius: 8px; box-shadow: 0 24px 60px rgba(0,0,0,0.65); }}
    .top-tag {{ position: absolute; top: 110px; left: 50%; transform: translateX(-50%); z-index: 4; background: rgba(10,14,22,0.82); color: #fff; padding: 14px 28px; border-radius: 999px; font-size: 36px; font-weight: 800; letter-spacing: 0.02em; border: 2px solid rgba(255,255,255,0.2); }}
    .title-card {{ position: absolute; top: 195px; left: 64px; right: 64px; z-index: 4; text-align: center; color: #fff; font-size: 46px; font-weight: 900; text-shadow: 0 4px 18px rgba(0,0,0,0.9); }}
    .captions {{ position: absolute; bottom: 380px; left: 60px; right: 60px; z-index: 5; text-align: center; display: flex; flex-wrap: wrap; justify-content: center; gap: 14px; }}
    .word {{ font-size: 74px; font-weight: 900; color: #ffffff; text-shadow: 0 5px 0 #000, -3px -3px 0 #000, 3px -3px 0 #000, -3px 3px 0 #000, 3px 3px 0 #000; display: inline-block; }}
    .word.active {{ color: {hl}; transform: scale(1.1); }}
    .handle {{ position: absolute; bottom: 250px; left: 0; right: 0; z-index: 4; text-align: center; color: rgba(255,255,255,0.85); font-size: 36px; font-weight: 700; text-shadow: 0 3px 10px rgba(0,0,0,0.9); }}
  </style>
</head>
<body>
  <div id="root" data-composition-id="main" data-start="0" data-duration="{dur}" data-width="1080" data-height="1920">
    <video id="main-video" class="clip fg-main" src="assets/raw.mp4" data-start="0" data-duration="{dur}" data-media-start="{cs}" data-has-audio="true" data-volume="{vid_vol}" data-track-index="0"></video>
    {voice_tag}
    <div id="game-tag" class="clip top-tag" data-start="0" data-duration="{min(3.5, dur)}" data-track-index="2">{game}</div>
    <div id="title-card" class="clip title-card" data-start="0" data-duration="{min(3.5, dur)}" data-track-index="2">{title}</div>
    <div id="captions" class="clip captions" data-start="0" data-duration="{dur}" data-track-index="3"></div>
    <div id="handle" class="clip handle" data-start="0" data-duration="{dur}" data-track-index="4">{handle}</div>
  </div>
  <script>
    const GROUPS = {json.dumps(groups, ensure_ascii=False)};
    const capEl = document.getElementById("captions");
    const tl = gsap.timeline({{ paused: true }});
    tl.fromTo("#title-card", {{ opacity: 0, y: -24 }}, {{ opacity: 1, y: 0, duration: 0.35, ease: "power3.out" }}, 0);
    tl.to("#title-card", {{ opacity: 0, duration: 0.3 }}, {max(0.5, min(3.2, dur - 0.3))});
    GROUPS.forEach((g) => {{
      tl.add(() => {{
        capEl.innerHTML = g.words.map((w, idx) => `<span class="word" data-i="${{idx}}">${{w.text.replace(/</g, "&lt;")}}</span>`).join(" ");
      }}, g.start);
      g.words.forEach((w, idx) => {{
        tl.add(() => {{
          capEl.querySelectorAll(".word").forEach((el, j) => el.classList.toggle("active", j === idx));
        }}, w.s);
      }});
      tl.add(() => {{ capEl.innerHTML = ""; }}, g.end);
    }});
    window.__timelines = window.__timelines || {{}};
    window.__timelines["main"] = tl;
    tl.seek(0);
  </script>
</body>
</html>
"""
    (hf_dir / "index.html").write_text(html_doc, encoding="utf-8")
    return hf_dir


def preview_hyperframes(cfg, d: Path, meta: dict, words: list[dict]) -> str:
    hf_dir = export_hyperframes_project(cfg, d, meta, words)
    hf_cmd = find_hyperframes()
    p = run([*hf_cmd, "preview", "--background", str(hf_dir)], check=False)
    txt = (p.stdout or "") + "\n" + (p.stderr or "")
    m = re.search(r"https?://[^\s)\"']+", txt)
    url = m.group(0) if m else "http://localhost:3002"
    log(f"HyperFrames Studio preview started for {meta['id']}: {url}")
    return url


def render_hyperframes(cfg, d: Path, meta: dict, words: list[dict]):
    hf_dir = export_hyperframes_project(cfg, d, meta, words)
    hf_cmd = find_hyperframes()
    tmp_out = d / "clip.hf.tmp.mp4"
    tmp_out.unlink(missing_ok=True)
    subprocess.run([*hf_cmd, "preview", "--stop", str(hf_dir)], capture_output=True)
    run([*hf_cmd, "render", "-o", str(tmp_out)], cwd=hf_dir)
    if not tmp_out.exists() or tmp_out.stat().st_size < 1024:
        raise RuntimeError("HyperFrames render produced no output video")
    os.replace(tmp_out, d / "clip.mp4")
    from .media import FFMPEG
    dur = probe_duration(d / "clip.mp4") or 10.0
    run([FFMPEG, "-y", "-v", "error", "-ss", f"{dur * 0.4:.2f}", "-i", d / "clip.mp4", "-frames:v", "1",
         "-vf", "scale=360:-2", d / "thumb.jpg"], check=False)
    log(f"HyperFrames rendered clip {meta['id']}")
