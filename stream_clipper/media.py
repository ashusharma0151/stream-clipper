"""FFmpeg/FFprobe wrappers, stream recording, and raw clip extraction."""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .config import BUF_DIR, VOD_DIR
from .state import SR, STATE, lamp, log

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
_NVENC = None


def run(cmd, cwd=None, check=True):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        raise RuntimeError(f"{Path(str(cmd[0])).name} failed: {p.stderr.strip()[-700:]}")
    return p


def probe_duration(path) -> float:
    p = run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", path], check=False)
    try:
        return float(p.stdout.strip())
    except ValueError:
        return 0.0


def probe_size(path) -> tuple[int, int]:
    p = run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path], check=False)
    try:
        w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
        return w, h
    except Exception:
        return 1920, 1080


def has_audio(path) -> bool:
    p = run([FFPROBE, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
             "-of", "csv=p=0", path], check=False)
    return bool(p.stdout.strip())


def pick_encoder(cfg) -> list[str]:
    global _NVENC
    want = cfg.layout.encoder
    if want != "cpu":
        if _NVENC is None:
            t = run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256",
                     "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"], check=False)
            _NVENC = t.returncode == 0
        if _NVENC:
            return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23", "-b:v", "0"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"]


def audio_chunks(path, chunk_s=60):
    """Yield raw float32 mono 16 kHz audio of a media file in chunks that hold whole seconds."""
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = SR * 4 * chunk_s
    try:
        while True:
            buf = p.stdout.read(size)
            if not buf:
                break
            yield buf
    finally:
        p.stdout.close()
        p.wait()


def db_per_second(raw: bytes) -> np.ndarray:
    x = np.frombuffer(raw[: len(raw) // 4 * 4], dtype=np.float32)
    n = len(x) // SR
    if n == 0:
        return np.array([])
    x = x[: n * SR].reshape(n, SR)
    return 20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1e-9)


class Seg:
    __slots__ = ("path", "gs", "ge")

    def __init__(self, path, gs, ge):
        self.path, self.gs, self.ge = Path(path), gs, ge


def concat_quote(p: Path) -> str:
    return "file '" + p.resolve().as_posix().replace("'", "'\\''") + "'"


class LiveSource:
    """Rolling buffer of 10-second segments that the recorder writes while the stream runs."""
    kind = "live"

    def __init__(self, cfg):
        self.cfg = cfg
        self.segs: list[Seg] = []
        self.lock = threading.Lock()

    def add(self, seg: Seg):
        with self.lock:
            self.segs.append(seg)
            STATE.rec_end = max(STATE.rec_end, seg.ge)
            cutoff = STATE.rec_end - self.cfg.clip.buffer_minutes * 60
            keep = []
            for s in self.segs:
                if s.ge < cutoff:
                    try:
                        s.path.unlink()
                    except OSError:
                        pass
                else:
                    keep.append(s)
            self.segs = keep

    def extract(self, a: float, b: float, out: Path):
        with self.lock:
            segs = [s for s in self.segs if s.ge > a and s.gs < b and s.path.exists()]
        if not segs:
            raise RuntimeError("that part of the stream is no longer in the buffer")
        first = segs[0].gs
        a2 = max(a, first)
        b2 = min(b, segs[-1].ge)
        lst = out.with_suffix(".txt")
        lst.write_text("\n".join(concat_quote(s.path) for s in segs), encoding="utf-8")
        run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-ss", f"{a2 - first:.3f}",
             "-t", f"{b2 - a2:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-c:a", "aac", "-b:a", "160k", out])
        lst.unlink(missing_ok=True)
        return a2, b2


class FileSource:
    kind = "file"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.duration = probe_duration(self.path)

    def extract(self, a: float, b: float, out: Path):
        a2, b2 = max(0.0, a), min(self.duration, b)
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{a2:.3f}", "-i", self.path, "-t", f"{b2 - a2:.3f}",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "160k", out])
        return a2, b2

    def extract_segments(self, segments: list[tuple[float, float]], out: Path) -> tuple[float, float, list[dict]]:
        """Extract and concatenate multiple [start, end] segments seamlessly into one raw file."""
        clean = [(max(0.0, float(s)), min(self.duration, float(e))) for s, e in segments]
        clean = [(s, e) for s, e in clean if e - s >= 1.0]
        if not clean:
            raise RuntimeError("no valid segments to join")
        if len(clean) == 1:
            a2, b2 = self.extract(clean[0][0], clean[0][1], out)
            return a2, b2, [{"src_start": round(a2, 2), "src_end": round(b2, 2), "out_start": 0.0, "out_end": round(b2 - a2, 2)}]
        part_files = []
        seg_meta = []
        cur = 0.0
        has_aud = has_audio(self.path)
        try:
            for idx, (s, e) in enumerate(clean):
                pf = out.with_name(f"{out.stem}_part{idx}.mp4")
                cmd = [FFMPEG, "-y", "-v", "error", "-ss", f"{s:.3f}", "-i", self.path, "-t", f"{e - s:.3f}",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", "30", "-pix_fmt", "yuv420p"]
                if has_aud:
                    cmd += ["-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2"]
                else:
                    cmd += ["-an"]
                cmd.append(pf)
                run(cmd)
                part_files.append(pf)
                dur = max(0.5, probe_duration(pf) or (e - s))
                seg_meta.append({"src_start": round(s, 2), "src_end": round(e, 2),
                                 "out_start": round(cur, 2), "out_end": round(cur + dur, 2)})
                cur += dur
            lst = out.with_suffix(".join.txt")
            lst.write_text("\n".join(concat_quote(p) for p in part_files), encoding="utf-8")
            run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])
            lst.unlink(missing_ok=True)
            return clean[0][0], clean[-1][1], seg_meta
        finally:
            for pf in part_files:
                pf.unlink(missing_ok=True)


def _ytdlp_cmd() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--ytdlp"]
    return [sys.executable, "-m", "yt_dlp"]


def ytdlp(*args, check=True):
    return run([*_ytdlp_cmd(), "--no-warnings", *args], check=check)


def live_status(url: str) -> str:
    try:
        p = ytdlp("--no-playlist", "--print", "%(live_status)s", url)
        return (p.stdout.strip().splitlines() or ["unknown"])[-1]
    except Exception as e:
        log(f"could not read the stream status: {str(e)[-200:]}")
        return "unknown"


def resolve_inputs(url: str) -> list[str]:
    p = ytdlp("--no-playlist", "-g", "-f", "b[height<=720]/b", url)
    urls = [u for u in p.stdout.split() if u.startswith("http")]
    if not urls:
        raise RuntimeError("yt-dlp returned no stream address")
    return urls


def download_vod(url: str) -> Path:
    VOD_DIR.mkdir(parents=True, exist_ok=True)
    for old in VOD_DIR.glob("source.*"):
        old.unlink(missing_ok=True)
    log("downloading the video (720p) ...")
    cmd = [*_ytdlp_cmd(), "--no-playlist", "-f", "bv*[height<=720]+ba/b[height<=720]/b",
           "--merge-output-format", "mp4", "-o", str(VOD_DIR / "source.%(ext)s"), url]
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError("download failed (is the link public?)")
    files = sorted(f for f in VOD_DIR.glob("source.*") if f.suffix.lower() not in (".vtt", ".json", ".srt", ".part"))
    if not files:
        raise RuntimeError("download failed")
    return files[0]


def fetch_vod_subtitles_and_info(url: str, out_dir: Path | None = None, base_name: str = "source") -> tuple[Path | None, Path | None]:
    """Fetch YouTube auto-captions (preferring hi, falling back to en) and .info.json heatmap."""
    target_dir = out_dir or VOD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in list(target_dir.glob(f"{base_name}*.vtt")) + [target_dir / f"{base_name}.info.json"]:
        old.unlink(missing_ok=True)

    out_tmpl = str(target_dir / f"{base_name}.%(ext)s")
    ytdlp("--no-playlist", "--skip-download", "--write-info-json", "-o", out_tmpl, url, check=False)
    info_path = target_dir / f"{base_name}.info.json"
    if not info_path.exists():
        info_path = None

    sub_path: Path | None = None
    for lang in ("hi", "en"):
        ytdlp(
            "--no-playlist", "--skip-download", "--write-auto-subs", "--write-subs",
            "--sub-format", "vtt", "--sub-langs", lang, "-o", out_tmpl, url, check=False,
        )
        found = sorted(target_dir.glob(f"{base_name}*.vtt"))
        if found:
            sub_path = found[0]
            break
    return sub_path, info_path


class Recorder:
    """Records the stream into 10-second pieces and tells the app about every finished piece."""

    def __init__(self, app, src: str, simulate: bool):
        self.app, self.src, self.simulate = app, src, simulate

    def run(self):
        sess, fails = 0, 0
        while not STATE.stop.is_set():
            try:
                inputs = [self.src] if self.simulate else resolve_inputs(self.src)
            except Exception as e:
                fails += 1
                lamp("recorder", "bad", "cannot open the stream")
                log(f"cannot open the stream (try {fails}/5): {str(e)[-200:]}")
                if fails >= 5:
                    break
                time.sleep(10)
                continue
            if sess > 0 and not self.simulate and live_status(self.src) != "is_live":
                log("the stream is no longer live")
                break
            fails = 0
            sess += 1
            sdir = BUF_DIR / f"s{sess}"
            shutil.rmtree(sdir, ignore_errors=True)
            sdir.mkdir(parents=True, exist_ok=True)
            cmd = [FFMPEG, "-hide_banner", "-loglevel", "error"]
            if self.simulate:
                cmd += ["-re"]
            else:
                cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
            for u in inputs:
                cmd += ["-i", u]
            cmd += ["-map", "0:v:0", "-map", "0:a:0?"] if len(inputs) == 1 else ["-map", "0:v:0", "-map", "1:a:0"]
            cmd += ["-c", "copy", "-f", "segment", "-segment_time", "10", "-segment_format", "mpegts",
                    "-reset_timestamps", "1", "-segment_list", "list.csv", "-segment_list_type", "csv",
                    "-segment_list_flags", "live", "seg_%05d.ts"]
            proc = subprocess.Popen(cmd, cwd=sdir, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            lamp("recorder", "ok", "recording")
            log("recording started")
            offset, seen = None, 0
            while not STATE.stop.is_set():
                done = proc.poll() is not None
                seen, offset = self._tail(sdir, seen, offset)
                if done:
                    break
                time.sleep(0.7)
            if STATE.stop.is_set():
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            err = (proc.stderr.read() or b"").decode("utf-8", "replace").strip()[-300:]
            if self.simulate:
                log("the practice file has finished")
                break
            log(f"recording stopped ({err or 'no error text'}), checking if the stream is still live")
            lamp("recorder", "warn", "reconnecting")
            time.sleep(8)
        lamp("recorder", "off", "stopped")
        STATE.stop_recorder_done = True

    def _tail(self, sdir: Path, seen: int, offset):
        lst = sdir / "list.csv"
        if not lst.exists():
            return seen, offset
        rows = [r for r in lst.read_text(encoding="utf-8", errors="replace").splitlines() if r.strip()]
        for row in rows[seen:]:
            parts = row.split(",")
            if len(parts) < 3:
                continue
            name, a, b = parts[0].strip(), float(parts[1]), float(parts[2])
            if offset is None:
                offset = a
            p = sdir / name
            if p.exists():
                self.app.on_segment(Seg(p, a - offset, b - offset))
            seen += 1
        return seen, offset
