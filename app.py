#!/usr/bin/env python3
"""Desktop window launcher for Stream Clipper (supports both PyWebView GUI and frozen --ytdlp helper)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--ytdlp":
        import yt_dlp
        sys.exit(yt_dlp.main(sys.argv[2:]))

    import clipper

    if len(sys.argv) > 1 and sys.argv[1] in ("live", "vod", "serve", "doctor", "snapshot"):
        return clipper.main()

    clipper.load_env()
    cfg = clipper.load_config()
    clipper.DATA.mkdir(parents=True, exist_ok=True)

    app = clipper.App(cfg, "review")
    clipper.STATE.mode = "review"

    try:
        srv = clipper.start_server(app, open_browser=False)
    except OSError:
        srv = clipper.start_server(app, open_browser=False, port=0)

    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}"

    try:
        import webview
        import webview.util as _wv_util

        _orig_interop = _wv_util.interop_dll_path

        def _safe_interop(dll_name: str) -> str:
            try:
                return _orig_interop(dll_name)
            except FileNotFoundError:
                meipass = getattr(sys, "_MEIPASS", None)
                if meipass:
                    for rel in (
                        Path(meipass) / "webview" / "lib" / dll_name,
                        Path(meipass) / "webview" / "lib" / "runtimes" / dll_name / "native",
                        Path(meipass) / dll_name,
                    ):
                        if rel.exists():
                            return str(rel)
                    if dll_name in ("win-arm64", "win-x64", "win-x86"):
                        fallback_dir = Path(meipass) / "webview" / "lib" / "runtimes" / dll_name / "native"
                        fallback_dir.mkdir(parents=True, exist_ok=True)
                        return str(fallback_dir)
                raise

        _wv_util.interop_dll_path = _safe_interop

        window_holder: list = []

        class DesktopApi:
            def pick_video_file(self) -> str:
                if not window_holder:
                    return ""
                res = window_holder[0].create_file_dialog(
                    webview.FileDialog.OPEN,
                    allow_multiple=False,
                    file_types=("Video files (*.mp4;*.mkv;*.mov;*.webm;*.ts;*.flv;*.avi)", "All files (*.*)"),
                )
                return str(res[0]) if res else ""

            def save_clip(self, clip_id: str, suggested_name: str = "clip.mp4") -> str:
                if not window_holder or not clipper.ID_RX.match(str(clip_id)):
                    return ""
                src = clipper.CLIPS_DIR / clip_id / "clip.mp4"
                if not src.exists():
                    raise RuntimeError("Clip file not found")
                res = window_holder[0].create_file_dialog(
                    webview.FileDialog.SAVE,
                    save_filename=suggested_name or f"{clip_id}.mp4",
                    file_types=("MP4 video (*.mp4)",),
                )
                if not res:
                    return ""
                dest = Path(res[0] if isinstance(res, (list, tuple)) else res)
                if dest.suffix.lower() != ".mp4":
                    dest = dest.with_suffix(".mp4")
                shutil.copy2(src, dest)
                return str(dest)

            def save_studio_file(self, run_id: str, filename: str) -> str:
                if not window_holder:
                    return ""
                src = clipper.studio_api.resolve_studio_file(str(run_id), str(filename))
                if not src:
                    raise RuntimeError("Rendered file not found")
                ext = src.suffix.lower() or ".mp4"
                ft = ("SRT subtitles (*.srt)",) if ext == ".srt" else ("MP4 video (*.mp4)",)
                res = window_holder[0].create_file_dialog(
                    webview.FileDialog.SAVE,
                    save_filename=filename,
                    file_types=ft,
                )
                if not res:
                    return ""
                dest = Path(res[0] if isinstance(res, (list, tuple)) else res)
                if dest.suffix.lower() != ext:
                    dest = dest.with_suffix(ext)
                shutil.copy2(src, dest)
                return str(dest)

        api = DesktopApi()
        win = webview.create_window(
            "Stream Clipper",
            url,
            js_api=api,
            width=1280,
            height=840,
            min_size=(940, 620),
        )
        window_holder.append(win)

        def on_closing():
            app.stop_job()
            srv.shutdown()

        win.events.closing += on_closing
        webview.start()
        return
    except Exception as e:
        import time
        import traceback
        import webbrowser
        err_log = clipper.DATA / "gui_error.log"
        try:
            err_log.write_text(traceback.format_exc(), encoding="utf-8")
        except OSError:
            pass
        clipper.log(f"desktop window unavailable ({e}), opening in browser: {url}")
        webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            app.stop_job()
            srv.shutdown()


if __name__ == "__main__":
    main()
