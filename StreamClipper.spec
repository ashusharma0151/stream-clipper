# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [("review.html", "."), ("sample_script.txt", "."), ("models", "models")]
binaries = []
hiddenimports = [
    "clipper",
    "stream_clipper",
    "stream_clipper.ai",
    "stream_clipper.captions",
    "stream_clipper.cli",
    "stream_clipper.config",
    "stream_clipper.credentials",
    "stream_clipper.features",
    "stream_clipper.focus",
    "stream_clipper.hinglish",
    "stream_clipper.hyperframes",
    "stream_clipper.media",
    "stream_clipper.moments",
    "stream_clipper.pipeline",
    "stream_clipper.reframe",
    "stream_clipper.script_parser",
    "stream_clipper.server",
    "stream_clipper.state",
    "stream_clipper.studio_api",
    "stream_clipper.studio_render",
    "stream_clipper.subtitles_ass",
    "stream_clipper.tray",
    "stream_clipper.triggers",
    "stream_clipper.voice",
    "stream_clipper.youtube",
    "yt_dlp",
    "chat_downloader",
    "faster_whisper",
    "google.genai",
    "ctranslate2",
    "onnxruntime",
    "cv2",
    "webview",
    "pythonnet",
    "clr_loader",
    "edge_tts",
    "aiohttp",
    "PIL",
    "pystray",
    "pystray._win32",
    "keyring",
    "keyring.backends",
    "keyring.backends.Windows",
    "keyring.backends.fail",
    "win32ctypes",
    "win32ctypes.pywin32",
]

from PyInstaller.utils.hooks import copy_metadata
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "av", "yt_dlp", "chat_downloader", "webview", "pythonnet", "clr_loader", "certifi", "edge_tts", "aiohttp", "cv2", "PIL", "pystray", "keyring"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
datas += copy_metadata("keyring")

a = Analysis(
    ["app.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="StreamClipper",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
)
