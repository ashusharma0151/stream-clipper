#!/usr/bin/env python3
"""
Stream Clipper
==============
Thin CLI & backwards-compatible facade over the `stream_clipper` package.

    python clipper.py live  <stream link>      clip a live stream
    python clipper.py vod   <link or file>     find the best moments of a past stream
    python clipper.py serve                    only open the review page
    python clipper.py doctor                   check that everything is installed
    python clipper.py snapshot <link or file>  save one frame with the layout boxes drawn on it
"""
from __future__ import annotations

from stream_clipper import studio_api
from stream_clipper.ai import local_analyze
from stream_clipper.cli import main
from stream_clipper.config import BASE, BUNDLE, CLIPS_DIR, DATA, load_config, load_env
from stream_clipper.pipeline import App, render_clip
from stream_clipper.server import ID_RX, start_server
from stream_clipper.state import STATE, log
from stream_clipper.voice import draft_commentary

__all__ = [
    "App", "BASE", "BUNDLE", "CLIPS_DIR", "DATA", "ID_RX", "STATE",
    "draft_commentary", "load_config", "load_env", "local_analyze",
    "log", "main", "render_clip", "start_server", "studio_api",
]

if __name__ == "__main__":
    main()
