#!/usr/bin/env bash
# Mac / Linux launcher.  Usage:  ./start-clipper.sh live "https://youtube.com/watch?v=..."
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "Install ffmpeg first (Mac: brew install ffmpeg)"; exit 1; }
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv && .venv/bin/pip install --upgrade pip && .venv/bin/pip install -r requirements.txt || exit 1
  [ -f .env ] || cp .env.example .env
fi
exec .venv/bin/python clipper.py "$@"
