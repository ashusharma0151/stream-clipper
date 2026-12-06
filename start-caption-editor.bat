@echo off
setlocal
cd /d "%~dp0"
title Stream Clipper - Caption & Voice-Over Studio

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo ffmpeg was not found. Install it once, then run this file again:
  echo     winget install Gyan.FFmpeg
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Setting up Python environment...
  py -3 -m venv .venv || (echo Python 3.11 or newer is needed. & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

".venv\Scripts\python.exe" -m streamlit run caption_editor.py
pause
