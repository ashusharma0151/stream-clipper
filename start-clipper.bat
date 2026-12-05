@echo off
setlocal
cd /d "%~dp0"
title Stream Clipper

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo ffmpeg was not found. Install it once, then run this file again:
  echo     winget install Gyan.FFmpeg
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First run: setting things up. This takes a few minutes.
  py -3 -m venv .venv || (echo Python 3.11 or newer is needed: https://www.python.org/downloads/ & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Install failed. & pause & exit /b 1)
  if not exist ".env" copy ".env.example" ".env" >nul
)

:menu
echo.
echo   1  Clip a LIVE stream
echo   2  Find the best moments of a PAST stream or a video file
echo   3  Practice run on a video file (plays it like a live stream)
echo   4  Open the review page only
echo   5  Check my setup (doctor)
echo   6  Quit
echo.
set /p CHOICE=Choose 1-6: 
if "%CHOICE%"=="1" goto live
if "%CHOICE%"=="2" goto vod
if "%CHOICE%"=="3" goto sim
if "%CHOICE%"=="4" goto serve
if "%CHOICE%"=="5" goto doctor
if "%CHOICE%"=="6" exit /b 0
goto menu

:live
set /p URL=Paste the live stream link: 
".venv\Scripts\python.exe" clipper.py live "%URL%"
goto menu

:vod
set /p URL=Paste the stream link or the full path of the video file: 
set /p TOP=How many clips do you want? (press Enter for 8): 
if "%TOP%"=="" set TOP=8
".venv\Scripts\python.exe" clipper.py vod "%URL%" --top %TOP%
goto menu

:sim
set /p URL=Full path of the video file: 
".venv\Scripts\python.exe" clipper.py live "%URL%" --simulate
goto menu

:serve
".venv\Scripts\python.exe" clipper.py serve
goto menu

:doctor
".venv\Scripts\python.exe" clipper.py doctor
pause
goto menu
