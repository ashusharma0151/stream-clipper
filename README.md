# Stream Clipper

Paste a live stream link. It watches the stream, finds the big moments, cuts finished vertical Shorts
(1080x1920, captions, title, score). Nothing is posted automatically.
You do not need to stream. Everything runs on your PC; a local review page lets you check, trim and download clips, or upload one by hand.

Works with YouTube and Twitch live links (anything yt-dlp can open). It can also scan a past stream or a video file.

> Only clip streams that are yours or that you have permission to reuse.

## Set up once (Windows)

1. Install Python 3.11 or newer from python.org (tick "Add Python to PATH").
2. Install ffmpeg: open a terminal and run `winget install Gyan.FFmpeg`, then close and reopen the terminal.
3. Double-click `start-clipper.bat`. The first run installs everything (a few minutes).
4. Optional but recommended: get a Gemini key at https://aistudio.google.com/apikey (turn billing on),
   open `.env` in Notepad and paste it after `GEMINI_API_KEY=`.
5. Choose "Check my setup" in the menu. Fix anything marked FIX.

Mac/Linux: `brew install ffmpeg`, then `./start-clipper.sh doctor`.

## Use it

| What you want | Menu choice | Command |
|---|---|---|
| Clip a live stream | 1 | `python clipper.py live "<link>"` |
| Best moments of a past stream or file | 2 | `python clipper.py vod "<link or file>" --top 8` |
| Practice on a file as if it were live | 3 | `python clipper.py live "file.mp4" --simulate` |
| Review page only | 4 | `python clipper.py serve` |

The review page opens at http://127.0.0.1:8770. Press **C** (or the orange button) to clip the last 50 seconds yourself.
Clips appear about a minute after a moment. Ctrl+C stops recording and finishes the clips already waiting.

Do a practice run first (choice 3) with an old recording to see how many clips it makes before you trust it on a real stream.

## Tell it what to clip (new)

Loud spots no longer make clips by themselves. A clip needs something that matches **what you asked for**; shouting and chat spikes only rank a match higher.

- Say it in your own words: review page box **What should I clip?**, or `python clipper.py live "<link>" --focus "police chase, car crash, funny reactions; ignore menus"`, or `brief = "..."` under `[focus]` in `config.toml`.
- Leave it empty to use the built-in story moments: getting caught, mission fail, accident, fight/action, funny, panic.
- Words that match a built-in category (police, crash, funny...) switch on that category. Anything else (helicopter, airport, a character's name) is matched directly. After `ignore:` list what to skip.
- Live mode now listens to the stream with Whisper (`live_transcribe`). A video with no subtitles is transcribed first (`vod_transcribe`, slow on CPU).
- `mode = "boost"` = old behaviour plus your matches; `mode = "off"` = loudness only; `shout_alone = true` lets loud/chat spikes clip again.
- If Whisper cannot run, no clips are made from loudness (it says so in the log). Set `loud_fallback = true` if you want the old fallback.

## How it decides what to clip

- **Loud moments:** the stream gets about 10 dB louder than its own normal level for 2 seconds or more.
- **Chat spikes:** a 10-second chat bucket is 2.5x the normal rate (at least 5 messages), or full of LOL / OMG / "clip".
- Signals within 40 seconds become one clip. Each clip is 38 seconds before the moment and 14 after.
- Whisper writes word-by-word captions; cuts move to a pause so no word is chopped.
- Gemini listens to the clip, writes the title and hashtags, rewrites captions in Roman Hinglish, removes game characters' lines, and scores it 1-10.
  Without a key a built-in score is used and captions are rough.

## Changes from the original guide

- No OBS and no hotkey. It reads the public stream from the link; the "Clip it now" button replaces the hotkey.
- A link only has the mixed stream audio, so loud game explosions can also trigger clips. Chat plus the AI score filter those out.
  If you get junk, raise `shout_over_db`.
- Layouts: `auto` (YuNet AI face/webcam detection: picks `split`, `crop`, or `blur` automatically), `blur` (works for any stream), `split` (game on top, facecam below), or `crop`.
  Run `python clipper.py snapshot "<link>"` to inspect/adjust manual `face_region` in `config.toml`.
- Commentary voiceover & mic recording: click any clip on the review page to draft a commentary line (Gemini or local `qwen2.5:3b`), edit it, and apply Microsoft `edge-tts` voiceover or record your own mic audio (the stream audio gently ducks underneath without cutting off).
- HyperFrames Studio integration: click **Open in HyperFrames Studio** or **Render via HyperFrames** on any clip to preview/edit it as an HTML/GSAP composition.
- Upload to YouTube is included (see below).

## Project structure

- `app.py` — desktop PyWebView launcher
- `clipper.py` — CLI entrypoint
- `stream_clipper/` — modular pipeline (`config`, `state`, `media`, `triggers`, `hinglish`, `captions`, `reframe`, `ai`, `voice`, `hyperframes`, `youtube`, `pipeline`, `server`, `cli`)
- `models/` — YuNet face-detection ONNX model
- `review.html` — local review & voiceover UI

## Backup brain on your own PC (optional, recommended)

If Gemini is down, out of quota, or you have no key, the clipper switches by itself to a model running on your PC.
The order is: Gemini, then the local model, then the built-in score.

1. Install Ollama from https://ollama.com.
2. Open a terminal and run `ollama pull qwen2.5:7b` (about a 5 GB download). On a weak PC use `ollama pull qwen2.5:3b` and set `local_model = "qwen2.5:3b"` in `config.toml`.
3. Keep Ollama running (it starts with Windows). Run "Check my setup" to confirm.

The local model reads only the transcript, because it cannot hear audio. Compared with Gemini, expect weaker Hinglish spelling,
less reliable scores, and it cannot remove the game characters' lines from the captions.
Clips made this way are labelled "local model" on the review page. If your graphics card is small, the local model may run on the CPU and take longer.

## YouTube upload (optional, manual only)

There is no automatic upload. Download a clip from the review page and post it yourself, or set up the optional **Upload to YouTube** button:

1. Go to https://console.cloud.google.com, create a project and enable "YouTube Data API v3".
2. OAuth consent screen: External, add your own Google account under Test users.
3. Credentials > Create credentials > OAuth client ID > **Desktop app**. Save the JSON in this folder as `client_secret.json`.
4. Run `python clipper.py login` once (Windows: `.venv\Scripts\python clipper.py login`) and sign in with your channel.

The button then uploads that one clip. Uploads are private at first because Google forces that for new API projects; set them to public in YouTube Studio.
Re-uploading someone else's stream can get a claim or strike on your channel, so only use streams you have permission for.

## Tuning (config.toml)

| Problem | Change |
|---|---|
| Too many clips | raise `shout_over_db` (12-14), raise `chat_ratio` |
| Too few clips | lower `shout_over_db` (7-8), lower `chat_min_messages` |
| Wrong game name in titles | set `game` |
| Titles don't match your style | edit `style_hint` |
| Captions in English or another language | set `language` |

## Troubleshooting

- **"Gemini failed"**: key missing or free limit used up. Clips still render with the built-in score.
- **Slow captions**: without an NVIDIA GPU Whisper uses the CPU (the `small` model). Still works, just slower.
- **Chat not working**: some streams have chat off. Audio triggers keep working.
- **Port busy**: close the other clipper window or change `port` in `config.toml`.
- Log file: `data/clipper.log`. Clips are in `data/clips/`.
