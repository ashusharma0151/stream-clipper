"""YouTube OAuth sign-in and manual clip upload."""
from __future__ import annotations

from pathlib import Path

from .config import BASE

YT_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]
TOKEN_FILE = BASE / "youtube_token.json"
SECRET_FILE = BASE / "client_secret.json"


def yt_creds(interactive: bool = False):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), YT_SCOPE) if TOKEN_FILE.exists() else None
    if creds and not creds.valid and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        if not interactive:
            return None
        if not SECRET_FILE.exists():
            raise SystemExit("client_secret.json is missing. Follow the 'YouTube upload' steps in README.md first.")
        from google_auth_oauthlib.flow import InstalledAppFlow
        creds = InstalledAppFlow.from_client_secrets_file(str(SECRET_FILE), YT_SCOPE).run_local_server(port=0)
    TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return creds


def youtube_upload(cfg, d: Path, meta: dict, source: str) -> str:
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    creds = yt_creds()
    if not creds:
        raise RuntimeError("not signed in to YouTube: run 'python clipper.py login' once")
    tags = [str(h).lstrip("#").replace(" ", "") for h in (meta.get("hashtags") or []) if str(h).strip()]
    desc = " ".join("#" + t for t in tags) + "\n#Shorts"
    if cfg.upload.credit_source and source.startswith("http"):
        desc += f"\n\nClipped from: {source}"
    body = {"snippet": {"title": (meta.get("title") or "Clip")[:100], "description": desc, "tags": tags,
                        "categoryId": str(cfg.upload.category_id)},
            "status": {"privacyStatus": cfg.upload.privacy, "selfDeclaredMadeForKids": False}}
    yt = build("youtube", "v3", credentials=creds)
    req = yt.videos().insert(part="snippet,status", body=body,
                             media_body=MediaFileUpload(str(d / "clip.mp4"), chunksize=-1, resumable=True))
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    return f"https://www.youtube.com/shorts/{resp['id']}"
