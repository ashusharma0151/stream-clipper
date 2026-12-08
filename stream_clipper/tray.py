"""System tray controller, dynamic activity indicator, and platform capability checks."""
from __future__ import annotations

import os
import sys
import threading


def tray_capabilities(desktop_window: bool = True) -> dict:
    """Return whether system tray minimize-on-close is supported in the current environment."""
    if not desktop_window:
        return {
            "supported": False,
            "reason": "System tray mode requires the desktop window (unavailable in browser or headless CLI mode).",
        }
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return {
            "supported": False,
            "reason": "No desktop display server detected (DISPLAY / WAYLAND_DISPLAY is unset).",
        }
    try:
        import pystray  # noqa: F401
        from PIL import Image, ImageDraw  # noqa: F401
    except Exception as e:
        return {
            "supported": False,
            "reason": f"System tray dependencies unavailable ({e}).",
        }
    return {"supported": True, "reason": ""}


def create_tray_icon_image(active: bool = False):
    """Draw a 64x64 Stream Clipper tray icon with an optional active-processing indicator dot."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Dark navy rounded square background
    draw.rounded_rectangle([4, 4, 60, 60], radius=14, fill=(17, 24, 39, 255), outline=(255, 107, 43, 255), width=3)
    # Play triangle in center
    draw.polygon([(24, 19), (24, 45), (46, 32)], fill=(238, 242, 248, 255))
    # Activity indicator dot (bright orange when background tasks are active, green when idle)
    dot_col = (255, 107, 43, 255) if active else (34, 197, 94, 255)
    draw.ellipse([42, 42, 60, 60], fill=dot_col, outline=(11, 15, 23, 255), width=2)
    return img


class TrayController:
    """Manages a pystray icon and reflects background processing status."""

    def __init__(self, on_show, on_stop_tasks, on_quit, get_status):
        self.on_show = on_show
        self.on_stop_tasks = on_stop_tasks
        self.on_quit = on_quit
        self.get_status = get_status
        self.icon = None
        self.running = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._poll_thread: threading.Thread | None = None
        self._last_active: bool | None = None
        self._last_title = ""

    def start(self) -> bool:
        caps = tray_capabilities(desktop_window=True)
        if not caps["supported"]:
            return False
        import pystray

        st = self.get_status() or {}
        active = bool(st.get("active"))
        summary = str(st.get("summary") or "Idle")
        self._last_active = active
        self._last_title = f"Stream Clipper — {summary}"

        menu = pystray.Menu(
            pystray.MenuItem("Show / Open Stream Clipper", lambda _icon, _item: self.on_show(), default=True),
            pystray.MenuItem(
                lambda _item: f"Status: {(self.get_status() or {}).get('summary') or 'Idle'}",
                lambda _icon, _item: None,
                enabled=False,
            ),
            pystray.MenuItem(
                "Stop active tasks",
                lambda _icon, _item: self.on_stop_tasks(),
                enabled=lambda _item: bool((self.get_status() or {}).get("active")),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda _icon, _item: self.on_quit()),
        )
        self.icon = pystray.Icon(
            "StreamClipper",
            create_tray_icon_image(active=active),
            self._last_title[:127],
            menu,
        )
        self.running = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_icon, daemon=True, name="tray-icon")
        self._thread.start()
        self._poll_thread = threading.Thread(target=self._status_loop, daemon=True, name="tray-status")
        self._poll_thread.start()
        return True

    def _run_icon(self):
        try:
            if self.icon is not None:
                self.icon.run()
        except Exception:
            pass
        finally:
            self.running = False

    def _status_loop(self):
        while not self._stop.wait(2.0):
            if not self.running or self.icon is None:
                break
            try:
                st = self.get_status() or {}
                active = bool(st.get("active"))
                summary = str(st.get("summary") or "Idle")
                title = f"Stream Clipper — {summary}"[:127]
                if active != self._last_active:
                    self._last_active = active
                    self.icon.icon = create_tray_icon_image(active=active)
                if title != self._last_title:
                    self._last_title = title
                    self.icon.title = title
            except Exception:
                pass

    def refresh_now(self):
        if not self.running or self.icon is None:
            return
        try:
            st = self.get_status() or {}
            active = bool(st.get("active"))
            summary = str(st.get("summary") or "Idle")
            self.icon.icon = create_tray_icon_image(active=active)
            self.icon.title = f"Stream Clipper — {summary}"[:127]
            self._last_active = active
            self._last_title = self.icon.title
        except Exception:
            pass

    def stop(self):
        self._stop.set()
        self.running = False
        if self.icon is not None:
            try:
                self.icon.stop()
            except Exception:
                pass
            self.icon = None
