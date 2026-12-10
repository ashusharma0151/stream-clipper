"""Tests for system tray background mode, clean shutdown, credential storage, and AI providers."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stream_clipper.ai as ai_mod
import stream_clipper.config as cfg_mod
import stream_clipper.credentials as cred_mod
import stream_clipper.features as feat_mod
import stream_clipper.pipeline as pipe_mod
import stream_clipper.server as srv_mod
import stream_clipper.tray as tray_mod


class _MemoryKeyring:
    def __init__(self):
        self.store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, acct: str):
        return self.store.get((service, acct))

    def set_password(self, service: str, acct: str, val: str):
        self.store[(service, acct)] = val

    def delete_password(self, service: str, acct: str):
        self.store.pop((service, acct), None)


class TrayTests(unittest.TestCase):
    def test_tray_capabilities_browser_fallback_and_headless_linux(self):
        caps = tray_mod.tray_capabilities(desktop_window=False)
        self.assertFalse(caps["supported"])
        self.assertIn("desktop window", caps["reason"].lower())

        with mock.patch.object(sys, "platform", "linux"), mock.patch.dict(os.environ, {}, clear=True):
            caps_lx = tray_mod.tray_capabilities(desktop_window=True)
            self.assertFalse(caps_lx["supported"])
            self.assertIn("display", caps_lx["reason"].lower())

    def test_tray_icon_image_reflects_active_state(self):
        idle_img = tray_mod.create_tray_icon_image(active=False)
        busy_img = tray_mod.create_tray_icon_image(active=True)
        self.assertEqual(idle_img.size, (64, 64))
        self.assertEqual(busy_img.size, (64, 64))
        self.assertNotEqual(idle_img.getpixel((51, 51)), busy_img.getpixel((51, 51)))

    def test_tray_controller_menu_actions_and_stop(self):
        created = {}

        class FakeIcon:
            def __init__(self, name, icon, title, menu):
                self.name = name
                self.icon = icon
                self.title = title
                self.menu = menu
                self.stopped = False
                created["instance"] = self

            def run(self):
                pass

            def stop(self):
                self.stopped = True

        events = []
        fake_pystray = mock.MagicMock()
        fake_pystray.Icon = FakeIcon
        fake_pystray.Menu = lambda *items: items
        fake_pystray.Menu.SEPARATOR = "---"
        fake_pystray.MenuItem = lambda text, action, **kw: (text, action, kw)

        with mock.patch.dict(sys.modules, {"pystray": fake_pystray}), mock.patch.object(
            tray_mod, "tray_capabilities", return_value={"supported": True, "reason": ""}
        ):
            ctrl = tray_mod.TrayController(
                on_show=lambda: events.append("show"),
                on_stop_tasks=lambda: events.append("stop_tasks"),
                on_quit=lambda: events.append("quit"),
                get_status=lambda: {"active": True, "summary": "Rendering clip 1"},
            )
            self.assertTrue(ctrl.start())
            ctrl.refresh_now()
            ctrl.on_show()
            ctrl.on_stop_tasks()
            ctrl.on_quit()
            ctrl.stop()

        self.assertEqual(events, ["show", "stop_tasks", "quit"])
        self.assertTrue(created["instance"].stopped)
        self.assertIn("Rendering clip 1", created["instance"].title)


class CredentialTests(unittest.TestCase):
    def test_store_mask_sanitize_and_remove_no_plaintext(self):
        mem_kr = _MemoryKeyring()
        tmp = Path(tempfile.mkdtemp(prefix="sc_cred_"))
        try:
            dotenv = tmp / ".env"
            dotenv.write_text("GEMINI_API_KEY=AIzaOldPlaintextKey1234\n", encoding="utf-8")

            with mock.patch.object(cred_mod, "_backend_info", return_value=(True, mem_kr, "TestKeyring")), mock.patch.object(
                cred_mod, "BASE", tmp
            ), mock.patch.dict(cred_mod._KEYRING_CACHE, {}, clear=True), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMNIROUTE_API_KEY", None)
                st = cred_mod.set_api_key("omniroute", "omni-secret-token-9876")
                self.assertTrue(st["configured"])
                self.assertEqual(st["masked"], "••••••••9876")
                self.assertEqual(st["source"], "keyring")
                self.assertEqual(cred_mod.get_api_key("omniroute"), "omni-secret-token-9876")

                sanitized = cred_mod.sanitize_error("failed auth with key omni-secret-token-9876")
                self.assertNotIn("omni-secret-token-9876", sanitized)
                self.assertIn("••••••••9876", sanitized)

                st_rm = cred_mod.remove_api_key("omniroute", dotenv_path=dotenv)
                self.assertFalse(st_rm["configured"])
                self.assertEqual(cred_mod.get_api_key("omniroute"), "")

                # Removing gemini also strips stale plain-text .env entry
                cred_mod.remove_api_key("gemini", dotenv_path=dotenv)
                self.assertNotIn("GEMINI_API_KEY", dotenv.read_text(encoding="utf-8"))
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_unavailable_credential_store_refuses_plaintext_fallback(self):
        with mock.patch.object(cred_mod, "_backend_info", return_value=(False, None, "FailKeyring")):
            with self.assertRaises(RuntimeError):
                cred_mod.set_api_key("groq", "gsk_test_123456")

    def test_both_omniroute_and_gemini_keys_and_env_pickup(self):
        mem_kr = _MemoryKeyring()
        tmp = Path(tempfile.mkdtemp(prefix="sc_both_"))
        try:
            dotenv = tmp / ".env"
            dotenv.write_text(
                "GEMINI_API_KEY=AIzaEnvGeminiKey5678\nOMNIROUTE_API_KEY=omni-env-key-9999\n",
                encoding="utf-8",
            )
            with mock.patch.object(cred_mod, "_backend_info", return_value=(True, mem_kr, "TestKeyring")), mock.patch.object(
                cfg_mod, "BASE", tmp
            ), mock.patch.object(cred_mod, "BASE", tmp), mock.patch.dict(
                cred_mod._KEYRING_CACHE, {}, clear=True
            ), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                os.environ.pop("OMNIROUTE_API_KEY", None)
                # Calling get_api_key before load_env() must NOT block subsequent .env pickup
                self.assertEqual(cred_mod.get_api_key("gemini"), "")
                self.assertEqual(cred_mod.get_api_key("omniroute"), "")
                cfg_mod.load_env()
                self.assertEqual(cred_mod.get_api_key("gemini"), "AIzaEnvGeminiKey5678")
                self.assertEqual(cred_mod.get_api_key_source("gemini"), "env")
                self.assertEqual(cred_mod.get_api_key("omniroute"), "omni-env-key-9999")
                self.assertEqual(cred_mod.get_api_key_source("omniroute"), "env")

                # Storing keyring keys for BOTH providers keeps both independent and preferred over .env
                cred_mod.set_api_key("gemini", "AIzaKeyringGem1111")
                cred_mod.set_api_key("omniroute", "omni-keyring-2222")
                self.assertEqual(cred_mod.get_api_key("gemini"), "AIzaKeyringGem1111")
                self.assertEqual(cred_mod.get_api_key_source("gemini"), "keyring")
                self.assertEqual(cred_mod.get_api_key("omniroute"), "omni-keyring-2222")
                self.assertEqual(cred_mod.get_api_key_source("omniroute"), "keyring")
        finally:
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("OMNIROUTE_API_KEY", None)
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


class BackgroundLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sc_bg_"))
        self.orig_clips = pipe_mod.CLIPS_DIR
        pipe_mod.CLIPS_DIR = self.tmp / "clips"
        self.cfg = cfg_mod.load_config(self.tmp / "config.toml")
        self.cfg.ai.enabled = False
        self.cfg.captions.enabled = False

    def tearDown(self):
        pipe_mod.CLIPS_DIR = self.orig_clips
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hidden_window_defers_disallowed_tasks_and_resumes_on_show(self):
        app = pipe_mod.App(self.cfg, "review")
        app.ensure_worker()
        app.cfg.background.continue_render_queue = False
        app.cfg.background.continue_uploads = False
        app.set_window_hidden(True)
        app.render_q.put({"type": "remake", "id": "fake-clip-1"})
        app.render_q.join()
        self.assertEqual(len(app._deferred_renders), 1)

        # Reopening the window moves deferred tasks back to render_q
        with mock.patch.object(app, "ensure_worker"):
            app.set_window_hidden(False)
            self.assertEqual(len(app._deferred_renders), 0)
            self.assertEqual(app.render_q.qsize(), 1)
        app.shutdown()

    def test_deduplicate_jobs_and_clean_shutdown_blocks_post_quit_work(self):
        src = self.tmp / "video.mp4"
        src.write_bytes(b"fake")
        app = pipe_mod.App(self.cfg, "review")
        with mock.patch.object(app, "_launch_job_unlocked"):
            # Simulate an active job on the same source
            app.job_queue.append({
                "id": "j1", "source": str(src.resolve()), "mode": "vod",
                "top": 8, "game": "", "layout": "auto", "options": {}, "created": 1.0,
            })
            r_dup = app.enqueue_job(str(src), mode="vod")
            self.assertTrue(r_dup.get("duplicate"))
            self.assertEqual(len(app.job_queue), 1)

        app.record_bg_error("Simulated failure while hidden")
        self.assertEqual(len(app.background_status()["errors"]), 1)
        app.clear_bg_errors()
        self.assertEqual(len(app.background_status()["errors"]), 0)

        app.shutdown()
        self.assertTrue(app.quitting.is_set())
        with self.assertRaises(RuntimeError):
            app.start_job(str(src), mode="vod")
        with self.assertRaises(RuntimeError):
            app.enqueue_job(str(src), mode="vod")
        with self.assertRaises(RuntimeError):
            app.remake_clip("any")


class ProviderAndApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mode = {"case": "ok"}

        class MockOpenAIHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    auth = self.headers.get("Authorization", "")
                    if "bad-key" in auth:
                        self.send_response(401)
                        self.end_headers()
                        self.wfile.write(b'{"error":{"message":"Invalid API key"}}')
                        return
                    body = json.dumps({
                        "data": [
                            {"id": "openai/gpt-oss-20b"},
                            {"id": "qwen/qwen-free:free", "pricing": {"prompt": "0", "completion": "0"}},
                            {"id": "paid/model", "pricing": {"prompt": "0.001", "completion": "0.002"}},
                        ]
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

            def do_POST(self):
                if self.path == "/v1/chat/completions":
                    n = int(self.headers.get("Content-Length") or 0)
                    req = json.loads(self.rfile.read(n) or b"{}")
                    auth = self.headers.get("Authorization", "")
                    if "bad-key" in auth:
                        self.send_response(401)
                        self.end_headers()
                        self.wfile.write(b'{"error":{"message":"Incorrect API key provided"}}')
                        return
                    if req.get("model") == "rate-limited":
                        self.send_response(429)
                        self.end_headers()
                        self.wfile.write(b'{"error":{"message":"Rate limit exceeded"}}')
                        return
                    if req.get("model") == "missing-model":
                        self.send_response(404)
                        self.end_headers()
                        self.wfile.write(b'{"error":{"message":"Model not found"}}')
                        return
                    resp = {
                        "choices": [{
                            "message": {
                                "content": json.dumps({
                                    "score": 8,
                                    "title": "Epic Comeback Clutch",
                                    "hashtags": ["gaming", "shorts", "clutch"],
                                    "mood": "hype",
                                    "reason": "High-energy reaction with clean payoff.",
                                })
                            }
                        }]
                    }
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(resp).encode("utf-8"))
                    return
                self.send_error(404)

        cls.mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
        cls.mock_url = f"http://127.0.0.1:{cls.mock_srv.server_address[1]}/v1"
        threading.Thread(target=cls.mock_srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.mock_srv.shutdown()

    def test_provider_connection_models_and_error_classification(self):
        tmp = Path(tempfile.mkdtemp(prefix="sc_prov_"))
        try:
            cfg = cfg_mod.load_config(tmp / "config.toml")
            cfg.ai.provider = "omniroute"
            cfg.ai.omniroute_url = self.mock_url
            cfg.ai.omniroute_model = "auto"

            mem_kr = _MemoryKeyring()
            with mock.patch.object(cred_mod, "_backend_info", return_value=(True, mem_kr, "TestKeyring")):
                cred_mod.set_api_key("omniroute", "good-omni-key-4321")
                ai_mod.clear_bad_key_cache()

                res_ok = ai_mod.test_provider_connection(cfg, "omniroute", model="auto", base_url=self.mock_url)
                self.assertTrue(res_ok["ok"], res_ok)
                self.assertIn("auto", res_ok["models"])

                # Invalid key error
                res_bad = ai_mod.test_provider_connection(cfg, "omniroute", model="auto", api_key="bad-key-1111", base_url=self.mock_url)
                self.assertFalse(res_bad["ok"])
                self.assertEqual(res_bad["error_kind"], "invalid_key")
                self.assertNotIn("bad-key-1111", res_bad["error"])

                # Rate limit error
                res_rl = ai_mod.test_provider_connection(cfg, "omniroute", model="rate-limited", api_key="good-omni-key-4321", base_url=self.mock_url)
                self.assertFalse(res_rl["ok"])
                self.assertEqual(res_rl["error_kind"], "rate_limit")

                # Unavailable model error
                res_404 = ai_mod.test_provider_connection(cfg, "omniroute", model="missing-model", api_key="good-omni-key-4321", base_url=self.mock_url)
                self.assertFalse(res_404["ok"])
                self.assertEqual(res_404["error_kind"], "unavailable_model")

                # Network error (closed port)
                res_net = ai_mod.test_provider_connection(cfg, "omniroute", model="auto", api_key="good-omni-key-4321", base_url="http://127.0.0.1:9/v1")
                self.assertFalse(res_net["ok"])
                self.assertEqual(res_net["error_kind"], "network")

                # OpenRouter free-only filtering
                with mock.patch.dict(ai_mod.PROVIDER_CATALOG["openrouter"], {"default_url": self.mock_url}):
                    or_models = ai_mod.list_provider_models(cfg, "openrouter", api_key="good-key-9999", base_url=self.mock_url)
                    self.assertIn("openrouter/free", or_models)
                    self.assertIn("qwen/qwen-free:free", or_models)
                    self.assertNotIn("paid/model", or_models)

                # Clip analysis routes through omniroute cleanly
                ai_dict, src_lbl, _ = ai_mod.analyze_clip_ai(
                    cfg, tmp / "missing.mp4", {"kinds": {"shout"}, "strength": 2.0, "detail": ["loud"]}, [], 30.0
                )
                self.assertEqual(src_lbl, "omniroute")
                self.assertEqual(ai_dict["score"], 8)
                self.assertEqual(ai_dict["title"], "Epic Comeback Clutch")
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_http_endpoints_mask_keys_and_save_settings_without_plaintext_keys(self):
        tmp = Path(tempfile.mkdtemp(prefix="sc_http_"))
        orig_clips = pipe_mod.CLIPS_DIR
        orig_srv_clips = srv_mod.CLIPS_DIR
        orig_feat_base = feat_mod.BASE
        orig_cred_base = cred_mod.BASE
        pipe_mod.CLIPS_DIR = tmp / "clips"
        srv_mod.CLIPS_DIR = tmp / "clips"
        feat_mod.BASE = tmp
        cred_mod.BASE = tmp

        mem_kr = _MemoryKeyring()
        try:
            cfg = cfg_mod.load_config(tmp / "config.toml")
            app = pipe_mod.App(cfg, "review")
            with mock.patch.object(cred_mod, "_backend_info", return_value=(True, mem_kr, "TestKeyring")):
                srv = srv_mod.start_server(app, open_browser=False, port=0)
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                try:
                    # Save keys for ALL dialog-box providers via /api/ai/key
                    sample_keys = {
                        "omniroute": "omni-secret-xyz987",
                        "gemini": "AQ.TestGeminiKey1234",
                        "groq": "gsk_test_groq_key_5678",
                        "openrouter": "sk-or-v1-test-key-4321",
                    }
                    for prov_id, raw_k in sample_keys.items():
                        req = urllib.request.Request(
                            f"{base}/api/ai/key",
                            data=json.dumps({"provider": prov_id, "api_key": raw_k}).encode("utf-8"),
                            method="POST",
                        )
                        res = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))
                        self.assertTrue(res["ok"])
                        self.assertEqual(res["key"]["masked"], "••••••••" + raw_k[-4:])

                    # /api/state exposes all 4 masked keys and never leaks any raw key
                    st_raw = urllib.request.urlopen(f"{base}/api/state", timeout=15).read().decode("utf-8")
                    for prov_id, raw_k in sample_keys.items():
                        self.assertNotIn(raw_k, st_raw)
                    st = json.loads(st_raw)
                    for prov_id, raw_k in sample_keys.items():
                        self.assertEqual(st["editable_settings"]["ai"]["keys"][prov_id]["masked"], "••••••••" + raw_k[-4:])

                    # Test /api/ai/test with OmniRoute stored key
                    req_test = urllib.request.Request(
                        f"{base}/api/ai/test",
                        data=json.dumps({"provider": "omniroute", "model": "auto", "base_url": self.mock_url}).encode("utf-8"),
                        method="POST",
                    )
                    res_test = json.loads(urllib.request.urlopen(req_test, timeout=10).read().decode("utf-8"))
                    self.assertTrue(res_test["ok"], res_test)

                    # /api/settings/save persists provider/tray settings without keys in config.toml
                    req_save = urllib.request.Request(
                        f"{base}/api/settings/save",
                        data=json.dumps({
                            "ai": {"provider": "omniroute", "omniroute_url": self.mock_url, "omniroute_model": "auto"},
                            "background": {"tray_enabled": True, "continue_uploads": False},
                        }).encode("utf-8"),
                        method="POST",
                    )
                    res_save = json.loads(urllib.request.urlopen(req_save, timeout=5).read().decode("utf-8"))
                    self.assertTrue(res_save["ok"])
                    toml_txt = (tmp / "config.toml").read_text(encoding="utf-8")
                    for raw_k in sample_keys.values():
                        self.assertNotIn(raw_k, toml_txt)
                    self.assertIn("tray_enabled = true", toml_txt)

                    # Remove all keys via /api/ai/key/remove
                    for prov_id in sample_keys:
                        req_rm = urllib.request.Request(
                            f"{base}/api/ai/key/remove",
                            data=json.dumps({"provider": prov_id}).encode("utf-8"),
                            method="POST",
                        )
                        res_rm = json.loads(urllib.request.urlopen(req_rm, timeout=5).read().decode("utf-8"))
                        self.assertFalse(res_rm["key"]["configured"])
                finally:
                    app.shutdown()
                    srv.shutdown()
                    srv.server_close()
        finally:
            pipe_mod.CLIPS_DIR = orig_clips
            srv_mod.CLIPS_DIR = orig_srv_clips
            feat_mod.BASE = orig_feat_base
            cred_mod.BASE = orig_cred_base
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
