from __future__ import annotations

import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stream_clipper import focus as focus_mod
from stream_clipper import moments as mom_mod
from stream_clipper import pipeline as pipe_mod
from stream_clipper.config import DEFAULT_TOML, to_ns


def _cfg(**focus):
    data = tomllib.loads(DEFAULT_TOML)
    data["focus"].update(focus)
    return to_ns(data)


SHOUT = [{"t": 100.0, "strength": 2.0, "detail": "14 dB over normal volume", "kind": "shout"}]
BORING = [{"start": 95.0, "end": 105.0, "text": "haan bhai ye wala menu khol raha hoon inventory check karta hoon"}]
POLICE = [{"start": 95.0, "end": 105.0, "text": "arre police aa gayi police police bhago bhago"}]


class ParseBriefTests(unittest.TestCase):
    def test_empty_brief_uses_all_builtin_categories(self):
        b = focus_mod.parse_brief("")
        self.assertFalse(b.from_brief)
        self.assertEqual(len(b.categories), 6)

    def test_brief_limits_categories_and_adds_keywords(self):
        b = focus_mod.parse_brief("police chase, helicopter; ignore menu")
        self.assertTrue(b.from_brief)
        self.assertEqual(b.categories, {"getting_caught"})
        self.assertIn("helicopter", [k.phrase for k in b.keywords])
        self.assertTrue(b.is_ignored("open the menu now"))

    def test_scoring(self):
        b = focus_mod.parse_brief("helicopter")
        self.assertGreaterEqual(b.score_text("wo helicopter dekho")[0], b.min_score)
        self.assertEqual(b.score_text("police police bhago")[0], 0.0)  # not asked for
        self.assertEqual(focus_mod.parse_brief("").score_text("menu inventory")[0], 0.0)


class ScanTests(unittest.TestCase):
    def test_shout_alone_is_not_a_moment_in_strict_mode(self):
        b = focus_mod.parse_brief("")
        out = mom_mod.scan_transcript_candidates(BORING, 300, audio_signals=SHOUT, focus=b)
        self.assertEqual(out, [])
        # old behaviour (no focus) still clips the shout
        self.assertTrue(mom_mod.scan_transcript_candidates(BORING, 300, audio_signals=SHOUT))

    def test_match_is_kept_and_shout_boosts_rank(self):
        b = focus_mod.parse_brief("")
        plain = mom_mod.scan_transcript_candidates(POLICE, 300, focus=b)
        boosted = mom_mod.scan_transcript_candidates(POLICE, 300, audio_signals=SHOUT, focus=b)
        self.assertEqual(len(plain), 1)
        self.assertGreater(boosted[0]["raw_score"], plain[0]["raw_score"])

    def test_custom_brief_only_picks_requested_thing(self):
        b = focus_mod.parse_brief("helicopter")
        self.assertEqual(mom_mod.scan_transcript_candidates(POLICE, 300, focus=b), [])
        heli = [{"start": 50.0, "end": 58.0, "text": "bhai helicopter utha liya maine"}]
        out = mom_mod.scan_transcript_candidates(heli, 300, focus=b)
        self.assertEqual(out[0]["category"], "focus")


class AppGatingTests(unittest.TestCase):
    def _app(self, **focus):
        cfg = _cfg(**focus)
        with mock.patch.object(pipe_mod.App, "load_clips"), mock.patch.object(pipe_mod.App, "cleanup_raw"):
            app = pipe_mod.App(cfg, "live")
        app.focus = focus_mod.resolve_brief(cfg, {})
        return app

    def test_shout_creates_no_clip_but_is_remembered(self):
        app = self._app()
        app.emit_signal("shout", 100.0, 2.0, "loud")
        self.assertEqual(app.pending, [])
        self.assertEqual(len(app.signals), 1)

    def test_focus_moment_absorbs_nearby_shout(self):
        app = self._app()
        app.emit_signal("shout", 100.0, 2.0, "loud")
        app.add_focus_moment(105.0, 2.0, "heard: police")
        self.assertEqual(len(app.pending), 1)
        self.assertEqual(app.pending[0]["kinds"], {"focus", "shout"})

    def test_no_loud_fallback_by_default(self):
        app = self._app()
        app.focus_unavailable("test")
        app.emit_signal("shout", 100.0, 2.0, "loud")
        self.assertEqual(app.pending, [])

    def test_mode_off_and_fallback_keep_old_behaviour(self):
        app = self._app(mode="off")
        app.emit_signal("shout", 100.0, 2.0, "loud")
        self.assertEqual(len(app.pending), 1)
        app2 = self._app(loud_fallback=True)
        app2.focus_unavailable("test")
        app2.emit_signal("shout", 100.0, 2.0, "loud")
        self.assertEqual(len(app2.pending), 1)


class LiveTriggerTests(unittest.TestCase):
    def test_rolling_transcript_fires_once_then_cools_down(self):
        app = mock.Mock()
        b = focus_mod.parse_brief("")
        trig = focus_mod.LiveFocusTrigger(app, b, transcriber=lambda s: [])
        trig.add_cues([{"start": 1.0, "end": 9.0, "text": "kuch nahi bas drive kar raha hoon"}], 10.0)
        app.add_focus_moment.assert_not_called()
        trig.add_cues([{"start": 12.0, "end": 19.0, "text": "police police bhago bhago"}], 20.0)
        self.assertEqual(app.add_focus_moment.call_count, 1)
        self.assertAlmostEqual(app.add_focus_moment.call_args[0][0], 12.0)
        trig.add_cues([{"start": 22.0, "end": 29.0, "text": "police police bhago"}], 30.0)
        self.assertEqual(app.add_focus_moment.call_count, 1)  # cooldown


if __name__ == "__main__":
    unittest.main()
