from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stream_clipper import ai as ai_mod
from stream_clipper import captions as cap_mod
from stream_clipper import moments as mom_mod
from stream_clipper import reframe as ref_mod
from stream_clipper.config import DEFAULT_TOML, to_ns
import tomllib


def _make_cfg(**overrides):
    data = tomllib.loads(DEFAULT_TOML)
    for sec, vals in overrides.items():
        if isinstance(vals, dict) and isinstance(data.get(sec), dict):
            data[sec].update(vals)
    return to_ns(data)


class VttHeatmapAndCategoryTests(unittest.TestCase):
    def test_parse_vtt_deduplicates_rolling_cues_and_keeps_markers(self):
        vtt = """WEBVTT
Kind: captions
Language: hi

00:10:05.000 --> 00:10:07.000
 
[संगीत]

00:10:07.100 --> 00:10:09.000
[चीखने की आवाज़]
बहुत गंदा ठोका हूं मैं।

00:10:09.000 --> 00:10:12.000
बहुत गंदा ठोका हूं मैं।
पुलिस आती होगी मेरे पीछे
"""
        cues = mom_mod.parse_vtt(vtt)
        joined = " ".join(c["text"] for c in cues)
        self.assertIn("[चीखने की आवाज़]", joined)
        self.assertIn("पुलिस आती होगी", joined)
        self.assertNotIn("[संगीत]", joined)
        self.assertEqual(joined.count("बहुत गंदा ठोका हूं मैं।"), 1)

    def test_find_local_sidecars_prefers_hi_then_en(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vid = d / "vod.mp4"
            vid.write_bytes(b"mp4")
            (d / "vod.en.vtt").write_text("WEBVTT\n", encoding="utf-8")
            (d / "vod.info.json").write_text(json.dumps({"heatmap": [{"start_time": 0, "end_time": 10, "value": 0.9}]}), encoding="utf-8")
            sub, info = mom_mod.find_local_sidecars(vid)
            self.assertEqual(sub.name, "vod.en.vtt")
            self.assertEqual(info.name, "vod.info.json")

            (d / "vod.hi.vtt").write_text("WEBVTT\n", encoding="utf-8")
            sub2, _ = mom_mod.find_local_sidecars(vid)
            self.assertEqual(sub2.name, "vod.hi.vtt")

    def test_category_scoring_detects_all_categories_and_panic_repeats(self):
        cues = [
            {"start": 600.0, "end": 612.0, "text": "[चीखने की आवाज़] बहुत गंदा ठोका हूं मैं। पुलिस आती होगी"},
            {"start": 780.0, "end": 792.0, "text": "रशियंस आ गए, गोली मारो हेडशॉट!"},
            {"start": 4215.0, "end": 4228.0, "text": "क्लोन की है ही नहीं मेरे पास, मिशन फेल भागो!"},
            {"start": 4340.0, "end": 4350.0, "text": "अरे अरे अरे अरे [हंसी] [चीखने की आवाज़]"},
            {"start": 5530.0, "end": 5545.0, "text": "भाई सॉरी भाई सॉरी सॉरी सॉरी गार्ड भाई आई लव यू गलती से"},
            {"start": 9850.0, "end": 9865.0, "text": "[हंसी] [चीखने की आवाज़] मेरी गाड़ी ले गए"},
        ]
        heatmap = [
            {"start_time": 4300.0, "end_time": 4400.0, "value": 0.65},
            {"start_time": 5500.0, "end_time": 5600.0, "value": 0.55},
        ]
        cands = mom_mod.scan_transcript_candidates(cues, dur=14800.0, heatmap=heatmap, top_candidates=30)
        cats = {c["category"] for c in cands}
        self.assertIn("accident", cats)
        self.assertIn("fight_action", cats)
        self.assertIn("mission_fail", cats)
        self.assertIn("getting_caught", cats)
        # Check Airport sorry-sorry detection recorded panic repeats
        airport = next(c for c in cands if abs(c["t"] - 5535.0) < 40.0)
        self.assertEqual(airport["category"], "getting_caught")
        self.assertTrue(airport["repeats"])
        title, hook, why = mom_mod.fallback_title_and_hook(airport, game="GTA 6")
        self.assertLessEqual(len(title), 50)
        self.assertIn("GTA 6", title)
        self.assertNotEqual(title, "GTA 6: huge reaction")
        self.assertTrue(why)


class DiverseSelectionAndAIRerankTests(unittest.TestCase):
    def test_select_diverse_moments_enforces_min_gap_category_cap_and_spread(self):
        # Packed candidates near each other and skewed toward getting_caught
        cands = [
            {"t": 500.0, "category": "getting_caught", "raw_score": 30.0, "score": 10},
            {"t": 530.0, "category": "getting_caught", "raw_score": 29.0, "score": 10},  # < 90s gap
            {"t": 1500.0, "category": "getting_caught", "raw_score": 28.0, "score": 9},
            {"t": 3000.0, "category": "getting_caught", "raw_score": 27.0, "score": 9},  # exceeds cap=2
            {"t": 4200.0, "category": "mission_fail", "raw_score": 25.0, "score": 8},
            {"t": 6500.0, "category": "accident", "raw_score": 24.0, "score": 8},
            {"t": 9500.0, "category": "funny", "raw_score": 23.0, "score": 7},
            {"t": 12500.0, "category": "fight_action", "raw_score": 22.0, "score": 7},
        ]
        picks = mom_mod.select_diverse_moments(cands, dur=14400.0, top_n=6, min_gap=90.0, max_per_category=2)
        self.assertEqual(len(picks), 6)
        times = sorted(p["t"] for p in picks)
        for a, b in zip(times, times[1:]):
            self.assertGreaterEqual(b - a, 90.0)
        cat_counts = {}
        for p in picks:
            cat_counts[p["category"]] = cat_counts.get(p["category"], 0) + 1
        self.assertLessEqual(cat_counts.get("getting_caught", 0), 2)
        # Spread: picks should span early (<4800), mid (4800..9600), and late (>=9600)
        self.assertTrue(any(t < 4800.0 for t in times))
        self.assertTrue(any(4800.0 <= t < 9600.0 for t in times))
        self.assertTrue(any(t >= 9600.0 for t in times))

    def test_parse_ai_json_list_and_mocked_rerank(self):
        cfg = _make_cfg()
        fenced = """```json
        [
          {"start_seconds": 5520, "end_seconds": 5580, "category": "getting_caught", "score": 9,
           "title": "Caught at the Airport 😂 GTA 6", "hook": "Guard stops him",
           "why": "Funny apology arc", "transcript_snippet": "sorry sorry bhai", "needs_censoring": false},
          {"start_seconds": 4205, "end_seconds": 4260, "category": "mission_fail", "score": 8,
           "title": "Clone Key Mission Fail 💀 GTA 6", "hook": "No key!",
           "why": "Mission fail panic", "transcript_snippet": "clone key nahi hai", "needs_censoring": false},
          {"start_seconds": 595, "end_seconds": 645, "category": "accident", "score": 8,
           "title": "Night Crash & Police 🚨 GTA 6", "hook": "Huge wreck",
           "why": "Crash triggers cops", "transcript_snippet": "bahut ganda thoka", "needs_censoring": false}
        ]
        ```"""
        parsed = ai_mod.parse_ai_json_list(fenced)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["category"], "getting_caught")

        cands = [
            {"t": 5535.0, "category": "getting_caught", "snippet": "सॉरी सॉरी", "matched_terms": ["सॉरी सॉरी"], "raw_score": 32.0, "score": 10},
            {"t": 4220.0, "category": "mission_fail", "snippet": "क्लोन की", "matched_terms": ["क्लोन की"], "raw_score": 28.0, "score": 9},
            {"t": 607.0, "category": "accident", "snippet": "ठोका पुलिस", "matched_terms": ["ठोक", "पुलिस"], "raw_score": 24.0, "score": 8},
            {"t": 9857.0, "category": "funny", "snippet": "[हंसी] गाड़ी ले गए", "matched_terms": ["[हंसी]"], "raw_score": 22.0, "score": 8},
        ]
        prompt = ai_mod.build_moment_rerank_prompt(cfg, cands, top_n=4)
        self.assertIn("You are an expert short-form clip editor for gaming livestreams", prompt)
        self.assertIn("return top 4", prompt)
        self.assertIn("[हंसी]=laughter", prompt)

        with mock.patch.object(ai_mod, "_call_ai_text_for_list", return_value=(fenced, "gemini")):
            picks, src = ai_mod.ai_rerank_moments(cfg, cands, dur=14800.0, top_n=4)
        self.assertEqual(src, "gemini")
        self.assertEqual(len(picks), 4)
        self.assertEqual(picks[0]["title"], "Caught at the Airport 😂 GTA 6")
        self.assertEqual(picks[0]["score"], 9)
        self.assertEqual(picks[-1]["score_source"], "built-in")

        # Fallback when AI fails
        with mock.patch.object(ai_mod, "_call_ai_text_for_list", side_effect=RuntimeError("offline")):
            fb_picks, fb_src = ai_mod.ai_rerank_moments(cfg, cands, dur=14800.0, top_n=4)
        self.assertEqual(fb_src, "built-in")
        self.assertEqual(len(fb_picks), 4)
        self.assertTrue(all(p["title"] != "GTA 6: huge reaction" for p in fb_picks))


class CaptionsAndFacecamTopTests(unittest.TestCase):
    def test_word_prob_filtering_phrase_grouping_and_hinglish_lang(self):
        cfg = _make_cfg()
        self.assertEqual(ai_mod.whisper_language(cfg), "en")
        dev_cfg = _make_cfg(whisper={"prompt": "अरे भाई ये क्या हुआ"})
        self.assertEqual(ai_mod.whisper_initial_prompt(dev_cfg), ai_mod._DEFAULT_HINGLISH_PROMPT)
        legacy_cfg = _make_cfg(whisper={"prompt": ai_mod._LEGACY_HINGLISH_PROMPT})
        self.assertEqual(ai_mod.whisper_initial_prompt(legacy_cfg), ai_mod._DEFAULT_HINGLISH_PROMPT)
        hi_cfg = _make_cfg(stream={"language": "hindi"})
        self.assertEqual(ai_mod.whisper_language(hi_cfg), "hi")

        words = [
            {"start": 0.1, "end": 0.3, "text": "garbage", "prob": 0.12},
            {"start": 0.4, "end": 0.7, "text": "Sorry", "prob": 0.91},
            {"start": 0.7, "end": 1.0, "text": "bhai!", "prob": 0.88},
            {"start": 2.1, "end": 2.4, "text": "Guard", "prob": 0.85},
            {"start": 2.4, "end": 2.7, "text": "ruk", "prob": 0.80},
            {"start": 2.7, "end": 3.0, "text": "ja.", "prob": 0.83},
        ]
        filtered = cap_mod.filter_low_confidence_words(words, min_prob=0.30)
        self.assertEqual([w["text"] for w in filtered], ["Sorry", "bhai!", "Guard", "ruk", "ja."])

        groups = cap_mod.group_caption_phrases(filtered, max_words=3, max_pause=0.55)
        self.assertEqual([[w["text"] for w in g] for g in groups], [["Sorry", "bhai!"], ["Guard", "ruk", "ja."]])

        ass = cap_mod.build_ass(cfg, filtered, 0.0, 5.0, "facecam_top")
        self.assertIn("Alignment,MarginL,MarginR,MarginV", ass)
        # Top-right watermark (Alignment=9) and bottom strip captions (Alignment=2, MarginV=125)
        self.assertIn(",9,40,40,28,1", ass)
        self.assertIn(",2,65,65,125,1", ass)

    def test_facecam_top_layout_filter_and_fallback(self):
        cfg = _make_cfg()
        fc_detected = ref_mod.layout_filter(cfg, "facecam_top", {"facecam_top_region": [0.65, 0.60, 0.32, 0.36]})
        self.assertIn("scale=1080:576", fc_detected)
        self.assertIn("scale=1080:984", fc_detected)
        self.assertIn("pad=1080:1920:0:0:#0b101b", fc_detected)
        self.assertIn("iw*0.65", fc_detected)

        # Fallback to config face_region when YuNet found nothing
        fc_fallback = ref_mod.layout_filter(cfg, "facecam_top", {})
        self.assertIn("iw*0.7", fc_fallback)
        self.assertIn("ih*0.62", fc_fallback)

    def test_voiceover_captions_replace_original_transcript(self):
        from stream_clipper import pipeline as pip_mod
        cfg = _make_cfg()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "raw.mp4").write_bytes(b"fake")
            (d / "voice_track.wav").write_bytes(b"fakewav")
            (d / "meta.json").write_text(json.dumps({"voice_text": "Bhai guard pakad liya!"}), encoding="utf-8")
            orig_words = [{"start": 0.5, "end": 1.0, "text": "ORIGINAL_WORD"}]
            vo_words = [
                {"start": 0.4, "end": 0.8, "text": "VO_Bhai", "speaker": "me"},
                {"start": 0.8, "end": 1.2, "text": "VO_Pakad", "speaker": "me"},
            ]
            captured = {}

            def _fake_run(cmd, cwd=None, check=True):
                if "clip.tmp.mp4" in [str(x) for x in cmd]:
                    (Path(cwd) / "clip.tmp.mp4").write_bytes(b"rendered")
                captured["cmd"] = cmd
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(pip_mod, "resolve_layout", return_value=("facecam_top", {})), \
                 mock.patch.object(pip_mod, "build_voiceover_words", return_value=vo_words), \
                 mock.patch.object(pip_mod, "has_audio", return_value=False), \
                 mock.patch.object(pip_mod, "pick_encoder", return_value=["-c:v", "libx264"]), \
                 mock.patch.object(pip_mod, "run", side_effect=_fake_run):
                pip_mod.render_clip(cfg, d, orig_words, 10.0, 45.0, "facecam_top")

            ass_txt = (d / "subs.ass").read_text(encoding="utf-8")
            self.assertIn("VO_Bhai", ass_txt)
            self.assertIn("VO_Pakad", ass_txt)
            self.assertNotIn("ORIGINAL_WORD", ass_txt)


class OnlineReviewTests(unittest.TestCase):
    def test_probe_link_and_remote_source_no_full_download(self):
        from stream_clipper import media as media_mod
        from stream_clipper import pipeline as pip_mod
        cfg = _make_cfg()
        fake_json = json.dumps({
            "title": "CarryisLive GTA VI",
            "uploader": "CarryisLive",
            "duration": 14868,
            "live_status": "was_live",
            "automatic_captions": {"hi": [{"ext": "vtt"}]},
            "heatmap": [{"start_time": 5500, "end_time": 5600, "value": 0.9}],
        })
        with mock.patch.object(media_mod, "run", return_value=mock.Mock(returncode=0, stdout=fake_json, stderr="")):
            info = media_mod.probe_link("https://www.youtube.com/watch?v=CNsD2wIlzwM")
        self.assertTrue(info["ok"])
        self.assertTrue(info["is_url"])
        self.assertEqual(info["suggested_mode"], "vod")
        self.assertTrue(info["has_subs"])
        self.assertTrue(info["has_heatmap"])

        # Live URL auto-suggests live mode
        live_json = json.dumps({"title": "Live Stream", "duration": 0, "live_status": "is_live"})
        with mock.patch.object(media_mod, "run", return_value=mock.Mock(returncode=0, stdout=live_json, stderr="")):
            info_live = media_mod.probe_link("https://www.youtube.com/watch?v=LIVE123")
        self.assertEqual(info_live["suggested_mode"], "live")

        # review_online=True picks clips using subs+heatmap and RemoteStreamSource without calling download_vod
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vtt = d / "source.hi.vtt"
            vtt.write_text("WEBVTT\n\n01:32:10.000 --> 01:32:16.000\nभाई सॉरी भाई सॉरी सॉरी गार्ड पुलिस\n", encoding="utf-8")
            info_p = d / "source.info.json"
            info_p.write_text(fake_json, encoding="utf-8")

            with mock.patch.object(pip_mod.App, "load_clips"), \
                 mock.patch.object(pip_mod.App, "cleanup_raw"):
                app = pip_mod.App(cfg, "vod")
            extracted = []

            def _fake_extract(item):
                extracted.append(item)

            with mock.patch.object(pip_mod, "download_vod", side_effect=AssertionError("should not download full vod")), \
                 mock.patch.object(pip_mod, "fetch_vod_subtitles_and_info", return_value=(vtt, info_p)), \
                 mock.patch.object(pip_mod, "ai_rerank_moments", return_value=([{"t": 5533.0, "win": (5510.0, 5560.0), "category": "getting_caught", "score": 9, "title": "Caught at Airport 😂 GTA 6", "kinds": {"getting_caught"}, "detail": ["test"]}], "built-in")), \
                 mock.patch.object(app, "extract", side_effect=_fake_extract):
                app.run_vod("https://www.youtube.com/watch?v=CNsD2wIlzwM", top=1, options={"review_online": True})
            self.assertIsInstance(app.source, media_mod.RemoteStreamSource)
            self.assertEqual(len(extracted), 1)
            app.shutdown()

    def test_heatmap_peaks_when_no_subtitles_exist(self):
        hm = [
            {"start_time": 100.0, "end_time": 120.0, "value": 0.92},
            {"start_time": 800.0, "end_time": 820.0, "value": 0.65},
        ]
        cands = mom_mod.scan_transcript_candidates([], dur=1200.0, heatmap=hm, top_candidates=10)
        self.assertGreaterEqual(len(cands), 2)
        self.assertAlmostEqual(cands[0]["t"], 110.0, delta=15.0)


if __name__ == "__main__":
    unittest.main()
