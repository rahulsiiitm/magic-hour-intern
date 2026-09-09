"""Deterministic tests for Day 8 evaluation-only selection and diagnostics."""
import unittest
from dataclasses import asdict, replace
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

from PIL import Image

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_composition import CaptionComposition as Composition
from magic_hour_subtitles.layout import resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from scripts.evaluate_mvp_candidates import build_candidate, eligible_policy, frame_at, timing_audit


class MvpEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(720, 1280, 30, 4)
        self.style, self.layout = resolve_visual_config(
            self.video, StyleConfig(style_v3=True),
            LayoutConfig(position="bottom-center-safe", margin_x=72, margin_y=64, max_lines=2))
        self.words = [Word(t, i*.3, i*.3+.25, aligned_start=i*.3, aligned_end=i*.3+.25)
                      for i, t in enumerate("We build powerful tools today".split())]
        self.plans = analyze_captions([Caption(self.words[:2]), Caption(self.words[2:])])

    def test_short_caption_is_not_forced_into_balanced_or_hero_layout(self):
        for policy in Composition:
            self.assertEqual(eligible_policy(self.plans[0], policy.value), Composition.INLINE)

    def test_no_hero_uses_inline_for_hero_policy(self):
        plan = replace(self.plans[1], v3_hero_index=None)
        self.assertEqual(eligible_policy(plan, "hero-centered"), Composition.INLINE)

    def test_candidate_ablation_preserves_plans_and_composition(self):
        before = [asdict(p) for p in self.plans]
        before_style = asdict(self.style)
        c_style, c_states, c_rows = build_candidate(self.plans, self.video, self.style,
                                                   self.layout, "clean-editorial", "C_typography")
        d_style, d_states, d_rows = build_candidate(self.plans, self.video, self.style,
                                                   self.layout, "clean-editorial", "D_full")
        self.assertEqual(before, [asdict(p) for p in self.plans])
        self.assertEqual(before_style, asdict(self.style))
        self.assertEqual(c_rows, d_rows)
        self.assertFalse(c_style.enable_animation)
        self.assertTrue(d_style.enable_animation)
        for states in (c_states, d_states):
            audit = timing_audit(self.words, states, 4, 30)
            self.assertEqual(audit["early_words"], [])
            self.assertEqual(audit["missing_words"], [])
            self.assertEqual(audit["overlapping_states"], 0)
            self.assertEqual(states[-1].end, 4)

    def test_audit_detects_real_early_onset_and_missing_word(self):
        _, states, _ = build_candidate(self.plans, self.video, self.style,
                                       self.layout, "clean-editorial", "C_typography")
        bad = [replace(s, start=s.start-.1, end=s.end-.1) for s in states]
        audit = timing_audit(self.words, bad, 4, 30)
        self.assertTrue(audit["early_words"])
        self.assertTrue(audit["active_before_onset"])
        missing = timing_audit(self.words, states[:1], 4, 30)
        self.assertTrue(missing["missing_words"])

    def test_repeated_word_occurrences_are_audited_separately(self):
        words = [Word("go", 0, .1), Word("go", .4, .5)]
        plans = analyze_captions([Caption(words)])
        _, states, _ = build_candidate(plans, self.video, self.style,
                                       self.layout, "clean-editorial", "C_typography")
        audit = timing_audit(words, states, 4, 30)
        self.assertEqual([r["first_visible"] for r in audit["words"]], [0, .4])
        self.assertFalse(audit["early_words"])
        self.assertTrue(audit["active_after_acoustic_end"])

    def test_mixed_composition_matches_full_production_context(self):
        plans = analyze_captions([Caption(self.words), Caption([Word("End", 2, 2.2)])])
        _, states, rows = build_candidate(plans, self.video, self.style,
                                          self.layout, "clean-editorial", "D_full")
        self.assertEqual([r["selected_policy"] for r in rows], ["two-line-balanced", "inline"])
        audit = timing_audit([*self.words, Word("End", 2, 2.2)], states, 4, 30)
        self.assertFalse(audit["missing_words"])
        self.assertEqual(audit["overlapping_states"], 0)

    def test_tail_frame_extraction_handles_success_without_an_image(self):
        frame = MagicMock(time=.9)
        frame.to_image.return_value = Image.new("RGB", (8, 8), "red")
        container = MagicMock()
        container.__enter__.return_value.decode.return_value = iter([frame])
        av_mock = MagicMock()
        av_mock.open.return_value = container
        with tempfile.TemporaryDirectory() as tmp, \
             patch("scripts.evaluate_mvp_candidates.run_ffmpeg"), \
             patch.dict("sys.modules", {"av": av_mock}):
            output = frame_at(Path("short-vfr.mp4"), .99, Path(tmp)/"last.png")
            with Image.open(output) as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
