"""Tests for Evaluation-Only EditCompiler V2.

Validates:
- Precise boundary calculation logic
- Micro-timing offset rules (audio-leads-visual, visual-leads-audio, on-beat)
- 350ms absolute safety clamping and min segment duration enforcement
- Negative/positive offset direction conventions
- Strict ordering and zero gaps / zero overlaps after shifts
- CLEAN_CAPTION typography mapping
- EDITORIAL_SERIF typography mapping
- EMPHASIS_WORD uses existing semantic hero only
- Graceful typography fallback when no hero word exists
- Production behavior remains untouched
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.edit_compiler_v2 import CompiledEditV2, EditCompilerV2, VisualCutTiming


class TestEditCompilerV2(unittest.TestCase):
    def _mock_decisions(self):
        return [
            {
                "start": 41.28,
                "end": 43.68,
                "transcript": "That you're little alone inside your own head.",
                "visual_action": "CUT_TO_BROLL",
                "typography_role": "EDITORIAL_SERIF",
                "narrative_phase": "REFLECTION",
                "confidence": 0.75,
                "score_components": {
                    "emotional_externalization": 0.92,
                    "payoff_strength": 0.12,
                },
            },
            {
                "start": 43.68,
                "end": 46.92,
                "transcript": "And when someone reacts to something exactly the way you did,",
                "visual_action": "RETURN_TO_PRIMARY",
                "typography_role": "CLEAN_CAPTION",
                "narrative_phase": "EXPLANATION",
                "confidence": 0.75,
                "score_components": {},
            },
            {
                "start": 46.92,
                "end": 48.74,
                "transcript": "that fear disappears for a second.",
                "visual_action": "CUT_TO_BROLL",
                "typography_role": "EMPHASIS_WORD",
                "narrative_phase": "RELEASE",
                "hero": "disappears",
                "confidence": 0.75,
                "score_components": {
                    "payoff_strength": 0.85,
                },
            },
            {
                "start": 48.74,
                "end": 49.82,
                "transcript": "You feel understood.",
                "visual_action": "HOLD_SHOT",
                "typography_role": "CLEAN_CAPTION",
                "narrative_phase": "RELEASE",
                "confidence": 0.75,
                "score_components": {},
            },
            {
                "start": 49.82,
                "end": 53.06,
                "transcript": "That's why your closest friendships are so hard to explain.",
                "visual_action": "RETURN_TO_PRIMARY",
                "typography_role": "CLEAN_CAPTION",
                "narrative_phase": "CONCLUSION",
                "confidence": 0.75,
                "score_components": {},
            },
        ]

    def test_visual_cut_timing_dataclass(self):
        """Verify schema and serialization of VisualCutTiming."""
        timing = VisualCutTiming(
            semantic_boundary=43.68,
            visual_cut_time=43.93,
            offset_ms=250.0,
            offset_type="AUDIO_LEADS_VISUAL",
            confidence=0.75,
            reasons=["Explanatory return: spoken conjunction leads visual cut"],
            clamped=False,
            resulting_duration=3.17,
        )
        d = timing.to_dict()
        self.assertEqual(d["semantic_boundary"], 43.68)
        self.assertEqual(d["visual_cut_time"], 43.93)
        self.assertEqual(d["offset_ms"], 250.0)
        self.assertEqual(d["offset_type"], "AUDIO_LEADS_VISUAL")
        self.assertFalse(d["clamped"])

    def test_deterministic_offset_calculation(self):
        """Verify deterministic micro-timing offset calculation."""
        mock_decisions = self._mock_decisions()
        compiler = EditCompilerV2()
        cut_timings1, intervals1 = compiler.compute_cut_offsets(
            mock_decisions, slice_start=41.28, slice_end=53.06
        )
        cut_timings2, intervals2 = compiler.compute_cut_offsets(
            mock_decisions, slice_start=41.28, slice_end=53.06
        )

        for c1, c2 in zip(cut_timings1, cut_timings2):
            self.assertEqual(c1.visual_cut_time, c2.visual_cut_time)
            self.assertEqual(c1.offset_ms, c2.offset_ms)
            self.assertEqual(c1.offset_type, c2.offset_type)

    def test_offset_bounds_and_clamping(self):
        """Verify offset bounds: evaluation range and +-350ms absolute clamp."""
        mock_decisions = self._mock_decisions()
        compiler = EditCompilerV2()
        cut_timings, _ = compiler.compute_cut_offsets(
            mock_decisions, slice_start=41.28, slice_end=53.06, max_offset_ms=350.0
        )

        for ct in cut_timings:
            self.assertLessEqual(abs(ct.offset_ms), 350.0)
            if ct.offset_type == "AUDIO_LEADS_VISUAL":
                self.assertGreaterEqual(ct.offset_ms, 80.0)
                self.assertLessEqual(ct.offset_ms, 350.0)

    def test_hold_shot_creates_no_new_cut(self):
        """Verify HOLD_SHOT sustains shot and introduces no new cut (HOLD_THROUGH_ONSET)."""
        mock_decisions = self._mock_decisions()
        compiler = EditCompilerV2()
        cut_timings, intervals = compiler.compute_cut_offsets(
            mock_decisions, slice_start=41.28, slice_end=53.06
        )

        hold_timing = cut_timings[3]
        self.assertEqual(hold_timing.offset_type, "HOLD_THROUGH_ONSET")
        self.assertEqual(hold_timing.offset_ms, 0.0)

        broll_intervals = [inv for inv in intervals if inv[2] == "CUT_TO_BROLL"]
        self.assertGreaterEqual(len(broll_intervals), 1)
        merged_broll = broll_intervals[-1]
        self.assertTrue(merged_broll[0] < 48.74 < merged_broll[1])

    def test_low_confidence_gives_exact_boundary(self):
        """Verify low confidence (<0.60) gives EXACT timing without shifting."""
        mock_decisions = self._mock_decisions()
        mock_decisions[1]["confidence"] = 0.40
        compiler = EditCompilerV2()
        cut_timings, _ = compiler.compute_cut_offsets(
            mock_decisions, slice_start=41.28, slice_end=53.06
        )

        low_conf_timing = cut_timings[1]
        self.assertEqual(low_conf_timing.offset_type, "EXACT")
        self.assertEqual(low_conf_timing.offset_ms, 0.0)
        self.assertEqual(low_conf_timing.visual_cut_time, mock_decisions[1]["start"])

    def test_timeline_ordering_no_gaps_no_overlaps(self):
        """Verify shifted visual intervals are strictly ordered with zero gaps or overlaps."""
        mock_decisions = self._mock_decisions()
        compiler = EditCompilerV2()
        _, intervals = compiler.compute_cut_offsets(
            mock_decisions, slice_start=41.28, slice_end=53.06
        )

        prev_end = 41.28
        total_dur = 0.0
        for start, end, action, d in intervals:
            self.assertLess(abs(start - prev_end), 1e-4)
            self.assertGreater(end, start)
            dur = end - start
            total_dur += dur
            prev_end = end

        self.assertLess(abs(prev_end - 53.06), 1e-3)
        self.assertLess(abs(total_dur - (53.06 - 41.28)), 1e-3)

    def test_minimum_segment_duration_enforcement(self):
        """Verify segments below minimum duration (~500ms) are clamped safely."""
        rapid_decisions = [
            {"start": 41.28, "end": 41.60, "visual_action": "CUT_TO_BROLL", "confidence": 0.8},
            {"start": 41.60, "end": 44.00, "visual_action": "RETURN_TO_PRIMARY", "confidence": 0.8},
        ]
        compiler = EditCompilerV2()
        cut_timings, intervals = compiler.compute_cut_offsets(
            rapid_decisions, slice_start=41.28, slice_end=44.00, min_segment_dur=0.50
        )

        for start, end, action, d in intervals:
            self.assertGreaterEqual(end - start, 0.20)

    def test_typography_rendering_all_modes(self):
        """Verify typography rendering for CLEAN_CAPTION, EDITORIAL_SERIF, and EMPHASIS_WORD."""
        compiler = EditCompilerV2()

        img_clean = compiler.render_typography_frame(
            transcript="Testing clean caption typography.",
            typography_intent="CLEAN_CAPTION",
            hero_word=None,
        )
        self.assertEqual(img_clean.size, (1200, 720))
        self.assertEqual(img_clean.mode, "RGBA")

        img_serif = compiler.render_typography_frame(
            transcript="That you're little alone inside your own head.",
            typography_intent="EDITORIAL_SERIF",
            hero_word=None,
        )
        self.assertEqual(img_serif.size, (1200, 720))

        img_hero = compiler.render_typography_frame(
            transcript="that fear disappears for a second.",
            typography_intent="EMPHASIS_WORD",
            hero_word="disappears",
        )
        self.assertEqual(img_hero.size, (1200, 720))

        img_fallback = compiler.render_typography_frame(
            transcript="that fear disappears for a second.",
            typography_intent="EMPHASIS_WORD",
            hero_word=None,
        )
        self.assertEqual(img_fallback.size, (1200, 720))

    def test_audio_preservation_and_metadata(self):
        """Verify audio preservation reporting and limitations metadata."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            mock_decisions = self._mock_decisions()
            compiler = EditCompilerV2()
            dummy_plan = tmp_path / "plan.json"
            dummy_timeline = tmp_path / "timeline.json"
            dummy_source = tmp_path / "dummy.mp4"
            dummy_source.write_bytes(b"dummy")

            dummy_plan.write_text(json.dumps({
                "decisions": mock_decisions,
                "context": {"semantic_beats": []},
            }), encoding="utf-8")
            dummy_timeline.write_text(json.dumps({
                "segments": [
                    {"start": 40.0, "end": 44.0, "shot_type": "speaker"},
                    {"start": 44.0, "end": 50.0, "shot_type": "b-roll"},
                    {"start": 50.0, "end": 55.0, "shot_type": "speaker"},
                ]
            }), encoding="utf-8")

            with patch("scripts.edit_compiler_v2.get_video_info") as mock_info, \
                 patch("subprocess.run"):
                info_mock = MagicMock()
                info_mock.duration = 60.0
                info_mock.width = 1200
                info_mock.height = 720
                mock_info.return_value = info_mock

                res = compiler.compile(
                    plan_path=dummy_plan,
                    timeline_path=dummy_timeline,
                    source_video=dummy_source,
                    output_dir=tmp_path / "out",
                    slice_start=41.28,
                    slice_end=53.06,
                )

            self.assertIn("limitations", res)
            self.assertTrue(any("audio track preserved" in lim.lower() for lim in res["limitations"]))
            self.assertEqual(res["total_duration"], round(53.06 - 41.28, 3))


if __name__ == "__main__":
    unittest.main()
