"""Tests for the evaluation-only EditCompiler.

Validates:
- CreativePlan -> compiled timeline conversion
- Interval ordering and non-overlapping segments
- Exact total duration preservation
- CUT_TO_BROLL mapping
- HOLD_SHOT continuation
- RETURN_TO_PRIMARY mapping
- Fallback on ambiguous/missing visual family
- Unsupported action fallback
- Original audio preservation metadata
- No changes to production behavior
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

from scripts.edit_compiler import CompiledEdit, EditCompiler


class TestEditCompiler(unittest.TestCase):
    def _create_mock_plan_and_timeline(self, tmp_path: Path):
        plan_file = tmp_path / "planner_v3.json"
        timeline_file = tmp_path / "reference_timeline.json"

        plan_data = {
            "video": "Send this to your friends ❤️.mp4",
            "decisions": [
                {
                    "start": 41.28,
                    "end": 43.68,
                    "transcript": "That you're little alone inside your own head.",
                    "visual_action": "CUT_TO_BROLL",
                    "typography_intent": "EDITORIAL_SERIF",
                    "motion_intent": {"raw_motion_intent": 0.3},
                    "transition_intent": "candidate hard cut",
                },
                {
                    "start": 43.68,
                    "end": 46.92,
                    "transcript": "And when someone reacts to something exactly the way you did,",
                    "visual_action": "RETURN_TO_PRIMARY",
                    "typography_intent": "CLEAN_CAPTION",
                    "motion_intent": {"raw_motion_intent": 0.2},
                    "transition_intent": "candidate hard cut",
                },
                {
                    "start": 46.92,
                    "end": 48.74,
                    "transcript": "that fear disappears for a second.",
                    "visual_action": "CUT_TO_BROLL",
                    "typography_intent": "EMPHASIS_WORD",
                    "motion_intent": {"raw_motion_intent": 0.3},
                    "transition_intent": "candidate hard cut",
                },
                {
                    "start": 48.74,
                    "end": 49.82,
                    "transcript": "You feel understood.",
                    "visual_action": "HOLD_SHOT",
                    "typography_intent": "CLEAN_CAPTION",
                    "motion_intent": {"raw_motion_intent": 0.3},
                    "transition_intent": "none",
                },
                {
                    "start": 49.82,
                    "end": 53.06,
                    "transcript": "That's why your closest friendships are so hard to explain.",
                    "visual_action": "RETURN_TO_PRIMARY",
                    "typography_intent": "CLEAN_CAPTION",
                    "motion_intent": {"raw_motion_intent": 0.2},
                    "transition_intent": "candidate hard cut",
                },
            ],
        }

        timeline_data = {
            "video": "Send this to your friends ❤️.mp4",
            "segments": [
                {"start": 35.0, "end": 41.5, "shot_type": "Speaker A Talking Head"},
                {"start": 41.5, "end": 44.2, "shot_type": "B-roll emotional"},
                {"start": 44.2, "end": 47.13, "shot_type": "Speaker A Talking Head"},
                {"start": 47.13, "end": 50.05, "shot_type": "B-roll cinematic"},
                {"start": 50.05, "end": 58.0, "shot_type": "Speaker A Talking Head"},
            ],
        }

        plan_file.write_text(json.dumps(plan_data), encoding="utf-8")
        timeline_file.write_text(json.dumps(timeline_data), encoding="utf-8")

        return plan_file, timeline_file

    def test_compiled_edit_dataclass(self):
        """Verify CompiledEdit dataclass properties and serialization."""
        edit = CompiledEdit(
            start=41.28,
            end=43.68,
            duration=2.4,
            visual_action="CUT_TO_BROLL",
            target_family="broll",
            source_segment_start=41.5,
            source_segment_end=43.9,
            source_family="broll",
            confidence=0.75,
            fallback_used=False,
            typography_intent="EDITORIAL_SERIF",
            motion_intent={"raw_motion_intent": 0.3},
            transition_intent="candidate hard cut",
            compile_reason="Mapped action CUT_TO_BROLL to B-roll segment",
            transcript="Test transcript",
        )
        d = edit.to_dict()
        self.assertEqual(d["start"], 41.28)
        self.assertEqual(d["end"], 43.68)
        self.assertEqual(d["duration"], 2.4)
        self.assertEqual(d["visual_action"], "CUT_TO_BROLL")
        self.assertEqual(d["target_family"], "broll")
        self.assertEqual(d["source_family"], "broll")
        self.assertFalse(d["fallback_used"])

    def test_plan_timeline_conversion_and_ordering(self):
        """Verify timeline conversion, strict ordering, and non-overlapping intervals."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            plan_file, timeline_file = self._create_mock_plan_and_timeline(tmp_path)
            compiler = EditCompiler()

            dummy_source = tmp_path / "dummy.mp4"
            dummy_source.write_bytes(b"dummy")

            with patch("scripts.edit_compiler.get_video_info") as mock_info, \
                 patch("subprocess.run"):
                info_mock = MagicMock()
                info_mock.duration = 60.0
                info_mock.width = 1200
                info_mock.height = 720
                mock_info.return_value = info_mock

                out_dir = tmp_path / "out"
                result = compiler.compile(
                    plan_path=plan_file,
                    timeline_path=timeline_file,
                    source_video=dummy_source,
                    output_dir=out_dir,
                    slice_start=41.28,
                    slice_end=53.06,
                )

            edits = result["edits"]
            self.assertEqual(len(edits), 5)

            # Test ordering and no overlap
            prev_end = None
            total_dur = 0.0
            for e in edits:
                if prev_end is not None:
                    self.assertLess(abs(e["start"] - prev_end), 1e-4)
                self.assertGreater(e["end"], e["start"])
                total_dur += e["duration"]
                prev_end = e["end"]

            # Exact total duration preservation
            self.assertLess(abs(total_dur - (53.06 - 41.28)), 1e-3)

    def test_action_family_mappings(self):
        """Verify CUT_TO_BROLL, RETURN_TO_PRIMARY, and HOLD_SHOT mapping rules."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            plan_file, timeline_file = self._create_mock_plan_and_timeline(tmp_path)
            compiler = EditCompiler()

            dummy_source = tmp_path / "dummy.mp4"
            dummy_source.write_bytes(b"dummy")

            with patch("scripts.edit_compiler.get_video_info") as mock_info, \
                 patch("subprocess.run"):
                info_mock = MagicMock()
                info_mock.duration = 60.0
                info_mock.width = 1200
                info_mock.height = 720
                mock_info.return_value = info_mock

                out_dir = tmp_path / "out"
                result = compiler.compile(
                    plan_path=plan_file,
                    timeline_path=timeline_file,
                    source_video=dummy_source,
                    output_dir=out_dir,
                    slice_start=41.28,
                    slice_end=53.06,
                )

            edits = result["edits"]

            # Edit 0: CUT_TO_BROLL -> target_family broll, source_family broll
            self.assertEqual(edits[0]["visual_action"], "CUT_TO_BROLL")
            self.assertEqual(edits[0]["target_family"], "broll")
            self.assertEqual(edits[0]["source_family"], "broll")

            # Edit 1: RETURN_TO_PRIMARY -> target_family primary, source_family speaker
            self.assertEqual(edits[1]["visual_action"], "RETURN_TO_PRIMARY")
            self.assertEqual(edits[1]["target_family"], "primary")
            self.assertEqual(edits[1]["source_family"], "speaker")

            # Edit 2: CUT_TO_BROLL -> broll
            self.assertEqual(edits[2]["visual_action"], "CUT_TO_BROLL")
            self.assertEqual(edits[2]["target_family"], "broll")

            # Edit 3: HOLD_SHOT -> broll (continues previous shot family)
            self.assertEqual(edits[3]["visual_action"], "HOLD_SHOT")
            self.assertEqual(edits[3]["target_family"], "broll")
            self.assertEqual(edits[3]["source_family"], "broll")

            # Edit 4: RETURN_TO_PRIMARY -> speaker
            self.assertEqual(edits[4]["visual_action"], "RETURN_TO_PRIMARY")
            self.assertEqual(edits[4]["target_family"], "primary")
            self.assertEqual(edits[4]["source_family"], "speaker")

    def test_fallback_on_missing_source_family(self):
        """Verify fallback behavior when a requested visual family is missing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            plan_file = tmp_path / "plan.json"
            timeline_file = tmp_path / "timeline.json"

            plan_data = {
                "decisions": [
                    {
                        "start": 41.28,
                        "end": 45.0,
                        "transcript": "alone inside your head",
                        "visual_action": "CUT_TO_BROLL",
                    }
                ]
            }
            timeline_data = {
                "segments": [
                    {"start": 40.0, "end": 50.0, "shot_type": "Primary Speaker Talking Head"}
                ]
            }
            plan_file.write_text(json.dumps(plan_data), encoding="utf-8")
            timeline_file.write_text(json.dumps(timeline_data), encoding="utf-8")

            compiler = EditCompiler()
            dummy_source = tmp_path / "dummy.mp4"
            dummy_source.write_bytes(b"dummy")

            with patch("scripts.edit_compiler.get_video_info") as mock_info, \
                 patch("subprocess.run"):
                info_mock = MagicMock()
                info_mock.duration = 60.0
                info_mock.width = 1200
                info_mock.height = 720
                mock_info.return_value = info_mock

                res = compiler.compile(
                    plan_path=plan_file,
                    timeline_path=timeline_file,
                    source_video=dummy_source,
                    output_dir=tmp_path / "out",
                    slice_start=41.28,
                    slice_end=45.0,
                )

            edit = res["edits"][0]
            self.assertTrue(edit["fallback_used"])
            self.assertEqual(edit["source_family"], "fallback_original")
            self.assertIn("fallback", edit["compile_reason"].lower())

    def test_unsupported_action_fallback(self):
        """Verify unsupported action gracefully defaults to primary/conservative behavior."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            plan_file = tmp_path / "plan.json"
            timeline_file = tmp_path / "timeline.json"

            plan_data = {
                "decisions": [
                    {
                        "start": 41.28,
                        "end": 45.0,
                        "transcript": "testing unsupported action",
                        "visual_action": "ZOOM_INTO_FACE_3D_PARALLAX",
                    }
                ]
            }
            timeline_data = {
                "segments": [
                    {"start": 40.0, "end": 50.0, "shot_type": "Primary Speaker Talking Head"}
                ]
            }
            plan_file.write_text(json.dumps(plan_data), encoding="utf-8")
            timeline_file.write_text(json.dumps(timeline_data), encoding="utf-8")

            compiler = EditCompiler()
            dummy_source = tmp_path / "dummy.mp4"
            dummy_source.write_bytes(b"dummy")

            with patch("scripts.edit_compiler.get_video_info") as mock_info, \
                 patch("subprocess.run"):
                info_mock = MagicMock()
                info_mock.duration = 60.0
                info_mock.width = 1200
                info_mock.height = 720
                mock_info.return_value = info_mock

                res = compiler.compile(
                    plan_path=plan_file,
                    timeline_path=timeline_file,
                    source_video=dummy_source,
                    output_dir=tmp_path / "out",
                    slice_start=41.28,
                    slice_end=45.0,
                )

            edit = res["edits"][0]
            self.assertEqual(edit["target_family"], "primary")
            self.assertEqual(edit["source_family"], "speaker")

    def test_audio_preservation_metadata(self):
        """Verify that compilation reports audio preservation and limitations."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            plan_file, timeline_file = self._create_mock_plan_and_timeline(tmp_path)
            compiler = EditCompiler()
            dummy_source = tmp_path / "dummy.mp4"
            dummy_source.write_bytes(b"dummy")

            with patch("scripts.edit_compiler.get_video_info") as mock_info, \
                 patch("subprocess.run"):
                info_mock = MagicMock()
                info_mock.duration = 60.0
                info_mock.width = 1200
                info_mock.height = 720
                mock_info.return_value = info_mock

                res = compiler.compile(
                    plan_path=plan_file,
                    timeline_path=timeline_file,
                    source_video=dummy_source,
                    output_dir=tmp_path / "out",
                    slice_start=41.28,
                    slice_end=53.06,
                )

            self.assertIn("limitations", res)
            self.assertTrue(any("audio track preserved" in lim.lower() for lim in res["limitations"]))


if __name__ == "__main__":
    unittest.main()
