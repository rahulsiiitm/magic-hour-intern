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
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.edit_compiler import CompiledEdit, EditCompiler


@pytest.fixture
def mock_plan_and_timeline(tmp_path):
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


def test_compiled_edit_dataclass():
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
    assert d["start"] == 41.28
    assert d["end"] == 43.68
    assert d["duration"] == 2.4
    assert d["visual_action"] == "CUT_TO_BROLL"
    assert d["target_family"] == "broll"
    assert d["source_family"] == "broll"
    assert not d["fallback_used"]


def test_plan_timeline_conversion_and_ordering(mock_plan_and_timeline, tmp_path):
    """Verify timeline conversion, strict ordering, and non-overlapping intervals."""
    plan_file, timeline_file = mock_plan_and_timeline
    compiler = EditCompiler()

    # Mock FFmpeg execution to test planning logic without invoking external binary
    dummy_source = tmp_path / "dummy.mp4"
    dummy_source.write_bytes(b"dummy")

    with patch("scripts.edit_compiler.get_video_info") as mock_info, \
         patch("subprocess.run") as mock_run:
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
    assert len(edits) == 5

    # Test ordering and no overlap
    prev_end = None
    total_dur = 0.0
    for e in edits:
        if prev_end is not None:
            assert abs(e["start"] - prev_end) < 1e-4, f"Gap or overlap: prev {prev_end}, cur {e['start']}"
        assert e["end"] > e["start"]
        total_dur += e["duration"]
        prev_end = e["end"]

    # Exact total duration preservation
    assert abs(total_dur - (53.06 - 41.28)) < 1e-3


def test_action_family_mappings(mock_plan_and_timeline, tmp_path):
    """Verify CUT_TO_BROLL, RETURN_TO_PRIMARY, and HOLD_SHOT mapping rules."""
    plan_file, timeline_file = mock_plan_and_timeline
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
    assert edits[0]["visual_action"] == "CUT_TO_BROLL"
    assert edits[0]["target_family"] == "broll"
    assert edits[0]["source_family"] == "broll"

    # Edit 1: RETURN_TO_PRIMARY -> target_family primary, source_family speaker
    assert edits[1]["visual_action"] == "RETURN_TO_PRIMARY"
    assert edits[1]["target_family"] == "primary"
    assert edits[1]["source_family"] == "speaker"

    # Edit 2: CUT_TO_BROLL -> broll
    assert edits[2]["visual_action"] == "CUT_TO_BROLL"
    assert edits[2]["target_family"] == "broll"

    # Edit 3: HOLD_SHOT -> broll (continues previous shot family)
    assert edits[3]["visual_action"] == "HOLD_SHOT"
    assert edits[3]["target_family"] == "broll"
    assert edits[3]["source_family"] == "broll"

    # Edit 4: RETURN_TO_PRIMARY -> speaker
    assert edits[4]["visual_action"] == "RETURN_TO_PRIMARY"
    assert edits[4]["target_family"] == "primary"
    assert edits[4]["source_family"] == "speaker"


def test_fallback_on_missing_source_family(tmp_path):
    """Verify fallback behavior when a requested visual family is missing."""
    plan_file = tmp_path / "plan.json"
    timeline_file = tmp_path / "timeline.json"

    # Plan asks for B-roll, but timeline only has primary speaker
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
    # Should flag fallback_used=True and fall back to original slice timing
    assert edit["fallback_used"] is True
    assert edit["source_family"] == "fallback_original"
    assert "fallback" in edit["compile_reason"].lower()


def test_unsupported_action_fallback(tmp_path):
    """Verify unsupported action gracefully defaults to primary/conservative behavior."""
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
    # Unsupported action falls back to primary speaker
    assert edit["target_family"] == "primary"
    assert edit["source_family"] == "speaker"


def test_audio_preservation_metadata(mock_plan_and_timeline, tmp_path):
    """Verify that compilation reports audio preservation and limitations."""
    plan_file, timeline_file = mock_plan_and_timeline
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

    assert "limitations" in res
    assert any("audio track preserved" in lim.lower() for lim in res["limitations"])
