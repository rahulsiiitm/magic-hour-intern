"""Focused deterministic tests for Podcast Placement V1.1 candidate."""
from dataclasses import replace
import pytest

from magic_hour_subtitles.core.models import (
    CaptionPlan, LayoutConfig, RenderedWord, SubtitleState, VideoInfo
)
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    BOTTOM_CENTER_SAFE, LEFT_MIDDLE, RIGHT_MIDDLE,
    PodcastPlacementPlanner, PodcastStabilityConfig, trim_post_speech_tails_at_cuts
)
from test_podcast_placement import _make_frame_analysis, _make_plan


def _make_fa(
    timestamp: float,
    frame_index: int,
    person_boxes: list[tuple[float, float, float, float]],
    person_confidence: float = 0.9,
    scene_cut: bool = False,
):
    fa = _make_frame_analysis(timestamp, frame_index, person_boxes, scene_cut=scene_cut)
    return replace(fa, person_confidence=person_confidence)


@pytest.fixture
def video_info():
    return VideoInfo(width=1280, height=720, fps=30.0, duration=30.0)


@pytest.fixture
def layout_config():
    return LayoutConfig(margin_x=60, margin_y=40)


def test_zero_sample_caption_borrows_nearby_valid_sample(video_info, layout_config):
    # Caption is 100ms from 0.2 to 0.3s (midpoint 0.25s).
    # Nearest 2-fps frame is at 0.5s (distance 0.25s <= 0.50s max_borrow).
    # Person is on the right side (.75), so LEFT_MIDDLE is safe.
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v1_1=True, max_borrow_sample_distance_seconds=0.50)
    )
    plan = _make_plan("One", 0.2, 0.3)
    frame = _make_fa(0.5, 0, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.95)

    placements, decisions = planner.plan_placements([plan], [frame])
    assert decisions[0].zero_sample_recovered is True
    assert decisions[0].final_placement == LEFT_MIDDLE
    assert decisions[0].selection_reason == "borrowed_sample_selection"


def test_sample_too_far_is_rejected(video_info, layout_config):
    # Caption is from 0.1 to 0.2s (midpoint 0.15s).
    # Nearest frame is at 1.0s (distance 0.85s > 0.50s).
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v1_1=True, max_borrow_sample_distance_seconds=0.50)
    )
    plan = _make_plan("One", 0.1, 0.2)
    frame = _make_fa(1.0, 0, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.95)

    placements, decisions = planner.plan_placements([plan], [frame])
    assert decisions[0].zero_sample_recovered is False
    assert decisions[0].final_placement == BOTTOM_CENTER_SAFE
    assert decisions[0].fallback_reason == "no_visual_samples"


def test_sample_across_cut_is_rejected(video_info, layout_config):
    # Caption is from 0.6 to 0.7s (midpoint 0.65s). Frame is at 0.5s.
    # Cut occurs at 0.55s between the frame and caption.
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v1_1=True, max_borrow_sample_distance_seconds=0.50)
    )
    plan = _make_plan("One", 0.6, 0.7)
    frame = _make_fa(0.5, 0, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.95)
    cut_frame = _make_fa(0.55, 1, [], scene_cut=True)

    placements, decisions = planner.plan_placements([plan], [frame, cut_frame])
    assert decisions[0].zero_sample_recovered is False
    assert decisions[0].final_placement == BOTTOM_CENTER_SAFE


def test_recent_reliable_anchor_survives_temporary_detector_uncertainty(video_info, layout_config):
    # Plan 0: reliable sample at 0.5s sets LEFT_MIDDLE (person on right).
    # Plan 1: at 1.5s, confidence drops to 0.50 (< 0.66). Staleness = 1.0s <= 2.0s.
    # Anchor LEFT_MIDDLE should be retained.
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v1_1=True, max_stale_evidence_seconds=2.0)
    )
    plan0 = _make_plan("First phrase", 0.0, 1.0)
    plan1 = _make_plan("Second phrase", 1.2, 2.0)

    f0 = _make_fa(0.5, 0, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.95)
    f1 = _make_fa(1.5, 1, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.50)

    _, decisions = planner.plan_placements([plan0, plan1], [f0, f1])
    assert decisions[0].final_placement == LEFT_MIDDLE
    assert decisions[1].final_placement == LEFT_MIDDLE
    assert decisions[1].retained_during_uncertainty is True
    assert decisions[1].selection_reason == "uncertainty_retained_safe_anchor"


def test_stale_evidence_eventually_falls_back(video_info, layout_config):
    # Plan 0: reliable at 0.5s sets LEFT_MIDDLE.
    # Plan 1: at 4.0s (3.5s later > 2.0s max staleness).
    # Frame at 4.5s has confidence 0.50 (< 0.66).
    # Stale evidence window expired, so it must fall back to bottom-center.
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v1_1=True, max_stale_evidence_seconds=2.0)
    )
    plan0 = _make_plan("First phrase", 0.0, 1.0)
    plan1 = _make_plan("Delayed phrase", 4.0, 5.0)

    f0 = _make_fa(0.5, 0, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.95)
    f1 = _make_fa(4.5, 1, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.50)

    _, decisions = planner.plan_placements([plan0, plan1], [f0, f1])
    assert decisions[0].final_placement == LEFT_MIDDLE
    assert decisions[1].final_placement == BOTTOM_CENTER_SAFE
    assert decisions[1].stale_evidence_fallback is True
    assert decisions[1].selection_reason == "stale_evidence_fallback"


def test_reliable_unsafe_evidence_escapes_immediately(video_info, layout_config):
    # Plan 0: person on right, sets LEFT_MIDDLE.
    # Plan 1: person moves to left (person at 0.25), confirmed with high confidence (0.92).
    # LEFT_MIDDLE becomes unsafe, so it must immediately escape to RIGHT_MIDDLE!
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v1_1=True, max_stale_evidence_seconds=2.0)
    )
    plan0 = _make_plan("First phrase", 0.0, 1.0)
    plan1 = _make_plan("Second phrase", 1.2, 2.0)

    f0 = _make_fa(0.5, 0, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.95)
    f1 = _make_fa(1.5, 1, [(0.25, 0.5, 0.3, 0.8)], person_confidence=0.92)

    _, decisions = planner.plan_placements([plan0, plan1], [f0, f1])
    assert decisions[0].final_placement == LEFT_MIDDLE
    assert decisions[1].final_placement == RIGHT_MIDDLE
    assert decisions[1].selection_reason == "unsafe_escape"


def test_post_speech_hold_is_clipped_at_shot_cut():
    # Caption speech ends at 8.0s. Renderer hold extends state to 10.0s.
    # Shot cut occurs at 8.5s (strictly during the post-speech tail).
    # The tail must be clipped to end exactly at 8.5s.
    plan = _make_plan("passing that law.", 7.0, 8.0)
    word = plan.caption.words[-1]
    state = SubtitleState(
        rendered_words=[RenderedWord(word.text, 10, 20, raw_start=word.start, raw_end=word.end)],
        start=7.8,
        end=10.0,
    )
    trimmed, records = trim_post_speech_tails_at_cuts([state], [plan], [8.5])
    assert len(trimmed) == 1
    assert trimmed[0].end == 8.5
    assert len(records) == 1
    assert records[0]["cut_timestamp"] == 8.5
    assert records[0]["clipped_duration"] == pytest.approx(1.5)


def test_caption_never_clipped_before_speech_ends():
    # Caption speech runs from 7.0 to 9.0s. Cut occurs at 8.5s (during active speech).
    # Cut must NOT clip the caption! Speech must be preserved!
    plan = _make_plan("active spoken words", 7.0, 9.0)
    word = plan.caption.words[-1]
    state = SubtitleState(
        rendered_words=[RenderedWord(word.text, 10, 20, raw_start=word.start, raw_end=word.end)],
        start=8.0,
        end=9.5,
    )
    trimmed, records = trim_post_speech_tails_at_cuts([state], [plan], [8.5])
    assert len(trimmed) == 1
    assert trimmed[0].end == 9.5
    assert len(records) == 0


def test_no_cut_means_existing_hold_unchanged():
    # No cuts occur. State end must remain completely unchanged.
    plan = _make_plan("normal caption", 1.0, 2.0)
    word = plan.caption.words[-1]
    state = SubtitleState(
        rendered_words=[RenderedWord(word.text, 10, 20, raw_start=word.start, raw_end=word.end)],
        start=1.0,
        end=4.0,
    )
    trimmed, records = trim_post_speech_tails_at_cuts([state], [plan], [])
    assert trimmed[0].end == 4.0
    assert len(records) == 0


def test_existing_v1_behavior_unchanged_when_v1_1_disabled(video_info, layout_config):
    # When enable_v1_1 is False (default), a zero-sample caption falls back to bottom-center.
    planner_v1 = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v1_1=False)
    )
    plan = _make_plan("One", 0.2, 0.3)
    frame = _make_fa(0.5, 0, [(0.75, 0.5, 0.3, 0.8)], person_confidence=0.95)

    _, decisions_v1 = planner_v1.plan_placements([plan], [frame])
    assert decisions_v1[0].final_placement == BOTTOM_CENTER_SAFE
    assert decisions_v1[0].fallback_reason == "no_visual_samples"
