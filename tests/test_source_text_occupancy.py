from __future__ import annotations

import cv2
import numpy as np
import pytest
from dataclasses import replace

from magic_hour_subtitles._1_understanding.vision import text_evidence
from magic_hour_subtitles._1_understanding.occupancy.detectors.source_text import (
    DETECTOR_ID,
    DETECTOR_VERSION,
    SourceTextRegionDetector,
)
from magic_hour_subtitles._1_understanding.occupancy.registry import (
    OccupancyDetectorRegistry,
    build_default_registry,
)
from magic_hour_subtitles._1_understanding.occupancy.track import (
    SCHEMA_VERSION,
    OccupancyClass,
    OccupancyRegion,
    OccupancyTrack,
    make_evidence,
)
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FrameAnalysis,
    LayoutConfig,
    Tone,
    VideoInfo,
    Word,
)


VIDEO = VideoInfo(160, 90, 30.0, 4.0)


def _frame(
    lines: list[tuple[str, tuple[int, int], float]],
    timestamp: float,
    *,
    scene_cut: bool = False,
    person_rect: tuple[int, int, int, int] | None = None,
) -> FrameAnalysis:
    gray = np.full((90, 160), 35, dtype=np.uint8)
    for text, origin, scale in lines:
        cv2.putText(
            gray, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
            scale, 235, 1, cv2.LINE_AA,
        )
    clutter = cv2.Canny(gray, 60, 160)
    person = np.zeros_like(gray)
    if person_rect is not None:
        x0, y0, x1, y1 = person_rect
        person[y0:y1, x0:x1] = 255
    return FrameAnalysis(
        timestamp=timestamp,
        frame_index=round(timestamp * 30),
        map_width=160,
        map_height=90,
        person_map=person,
        clutter_map=clutter,
        motion_map=np.zeros_like(gray),
        gray_map=gray,
        scene_cut=scene_cut,
    )


def _detect(lines, count=3, **kwargs):
    frames = [_frame(lines, index * 0.2, **kwargs) for index in range(count)]
    return SourceTextRegionDetector().detect(frames, VIDEO)


def test_large_single_line_slide_heading_detected():
    regions = _detect([("BIG HEADING", (10, 35), 0.65)])
    assert regions
    assert all(region.kind == "source_text" for region in regions)


def test_multiline_instructional_board_text_detected_as_bounded_regions():
    lines = [
        ("VOICE BODY WORDS", (7, 24), 0.42),
        ("ROOKIE PRACTICE", (10, 48), 0.42),
        ("NATURAL DELIVERY", (8, 70), 0.42),
    ]
    regions = _detect(lines)
    assert len(regions) >= 2
    assert all((r.rect[2] - r.rect[0]) * (r.rect[3] - r.rect[1]) <= 0.35 for r in regions)


def test_burned_subtitle_band_detected():
    regions = _detect([("THIS IS A SUBTITLE", (18, 80), 0.45)])
    assert any(region.rect[1] > 0.65 for region in regions)


def test_changing_subtitle_words_keep_one_temporal_band():
    frames = [
        _frame([("FIRST SUBTITLE", (25, 80), 0.45)], 0.0),
        _frame([("OTHER SUBTITLE", (22, 80), 0.45)], 0.2),
        _frame([("THIRD SUBTITLE", (24, 80), 0.45)], 0.4),
    ]
    regions = SourceTextRegionDetector().detect(frames, VIDEO)
    assert len(regions) == 1
    assert dict(regions[0].evidence)["temporal_support"] == 3


def test_single_frame_text_does_not_create_a_placement_exclusion():
    regions = _detect([("BIG HEADING", (10, 35), 0.65)], count=1)
    assert regions == []


def test_stable_strong_text_can_be_forbidden():
    regions = _detect([("BIG HEADING", (10, 35), 0.65)], count=2)
    assert any(region.cls is OccupancyClass.FORBIDDEN for region in regions)


def test_weak_ambiguous_text_remains_costly():
    regions = _detect([("SMALL", (20, 35), 0.45)], count=2)
    assert all(region.cls is OccupancyClass.COSTLY for region in regions)


def test_tiny_logo_is_rejected():
    assert _detect([("LOGO", (2, 8), 0.20)]) == []


def test_isolated_product_label_is_rejected():
    assert _detect([("AI", (70, 45), 0.25)]) == []


def test_person_attached_text_never_forbidden():
    regions = _detect(
        [("SHIRT WORDS", (30, 50), 0.55)],
        person_rect=(20, 25, 145, 70),
    )
    assert all(region.cls is OccupancyClass.COSTLY for region in regions)


def test_canny_rich_checkerboard_does_not_emit_text_region():
    gray = np.indices((90, 160)).sum(axis=0) % 2 * 255
    gray = gray.astype(np.uint8)
    frame = FrameAnalysis(
        0.0, 0, 160, 90,
        np.zeros_like(gray), cv2.Canny(gray, 60, 160), np.zeros_like(gray),
        gray_map=gray,
    )
    assert SourceTextRegionDetector().detect([frame], VIDEO) == []


def test_empty_gray_and_clutter_maps_return_empty():
    empty = np.empty((0, 0), dtype=np.uint8)
    frame = FrameAnalysis(0.0, 0, 0, 0, empty, empty, empty, gray_map=empty)
    assert SourceTextRegionDetector().detect([frame], VIDEO) == []


def test_region_ordering_is_deterministic():
    lines = [("LEFT WORDS", (3, 30), 0.45), ("RIGHT WORDS", (82, 70), 0.40)]
    first = _detect(lines)
    second = _detect(lines)
    assert first == second
    assert first == sorted(first, key=lambda region: (region.t_start, region.rect))


def test_source_text_detector_can_be_registered_explicitly():
    registry = OccupancyDetectorRegistry()
    registry.register(SourceTextRegionDetector())
    assert registry.detector_identities() == ((DETECTOR_ID, DETECTOR_VERSION),)


def test_default_production_registry_includes_source_text_detector():
    assert DETECTOR_ID in build_default_registry().list_ids()


def test_detector_failure_remains_isolated():
    class BrokenDetector:
        id = "broken.v1"
        version = "1.0.0"

        def detect(self, frames, video_info):
            raise RuntimeError("expected failure")

    registry = OccupancyDetectorRegistry()
    registry.register(BrokenDetector())
    registry.register(SourceTextRegionDetector())
    frames = [_frame([("BIG HEADING", (10, 35), 0.65)], index * 0.2) for index in range(2)]
    track = registry.run_all(frames, VIDEO)
    assert any(region.detector_id == DETECTOR_ID for region in track.regions)


def _placement_setup():
    video = VideoInfo(720, 1280, 30.0, 10.0)
    layout = LayoutConfig(margin_x=36, margin_y=60)
    caption = CaptionPlan(
        caption=Caption([Word("Hello world", 1.0, 3.0)]),
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle("#fff", "#ff0", "#ff0"),
    )
    empty = np.zeros((100, 60), dtype=np.uint8)
    frame = FrameAnalysis(2.0, 60, 60, 100, empty, empty, empty)
    return video, layout, [caption], [frame], [(200, 60)]


def _source_region(rect):
    return OccupancyRegion(
        rect=rect,
        kind="source_text",
        cls=OccupancyClass.FORBIDDEN,
        confidence=0.95,
        t_start=0.5,
        t_end=3.5,
        detector_id=DETECTOR_ID,
        evidence=make_evidence(),
    )


def test_existing_placement_path_avoids_forbidden_source_text():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner

    video, layout, captions, frames, sizes = _placement_setup()
    track = OccupancyTrack(SCHEMA_VERSION, (_source_region((0.1, 0.70, 0.9, 0.98)),))
    result = PlacementPlanner(video, layout, occupancy_track=track).plan(
        captions, frames, sizes
    )[0]
    assert result.placement.name != "bottom-center"


def test_all_forbidden_preserves_deterministic_degraded_fallback():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner

    video, layout, captions, frames, sizes = _placement_setup()
    track = OccupancyTrack(SCHEMA_VERSION, (_source_region((0.0, 0.0, 1.0, 1.0)),))
    first = PlacementPlanner(video, layout, occupancy_track=track).plan(captions, frames, sizes)[0]
    second = PlacementPlanner(video, layout, occupancy_track=track).plan(captions, frames, sizes)[0]
    assert first.degraded and first.fallback_reason == "all_candidates_forbidden_degraded"
    assert first.placement.name == second.placement.name


def test_source_text_never_makes_top_or_upper_anchor_reachable():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner

    video, layout, captions, frames, sizes = _placement_setup()
    track = OccupancyTrack(SCHEMA_VERSION, (_source_region((0.0, 0.70, 1.0, 1.0)),))
    result = PlacementPlanner(video, layout, production=True, occupancy_track=track).plan(
        captions, frames, sizes
    )[0]
    assert not result.placement.name.lower().startswith(("top", "upper"))


def _detailed_frame(timestamp, text="BURNED SUBTITLE", *, scene_cut=False):
    gray = np.full((540, 960), 35, dtype=np.uint8)
    cv2.putText(gray, text, (490, 290), cv2.FONT_HERSHEY_SIMPLEX,
                .75, 255, 2, cv2.LINE_AA)
    frame = _frame([], timestamp)
    return replace(frame, **text_evidence(gray, frame.person_map), scene_cut=scene_cut)


def test_high_resolution_luma_recovers_text_missing_from_occupancy_maps():
    frames = [_detailed_frame(t) for t in (0., .2, .4)]
    regions = SourceTextRegionDetector().detect(frames, VIDEO)
    assert len(regions) == 1
    assert regions[0].cls is OccupancyClass.FORBIDDEN
    assert regions[0].rect[0] > .45
    assert not np.any(frames[0].gray_map != 35)


def test_text_interval_stops_at_disappearance_and_does_not_exclude_later_captions():
    frames = [_detailed_frame(t, "BURNED SUBTITLE" if t < .6 else "")
              for t in (0., .2, .4, .6, .8, 1.)]
    regions = SourceTextRegionDetector().detect(frames, VIDEO)
    assert len(regions) == 1
    assert regions[0].t_end == pytest.approx(.5)
    assert not OccupancyTrack(SCHEMA_VERSION, tuple(regions)).active(.6, 1.)


def test_cut_splits_text_tracks_without_extrapolating_across_it():
    frames = [_detailed_frame(t, scene_cut=t == .4) for t in (0., .2, .4, .6)]
    regions = SourceTextRegionDetector().detect(frames, VIDEO)
    assert len(regions) == 2
    assert regions[0].t_end <= .2
    assert regions[1].t_start == .4


def test_changing_words_reserve_the_observed_envelope_instead_of_median_width():
    frames = [_detailed_frame(t, text) for t,text in
              ((0., "SOURCE TEXT"), (.2, "SOURCE TEXT HERE"), (.4, "SOURCE TEXT"))]
    regions = SourceTextRegionDetector().detect(frames, VIDEO)
    assert len(regions) == 1
    widest = frames[1].text_blocks[0]['rect']
    assert regions[0].rect[2] >= widest[2]


@pytest.mark.parametrize("policy", ["redline", "sara", "reading-line"])
def test_template_placement_routes_avoid_detected_text_without_moving_speech(policy):
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles.core.models import FaceDirectionEvidence

    video = VideoInfo(960, 540, 30., 4.)
    captions = [CaptionPlan(Caption([Word("New caption", .1, .5)]),
                            Tone.NEUTRAL, (), CaptionStyle("#fff", "#ff0", "#ff0"))]
    frames = [replace(_detailed_frame(t), face_directions=(
        FaceDirectionEvidence((.25,.25,.45,.65), "right", .95),)) for t in (0., .2, .4)]
    track = OccupancyTrack(SCHEMA_VERSION, tuple(SourceTextRegionDetector().detect(frames, video)))
    assert track.regions
    planner = PlacementPlanner(video, LayoutConfig(), production=True,
                               face_side_only=True, occupancy_track=track)
    if policy == "redline":
        result = planner.plan(captions, frames, [(140, 45)])[0]
    elif policy == "sara":
        result = planner.plan_fixed_face_side(captions, frames, [(140, 45)])[0]
    else:
        result = planner.plan_reading_line(captions, frames, [(140, 45)],
            safe_area=resolve_platform_safe_area(None, 960, 540), anchor=("top", .45))[0]
    p = result.placement
    rect = (p.x/960, p.y/540, (p.x+p.width)/960, (p.y+p.height)/540)
    assert not any(region.overlaps_rect(rect) for region in track.regions)
    assert result.caption_plan.caption is captions[0].caption
    assert not result.degraded


def test_the_vision_pass_keeps_text_evidence_not_the_full_size_luma():
    from dataclasses import fields
    from magic_hour_subtitles.core.models import FrameAnalysis
    gray = np.zeros((540, 960), dtype=np.uint8)
    gray[60:480] = 35  # letterbox bars above row 60 and from row 480
    cv2.putText(gray, "BURNED SUBTITLE", (490, 290), cv2.FONT_HERSHEY_SIMPLEX, .75, 255, 2, cv2.LINE_AA)
    evidence = text_evidence(gray, None)
    assert len(evidence["text_blocks"]) == 1 and evidence["text_blocks"][0]["rect"][0] > .45
    assert evidence["lit_box"] == (0., 60 / 540, 1., 480 / 540)
    # A long video keeps these small tuples per sampled frame, never the luma.
    assert {f.name for f in fields(FrameAnalysis)} >= {"text_blocks", "lit_box"}
    assert "text_gray_map" not in {f.name for f in fields(FrameAnalysis)}
