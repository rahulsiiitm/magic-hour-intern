"""Structural proposals stay bounded and use the existing Layer 4 authority."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import numpy as np
import pytest

from magic_hour_subtitles._1_understanding.analysis_bundle import AnalysisBundle
from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisManifest
from magic_hour_subtitles._1_understanding.occupancy.track import EMPTY_TRACK
from magic_hour_subtitles._3_creative.placement.candidates import (
    CandidateConfig, CandidateProposal, deduplicate_candidates, generate_placement_candidates,
)
from magic_hour_subtitles._3_creative.placement.contracts import PlacementScene
from magic_hour_subtitles._3_creative.placement.podcast_placement import compute_placement_coordinates
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    Caption, CaptionPlan, CaptionStyle, FrameAnalysis, LayoutConfig,
    StyleConfig, Tone, VideoInfo, Word,
)


def fixture_scene(width=1280, height=720, *, evidence=True, two_subjects=False):
    video = VideoInfo(width, height, 30, 10)
    style, layout = resolve_visual_config(
        video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, shadow_blur=4, shadow_offset=6), LayoutConfig(),
    )
    plan = CaptionPlan(Caption([Word("Exact", 0, .4), Word("placement", .4, 1)]),
                       Tone.NEUTRAL, (1,), CaptionStyle("#FFFFFF", "#FFFFFF", "#FFFF00"),
                       dynamic_hero_index=1)
    person = np.zeros((40, 80), dtype=np.uint8)
    person[8:36, 4:28] = 255
    if two_subjects:
        person[8:36, 52:76] = 255
    empty = np.zeros_like(person)
    frame = FrameAnalysis(.5, 15, 80, 40, person, empty, empty,
                          person_confidence=.9, product_boxes=((.7, .4, .9, .7),))
    manifest = AnalysisManifest("analysis-manifest.v1", "frame-analysis-npz.v1", "fixture", 1,
                                width, height, 10, 30, (), (), ())
    bundle = AnalysisBundle("analysis-bundle.v1", manifest, (frame,), EMPTY_TRACK, ())
    scene = PlacementScene(0, 0, 1, bundle, (0,) if evidence else ())
    return plan, scene, LayoutEngine(video, style, layout)


@pytest.mark.parametrize("width,height", [(1280, 720), (720, 1280)])
def test_seed_parity_determinism_and_unchanged_evidence(width, height):
    plan, scene, engine = fixture_scene(width, height)
    before = deepcopy(plan)
    original_map = scene.analysis.frame_analysis[0].person_map
    contents, writable = original_map.copy(), original_map.flags.writeable
    first = generate_placement_candidates(plan, scene, engine)
    assert first == generate_placement_candidates(plan, scene, engine)
    assert len({candidate.candidate_id for candidate in first}) == len(first)
    for candidate in first:
        assert candidate.visual_bbox == engine.measure_final_visual_bbox(plan, candidate.placement)
        assert not any(part in candidate.placement.name.lower() for part in ("upper", "top"))
    seed = first[0]
    assert seed.placement == compute_placement_coordinates(
        "bottom-center-safe", engine.video, engine.layout, engine.measure_dynamic_caption(plan))
    assert plan == before
    assert scene.analysis.frame_analysis[0].person_map is original_map
    np.testing.assert_array_equal(original_map, contents)
    assert original_map.flags.writeable is writable


@pytest.mark.parametrize("cap", [2, 4, 8, 24])
def test_bounded_measurements(cap):
    plan, scene, engine = fixture_scene()
    creative = tuple(CandidateProposal(f"editorial:{i}", "editorial", .1 + i / 30, .8)
                     for i in range(cap))
    with patch.object(engine, "measure_final_visual_bbox", wraps=engine.measure_final_visual_bbox) as spy:
        result = generate_placement_candidates(plan, scene, engine,
                                              config=CandidateConfig(max_candidates=cap),
                                              creative_proposals=creative)
    assert len(result) <= cap
    assert spy.call_count <= cap


def test_missing_evidence_yields_seeds_only():
    plan, scene, engine = fixture_scene(evidence=False)
    result = generate_placement_candidates(plan, scene, engine)
    assert len(result) == 6
    assert all(candidate.source in ("structural:legacy-safe", "structural:geometry-derived")
               for candidate in result)


def test_low_confidence_does_not_fabricate_subject_relationships():
    plan, scene, engine = fixture_scene()
    frame = replace(scene.analysis.frame_analysis[0], person_confidence=.1, product_boxes=())
    scene = replace(scene, analysis=replace(scene.analysis, frame_analysis=(frame,)))
    result = generate_placement_candidates(plan, scene, engine)
    assert not any(candidate.candidate_id.startswith("relational:") for candidate in result)
    assert any(candidate.candidate_id.startswith("free-space:") for candidate in result)


def test_landscape_relationships_use_actual_subject_and_product_evidence():
    plan, scene, engine = fixture_scene(two_subjects=True)
    result = generate_placement_candidates(plan, scene, engine)
    ids = {candidate.candidate_id for candidate in result}
    assert {"relational:subject-left", "relational:subject-right", "relational:subject-below",
            "relational:opposite-product"} <= ids
    assert ("relational:between-subjects" in ids or any(
        "structural:subject-relative" in candidate.source
        and candidate.candidate_id.startswith("geometry:") for candidate in result
    ))
    assert not any("speaker" in candidate.candidate_id for candidate in result)


def test_portrait_candidate_generation_is_first_class():
    plan, scene, engine = fixture_scene(720, 1280)
    proposal = CandidateProposal("editorial:side", "editorial", .3, .7)
    candidates = generate_placement_candidates(plan, scene, engine, creative_proposals=(proposal,))
    ids = {candidate.candidate_id for candidate in candidates}
    assert any(candidate.candidate_id == "editorial:side" or "editorial" in candidate.source for candidate in candidates)
    assert any(candidate.candidate_id.startswith("free-space:") for candidate in candidates)
    assert {"legacy:bottom-center-safe", "legacy:middle-center-safe"} <= ids



def test_portrait_middle_center_regions_preserve_ink_based_safety_escape():
    from magic_hour_subtitles._3_creative.placement.constraints import ConstraintEngine

    plan, scene, engine = fixture_scene(720, 1280)
    frame = scene.analysis.frame_analysis[0]
    face = np.zeros_like(frame.person_map)
    face[30:, :] = 255
    scene = replace(scene, analysis=replace(scene.analysis, frame_analysis=(
        replace(frame, face_map=face),
    )))
    candidates = generate_placement_candidates(plan, scene, engine)
    constraints = ConstraintEngine(engine.layout)
    by_id = {candidate.candidate_id: constraints.evaluate(candidate, scene) for candidate in candidates}
    assert any(code == "unacceptable_face_overlap"
               for code, _ in by_id["legacy:bottom-center-safe"].rejections)
    for identity in ("geometry:middle-center-inset", "geometry:middle-center-lower"):
        result = by_id[identity]
        assert result.candidate.placement.name == "middle-center-safe"
        assert result.candidate.visual_bbox == engine.measure_final_visual_bbox(
            plan, result.candidate.placement)
    assert by_id["geometry:middle-center-inset"].accepted
    assert any(code == "unacceptable_face_overlap" for code, _ in
               by_id["geometry:middle-center-lower"].rejections)


def test_creative_proposal_consumed_and_id_revision_independent_of_geometry():
    plan, scene, engine = fixture_scene(evidence=False)
    proposal = CandidateProposal("editorial:focus", "editorial", .3, .7)
    first = generate_placement_candidates(plan, scene, engine, creative_proposals=[proposal],
                                          geometry_revision="first")[-1]
    second = generate_placement_candidates(plan, scene, engine,
        creative_proposals=[replace(proposal, center_x=.7)], geometry_revision="second")[-1]
    assert first.candidate_id == second.candidate_id == proposal.candidate_id
    assert first.source == second.source == proposal.source
    assert first.visual_bbox != second.visual_bbox
    assert first.geometry_revision == "first" and second.geometry_revision == "second"
    assert first.visual_bbox == engine.measure_final_visual_bbox(plan, first.placement)


def test_deduplication_uses_measured_footprint_and_preserves_provenance():
    plan, scene, engine = fixture_scene()
    first = generate_placement_candidates(plan, scene, engine)[0]
    duplicate = replace(first, candidate_id="editorial:same", source="editorial")
    result = deduplicate_candidates((first, duplicate))
    assert len(result) == 1
    assert result[0].candidate_id == first.candidate_id
    assert result[0].source == "editorial;structural:legacy-safe"
    alignment = replace(duplicate, placement=replace(duplicate.placement, text_alignment="left"))
    assert len(deduplicate_candidates((first, alignment))) == 2
    with pytest.raises(ValueError, match="duplicate candidate identity"):
        deduplicate_candidates((first, first))


def test_coarse_free_space_favors_observed_clear_side():
    plan, scene, engine = fixture_scene()
    frame = scene.analysis.frame_analysis[0]
    high = np.zeros_like(frame.person_map)
    high[:, :55] = 255
    frame = replace(frame, person_map=high, clutter_map=high, motion_map=high,
                    person_confidence=0, product_boxes=())
    scene = replace(scene, analysis=replace(scene.analysis, frame_analysis=(frame,)))
    result = generate_placement_candidates(plan, scene, engine, config=CandidateConfig(max_free_space=1))
    free = next(candidate for candidate in result if candidate.candidate_id.startswith("free-space:"))
    assert free.candidate_id.endswith("-2")


def test_layer4_proposal_resolution_preserves_unsafe_geometry_for_constraints():
    plan, scene, engine = fixture_scene()
    placement = engine.place_dynamic_caption(plan, name="edge-observation", center_x=0, center_y=1)
    assert placement.x < 0
    assert placement.y + placement.height > engine.video.height
    assert (placement.width, placement.height) == engine.measure_dynamic_caption(plan)


@pytest.mark.parametrize("changes", [
    {"max_candidates": 0}, {"max_candidates": True}, {"max_free_space": 10},
    {"min_subject_confidence": float("nan")}, {"min_subject_confidence": 1.1},
    {"experimental_portrait_candidates": 1},
])
def test_config_validation(changes):
    with pytest.raises(ValueError):
        CandidateConfig(**changes)


@pytest.mark.parametrize("changes", [
    {"center_y": .2}, {"center_x": float("inf")}, {"source": ""},
    {"candidate_id": "top-left"}, {"source": "a;b"}, {"alignment": "bogus"},
])
def test_proposal_validation(changes):
    values = dict(candidate_id="editorial:focus", source="editorial", center_x=.5, center_y=.7)
    with pytest.raises(ValueError):
        CandidateProposal(**(values | changes))


def test_immutable_metadata_duplicate_ids_and_external_bound():
    proposal = CandidateProposal("editorial:focus", "editorial", .3, .7)
    with pytest.raises(FrozenInstanceError):
        proposal.center_x = .5
    plan, scene, engine = fixture_scene(evidence=False)
    with pytest.raises(ValueError, match="duplicate candidate identity"):
        generate_placement_candidates(plan, scene, engine, creative_proposals=(proposal, proposal))
    with pytest.raises(ValueError, match="configured candidate cap"):
        generate_placement_candidates(plan, scene, engine, creative_proposals=(proposal,) * 25)


def test_no_acquisition_model_inference_cache_write_or_legacy_selection():
    plan, scene, engine = fixture_scene()
    forbidden = [
        "cv2.VideoCapture", "magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze",
        "magic_hour_subtitles._2_speech.transcription.transcribe", "magic_hour_subtitles._1_understanding.analysis_cache.AnalysisCache.write",
        "magic_hour_subtitles._3_creative.placement.placement.PlacementPlanner.plan",
        "magic_hour_subtitles._3_creative.placement.podcast_placement.PodcastPlacementPlanner.plan_placements",
        "magic_hour_subtitles.core.pipeline_support._enforce_bottom_safe_margin",
    ]
    with ExitStack() as stack:
        spies = [stack.enter_context(patch(target, side_effect=AssertionError(target))) for target in forbidden]
        generate_placement_candidates(plan, scene, engine)
        assert all(spy.call_count == 0 for spy in spies)
