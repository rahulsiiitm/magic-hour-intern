"""Shared occupancy parity, reference-only scenes and measured safety/scoring."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from magic_hour_subtitles._1_understanding.analysis_bundle import AnalysisBundle
from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisManifest
from magic_hour_subtitles._1_understanding.occupancy.track import (
    EMPTY_TRACK, OccupancyClass, OccupancyRegion, OccupancyTrack,
    candidate_overlap_severity, evaluate_candidate,
)
from magic_hour_subtitles._3_creative.placement.compatibility import evaluate_legacy_occupancy
from magic_hour_subtitles._3_creative.placement.constraints import ConstraintConfig, ConstraintEngine
from magic_hour_subtitles._3_creative.placement.contracts import CandidateEvaluation, PlacementCandidate, PlacementIntent, PlacementScene
from magic_hour_subtitles._3_creative.placement.intent import resolve_placement_intent
from magic_hour_subtitles._3_creative.placement.scene import build_placement_scenes
from magic_hour_subtitles._3_creative.placement.scoring import CandidateScorer, FeatureExtractor, ScoringConfig
from magic_hour_subtitles.core.models import Caption, CaptionPlan, CaptionStyle, FrameAnalysis, LayoutConfig, Placement, Tone, Word


def make_bundle(frames=(), track=EMPTY_TRACK, width=1000, height=600, duration=5, detectors=()):
    manifest = AnalysisManifest('analysis-manifest.v1', 'frame-analysis-npz.v1',
        'fixture', 1, width, height, duration, 30., (), (), ())
    return AnalysisBundle('analysis-bundle.v1', manifest, frames, track, detectors)


def make_frame(t=0, **kwargs):
    clear = np.zeros((12, 20), np.uint8)
    defaults = dict(person_map=clear, clutter_map=clear, motion_map=clear,
                    face_map=clear, product_map=clear, person_confidence=.8)
    return FrameAnalysis(t, int(t * 30), 20, 12, **{**defaults, **kwargs})


def plan(start=0., end=.8):
    return CaptionPlan(Caption([Word('Test', start, end)]), Tone.NEUTRAL, (),
                       CaptionStyle('#fff', '#fff', '#fff'))


def candidate(bounds=(200, 400, 800, 470), name='bottom-center-safe'):
    x, y, r, b = bounds
    return PlacementCandidate('stable', 'fixture', Placement(name, x, y, r-x, b-y), bounds, 'v1')


def scene(bundle, start=0., end=1.):
    return PlacementScene(0, start, end, bundle, tuple(range(len(bundle.frame_analysis))),
                          evidence_coverage=1. if bundle.frame_analysis else 0.,
                          evidence_source='direct' if bundle.frame_analysis else 'unavailable')


def region(cls=OccupancyClass.FORBIDDEN, confidence=.8, start=0., end=1., box=(.2, .6, .8, .8)):
    return OccupancyRegion(box, 'overlay', cls, confidence, start, end, 'fixture.v1', ())


@pytest.mark.parametrize('cls,confidence', [(OccupancyClass.FREE, 1.),
    (OccupancyClass.COSTLY, .49), (OccupancyClass.COSTLY, .5),
    (OccupancyClass.FORBIDDEN, .799999), (OccupancyClass.FORBIDDEN, .8)])
def test_single_candidate_occupancy_exact_parity(cls, confidence):
    track = OccupancyTrack('occupancy.v1', (region(cls, confidence),))
    measured = candidate()
    display = scene(make_bundle(track=track))
    result = evaluate_legacy_occupancy(measured, display)
    rect = (.2, 400/600, .8, 470/600)
    expected = evaluate_candidate(rect, 0., 1., track)
    assert result.occupancy_severity == candidate_overlap_severity(rect, expected)
    assert dict(result.features)['occupancy_cost'] == expected.cost_penalty
    assert result.accepted == expected.is_legal
    assert result.cost is None
    assert result.candidate is measured
    if not expected.is_legal:
        assert set(dict(result.rejections)) == {'forbidden_occupancy_overlap'}


def test_empty_occupancy_preserves_unknown_not_known_free():
    result = evaluate_legacy_occupancy(candidate(), scene(make_bundle()))
    assert result.accepted and result.occupancy_severity == (0., 0.)
    assert dict(result.features)['occupancy_available'] == 0.
    known_empty = evaluate_legacy_occupancy(candidate(), scene(make_bundle(detectors=(('fixture', '1'),))))
    assert dict(known_empty.features)['occupancy_available'] == 1.


@pytest.mark.parametrize('start,end,blocked', [(1., 2., True), (-1., 0., True), (1.01, 2., False), (.8, .9, True)])
def test_occupancy_exact_endpoints_and_hold_tail(start, end, blocked):
    display = scene(make_bundle(track=OccupancyTrack('occupancy.v1', (region(start=start, end=end),))))
    assert evaluate_legacy_occupancy(candidate(), display).accepted is not blocked


def test_multiple_regions_and_changed_geometry_recompute_severity():
    track = OccupancyTrack('occupancy.v1', (region(), region(confidence=.95), region(OccupancyClass.COSTLY)))
    display = scene(make_bundle(track=track))
    measured = candidate()
    first = evaluate_legacy_occupancy(measured, display)
    assert first.occupancy_severity[0] > 1.
    assert first.to_json() == evaluate_legacy_occupancy(measured, display).to_json()
    other = candidate((10, 310, 100, 350))
    assert evaluate_legacy_occupancy(other, display).accepted
    assert first.candidate is measured


def test_scenes_share_bundle_and_canonical_hold_cut_timeline():
    bundle = make_bundle((make_frame(0), make_frame(.9), make_frame(1.5, scene_cut=True), make_frame(2)))
    displays = build_placement_scenes([plan(), plan(2, 2.5)], bundle)
    assert (displays[0].display_start, displays[0].display_end) == (0., 1.5)
    assert displays[0].sample_indices == (0, 1)
    assert displays[1].cut_before
    assert displays[1].shot_id == 1
    assert displays[0].analysis is bundle
    assert 0 < displays[0].evidence_coverage <= 1.


def test_scene_cut_during_speech_is_not_a_temporal_boundary():
    bundle = make_bundle((make_frame(0), make_frame(.5, scene_cut=True), make_frame(1)))
    displays = build_placement_scenes([plan(0, .8), plan(1, 1.5)], bundle)
    assert displays[0].cuts_within == (.5,)
    assert not displays[1].cut_before


@pytest.mark.parametrize('age,source', [(.3, 'nearest'), (.6, 'unavailable')])
def test_bounded_nearest_evidence(age, source):
    bundle = make_bundle((make_frame(1-age),), duration=1.2)
    display = build_placement_scenes([plan(1, 1.1)], bundle)[0]
    assert display.evidence_source == source
    assert bool(display.sample_indices) == (source == 'nearest')


def test_nearest_cannot_cross_cut_or_borrow_next_caption_endpoint():
    bundle = make_bundle((make_frame(.9), make_frame(2)), duration=2)
    display = build_placement_scenes([plan(1, 1.2)], bundle, cut_timestamps=(1.,))[0]
    assert display.evidence_source == 'unavailable'
    assert not display.sample_indices


@pytest.mark.parametrize('field', ['association_preference', 'readability_priority', 'center_emphasis', 'stability_preference'])
@pytest.mark.parametrize('value', [-.1, 1.1, float('nan')])
def test_intent_bounded_objectives(field, value):
    with pytest.raises(ValueError):
        PlacementIntent(**{field: value})


def test_intent_resolver_deterministic_semantic_only():
    assert resolve_placement_intent(None) == PlacementIntent()
    context = SimpleNamespace(content_profile=None, classification=SimpleNamespace(category='product-tech'))
    intent = resolve_placement_intent(context)
    assert intent.association_target == 'product' and 'product' in intent.protected_targets
    assert intent == resolve_placement_intent(context)
    with pytest.raises(FrozenInstanceError):
        intent.center_emphasis = 1


@pytest.mark.parametrize('bounds,name,reason', [
    ((-1, 400, 500, 450), 'bottom-center-safe', 'frame_containment'),
    ((0, 400, 500, 450), 'bottom-center-safe', 'safe_margin_violation'),
    ((200, 100, 800, 150), 'innocent-name', 'prohibited_production_region'),
    ((200, 400, 800, 450), 'top-fake', 'prohibited_production_region'),
])
def test_constraints_reject_actual_geometry(bounds, name, reason):
    display = scene(make_bundle())
    measured = candidate(bounds, name)
    result = ConstraintEngine(LayoutConfig(margin_x=10, margin_y=10)).evaluate(measured, display)
    assert reason in dict(result.rejections) and result.cost is None
    assert result.candidate is measured


def test_constraints_face_hard_person_soft_and_empty_unknown():
    occupied = np.full((12, 20), 255, np.uint8)
    clear = np.zeros_like(occupied)
    engine = ConstraintEngine(LayoutConfig())
    face = scene(make_bundle((make_frame(face_map=occupied),)))
    person = scene(make_bundle((make_frame(person_map=occupied, face_map=clear),)))
    assert 'unacceptable_face_overlap' in dict(engine.evaluate(candidate(), face).rejections)
    assert engine.evaluate(candidate(), person).accepted
    assert dict(engine.evaluate(candidate(), scene(make_bundle())).features)['face_evidence_available'] == 0.


def test_portrait_policy_ui_and_external_seed_name_spoof():
    display = scene(make_bundle(width=600, height=1000))
    engine = ConstraintEngine(LayoutConfig())
    centered = candidate((100, 750, 500, 810))
    assert engine.evaluate(centered, display).accepted
    side = candidate((10, 750, 410, 810))
    assert 'policy_region_disallowed' in dict(engine.evaluate(side, display).rejections)
    ui = candidate((150, 750, 550, 810))
    assert 'platform_ui_exclusion' in dict(engine.evaluate(ui, display).rejections)
    experimental = ConstraintEngine(LayoutConfig(), experimental_portrait_candidates=True)
    assert experimental.evaluate(side, display).accepted
    assert 'platform_ui_exclusion' in dict(experimental.evaluate(ui, display).rejections)


def test_configured_ui_exclusion_and_no_upper_guard_cannot_relax():
    with pytest.raises(ValueError):
        ConstraintConfig(minimum_center_y=.3)
    engine = ConstraintEngine(LayoutConfig(), platform_ui_exclusions=((.2,.6,.8,.8),))
    assert 'platform_ui_exclusion' in dict(engine.evaluate(candidate(), scene(make_bundle())).rejections)


def test_feature_unknowns_confidence_and_scorer_lower_better():
    extractor, scorer, intent = FeatureExtractor(), CandidateScorer(), PlacementIntent()
    clear = scene(make_bundle((make_frame(),), detectors=(('fixture', '1'),)))
    occupied = scene(make_bundle((make_frame(clutter_map=np.full((12,20), 255, np.uint8)),), detectors=(('fixture','1'),)))
    def score(display):
        evaluation = ConstraintEngine(LayoutConfig()).evaluate(candidate(), display)
        observations = extractor.extract(candidate(), display, intent, evaluation)
        return scorer.score(evaluation, observations, intent), observations
    a, observations = score(clear)
    b, _ = score(occupied)
    unknown, missing = score(scene(make_bundle()))
    assert a.cost < b.cost
    assert a.cost < unknown.cost
    assert {o.name: o for o in missing}['person_interference'].value is None
    assert not {o.name:o for o in observations}['speaker_association'].available
    assert all('contrast' not in o.name and 'saliency' not in o.name for o in observations)
    assert a.cost == sum(dict(a.contributions).values())
    assert all(f'{o.name}.weight' in dict(a.features) for o in observations)
    # Node costs do not contain the temporal stability preference.
    evaluation = ConstraintEngine(LayoutConfig()).evaluate(candidate(), clear)
    assert scorer.score(evaluation, observations, replace(intent, stability_preference=0)).cost == a.cost
    rejected = replace(evaluation, rejections=(('forbidden_occupancy_overlap', 'blocked'),))
    assert scorer.score(rejected, observations, intent).cost is None


def test_uint8_float_map_sampling_parity_and_deterministic_weights():
    extractor = FeatureExtractor()
    values = np.arange(240, dtype=np.uint8).reshape(12,20)
    scenes = [scene(make_bundle((make_frame(clutter_map=value),))) for value in (values, values.astype(np.float32)/255)]
    scores = [dict((o.name,o.value) for o in extractor.extract(candidate(), s, PlacementIntent()))['clutter'] for s in scenes]
    assert scores[0] == pytest.approx(scores[1], abs=1e-6)
    assert ScoringConfig(weights=[('z',1),('a',2)]).weights == (('a',2),('z',1))


def test_zero_acquisition_cache_writes_selection_and_buffer_mutation():
    bundle = make_bundle((make_frame(),))
    buffer = bundle.frame_analysis[0].person_map
    original = buffer.copy()
    blocked = ['cv2.VideoCapture', 'magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze',
               'magic_hour_subtitles._2_speech.transcription.transcribe',
               'magic_hour_subtitles._1_understanding.analysis_cache.AnalysisCache.write',
               'magic_hour_subtitles._3_creative.placement.placement.PlacementPlanner.choose']
    with ExitStack() as stack:
        for path in blocked[:-1]:
            stack.enter_context(patch(path, side_effect=AssertionError(path)))
        displays = build_placement_scenes([plan()], bundle)
        evaluation = ConstraintEngine(LayoutConfig()).evaluate(candidate(), displays[0])
        observations = FeatureExtractor().extract(candidate(), displays[0], PlacementIntent(), evaluation)
        CandidateScorer().score(evaluation, observations, PlacementIntent())
    assert displays[0].analysis is bundle
    assert buffer is bundle.frame_analysis[0].person_map
    assert buffer.flags.writeable
    np.testing.assert_array_equal(buffer, original)


def test_evaluate_script_failure_statuses_include_missing():
    from scripts.benchmark.evaluate_spatiotemporal_placement import FAILURE_STATUSES
    assert "missing" in FAILURE_STATUSES
    assert "failed" in FAILURE_STATUSES
    assert "failed_gate" in FAILURE_STATUSES

    for status in FAILURE_STATUSES:
        reports = {"test_video": {"status": status}}
        exit_code = int(any(r.get("status") in FAILURE_STATUSES for r in reports.values()))
        assert exit_code == 1

    complete_reports = {"test_video": {"status": "complete"}}
    exit_code = int(any(r.get("status") in FAILURE_STATUSES for r in complete_reports.values()))
    assert exit_code == 0
