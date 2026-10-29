from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from magic_hour_subtitles._1_understanding.analysis_bundle import AnalysisBuildResult, AnalysisBundle
from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisManifest
from magic_hour_subtitles._1_understanding.occupancy import EMPTY_TRACK
from magic_hour_subtitles._3_creative.placement.engine import PlacementFailure, plan_spatiotemporal
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    Caption, CaptionPlan, CaptionStyle, FrameAnalysis, LayoutConfig, PipelineConfig,
    StyleConfig, Tone, VideoInfo, Word,
)


@pytest.fixture
def inputs():
    video = VideoInfo(1280, 720, 30, 3)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    engine = LayoutEngine(video, style, layout)
    plans = [CaptionPlan(Caption([Word(text, start, start+.4)]), Tone.NEUTRAL, (),
                         CaptionStyle('#FFFFFF', '#FFFFFF', '#FFFFFF'))
             for text, start in [('First', 0), ('Second', 1), ('Third', 2)]]
    empty = np.zeros((36, 64), dtype=np.uint8)
    frames = tuple(FrameAnalysis(t, int(t*30), 64, 36, empty, empty, empty, face_map=empty,
                                 product_map=empty) for t in np.arange(0, 3, .2))
    manifest = AnalysisManifest('test', 'test', 'test', 1, 1280, 720, 3, 30,
                                (('analysis_fps', 5),), (), ())
    bundle = AnalysisBundle('test', manifest, frames, EMPTY_TRACK, (('test', '1'),))
    return plans, bundle, engine


def test_end_to_end_deterministic_and_no_acquisition(inputs):
    plans, bundle, engine = inputs
    targets = ['cv2.VideoCapture', 'magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze',
               'magic_hour_subtitles._2_speech.transcription.transcribe',
               'magic_hour_subtitles._1_understanding.analysis_cache.AnalysisCache.write',
               'magic_hour_subtitles.pipeline.classify_video_visual', 'magic_hour_subtitles.pipeline.build_transcript_classifier']
    with ExitStack() as stack:
        for target in targets:
            stack.enter_context(patch(target, side_effect=AssertionError(target)))
        result = plan_spatiotemporal(plans, bundle, engine)
        again = plan_spatiotemporal(plans, bundle, engine)
    assert result.placement_plans == again.placement_plans
    assert result.trajectory.to_json() == again.trajectory.to_json()
    assert len(result.placement_plans) == len(plans)
    for original, placed, record in zip(plans, result.placement_plans, result.diagnostics['segments']):
        assert placed.caption_plan is original
        assert record['final_revalidation'] == 'passed'
        assert not placed.placement.name.startswith(('top', 'upper'))


def test_final_changed_geometry_is_measured_and_rejected(inputs):
    plans, bundle, engine = inputs
    def unsafe(placed):
        return replace(placed, placement=replace(placed.placement, name='changed', x=5000, y=5000))
    with pytest.raises(PlacementFailure, match='No legal'):
        plan_spatiotemporal(plans, bundle, engine, finalize=unsafe)


def test_final_changed_geometry_gets_new_revision(inputs):
    plans, bundle, engine = inputs
    def moved(placed):
        return replace(placed, placement=replace(placed.placement, x=placed.placement.x+2))
    result = plan_spatiotemporal(plans, bundle, engine, finalize=moved)
    for evaluation in result.trajectory.selections:
        assert evaluation.candidate.geometry_revision.endswith(':final')
    assert all(r['final_revalidation'] == 'passed' for r in result.diagnostics['segments'])


def test_post_selection_geometry_drift_cannot_reuse_approval(inputs):
    from magic_hour_subtitles._3_creative.placement.temporal import TemporalOptimizer
    plans, bundle, engine = inputs
    original_optimize = TemporalOptimizer.optimize
    original_measure = engine.measure_final_visual_bbox
    def changed_after_selection(self, *args, **kwargs):
        trajectory = original_optimize(self, *args, **kwargs)
        def drift(plan, placement):
            left, top, right, bottom = original_measure(plan, placement)
            return left+5000, top, right+5000, bottom
        engine.measure_final_visual_bbox = drift
        return trajectory
    with patch.object(TemporalOptimizer, 'optimize', changed_after_selection):
        with pytest.raises(PlacementFailure, match='approval invalidated'):
            plan_spatiotemporal(plans, bundle, engine)


def test_only_occupancy_may_use_explicit_degradation(inputs):
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyClass, OccupancyRegion, OccupancyTrack
    plans, bundle, engine = inputs
    track = OccupancyTrack('test', (OccupancyRegion((0, 0, 1, 1), 'modal',
        OccupancyClass.FORBIDDEN, .8, 0, 3, 'test', ()),))
    result = plan_spatiotemporal(plans, replace(bundle, occupancy_track=track), engine)
    assert all(placed.degraded for placed in result.placement_plans)
    assert all(e.cost is None and not e.accepted for e in result.trajectory.selections)
    assert all(r['fallback_reason'] == 'all_candidates_forbidden_degraded' for r in result.diagnostics['segments'])


@pytest.mark.parametrize('mode', ['normal', 'creative'])
def test_pipeline_default_and_optin_routing(inputs, tmp_path, mode):
    from magic_hour_subtitles.pipeline import run_pipeline
    plans, bundle, engine = inputs
    source = tmp_path/'source.mp4'
    source.write_bytes(b'fixture')
    words = [word for plan in plans for word in plan.caption.words]
    build_result = AnalysisBuildResult(bundle=bundle, vision_analysis_seconds=0,
                                   occupancy_detection_seconds=0, cache_diagnostics={}, device='cpu')
    captured = []
    for route in ('legacy', 'spatiotemporal'):
        config = PipelineConfig(source, tmp_path/f'{route}.mp4', StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
                                LayoutConfig(), dynamic_captions=True, smart_placement=True,
                                placement_engine=route, subtitle_mode=mode)
        with patch('magic_hour_subtitles.pipeline.transcribe', return_value=words), \
             patch('magic_hour_subtitles.pipeline.align_words', side_effect=lambda _p, ws, **kw: ws), \
             patch('magic_hour_subtitles.pipeline.extract_audio'), \
             patch('magic_hour_subtitles.pipeline.build_analysis_bundle', return_value=build_result), \
             patch('magic_hour_subtitles.pipeline.compose') as compose:
            run_pipeline(config, video_info=engine.video, diagnostics_callback=captured.append)
            compose.assert_called_once()
    before, after = captured
    if mode == 'normal':
        assert before.placement_plans == after.placement_plans
        assert before.subtitle_states == after.subtitle_states
        assert after.creative_diagnostics['placement_route']['effective_engine'] == 'normal'
    else:
        assert before.creative_diagnostics['placement_route']['effective_engine'] == 'legacy'
        assert after.creative_diagnostics['placement_route']['effective_engine'] == 'spatiotemporal'


def test_pipeline_failure_cannot_reach_renderer(inputs, tmp_path):
    from magic_hour_subtitles.pipeline import run_pipeline
    plans, bundle, engine = inputs
    source = tmp_path/'source.mp4'
    source.write_bytes(b'fixture')
    config = PipelineConfig(source, tmp_path/'out.mp4', StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
                            placement_engine='spatiotemporal')
    result = AnalysisBuildResult(bundle=bundle, vision_analysis_seconds=0,
                             occupancy_detection_seconds=0, cache_diagnostics={}, device='cpu')
    with patch('magic_hour_subtitles.pipeline.transcribe', return_value=plans[0].caption.words), \
         patch('magic_hour_subtitles.pipeline.align_words', side_effect=lambda _p, ws, **kw: ws), \
         patch('magic_hour_subtitles.pipeline.build_analysis_bundle', return_value=result), \
         patch('magic_hour_subtitles.pipeline.compose') as render, \
         patch('magic_hour_subtitles._3_creative.placement.engine.plan_spatiotemporal', side_effect=PlacementFailure('unsafe')):
        with pytest.raises(RuntimeError, match='before rendering'):
            run_pipeline(config, video_info=engine.video)
    render.assert_not_called()


def test_config_validation_and_cli_help():
    from click.testing import CliRunner
    from magic_hour_subtitles.cli import main
    with pytest.raises(ValueError, match='placement_engine'):
        PipelineConfig('i', 'o', StyleConfig(), LayoutConfig(), placement_engine='unknown')
    result = CliRunner().invoke(main, ['--help'])
    assert result.exit_code == 0
    assert '--placement-engine' in result.output


def test_spatiotemporal_pipeline_routing_isolation(inputs, tmp_path):
    from magic_hour_subtitles.pipeline import run_pipeline
    plans, bundle, engine = inputs
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'fixture')
    words = [word for plan in plans for word in plan.caption.words]
    build_result = AnalysisBuildResult(
        bundle=bundle,
        vision_analysis_seconds=0,
        occupancy_detection_seconds=0,
        cache_diagnostics={},
        device='cpu',
    )
    config = PipelineConfig(
        source,
        tmp_path / 'spatiotemporal.mp4',
        StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        LayoutConfig(),
        dynamic_captions=True,
        smart_placement=True,
        placement_engine='spatiotemporal',
        subtitle_mode='creative',
    )
    with patch('magic_hour_subtitles.pipeline.transcribe', return_value=words), \
         patch('magic_hour_subtitles.pipeline.align_words', side_effect=lambda _p, ws, **kw: ws), \
         patch('magic_hour_subtitles.pipeline.extract_audio'), \
         patch('magic_hour_subtitles.pipeline.build_analysis_bundle', return_value=build_result), \
         patch('magic_hour_subtitles.pipeline.PlacementPlanner.plan', side_effect=AssertionError('PlacementPlanner.plan must not be called')), \
         patch('magic_hour_subtitles.pipeline.PodcastPlacementPlanner.plan_placements', side_effect=AssertionError('PodcastPlacementPlanner.plan_placements must not be called')), \
         patch('magic_hour_subtitles._3_creative.placement.placement_policy.plan_layer3_placements', side_effect=AssertionError('plan_layer3_placements must not be called')), \
         patch('magic_hour_subtitles.pipeline.compose') as compose, \
         patch('magic_hour_subtitles._3_creative.placement.engine.plan_spatiotemporal', wraps=plan_spatiotemporal) as spatiotemporal_spy:
        captured = []
        run_pipeline(config, video_info=engine.video, diagnostics_callback=captured.append)
        spatiotemporal_spy.assert_called_once()
        compose.assert_called_once()
        assert len(captured) == 1
        assert captured[0].creative_diagnostics['placement_route']['effective_engine'] == 'spatiotemporal'


def test_creative_proposals_generator_reused_across_all_captions(inputs):
    from magic_hour_subtitles._3_creative.placement.candidates import CandidateProposal
    plans, bundle, engine = inputs
    assert len(plans) >= 3

    def generate_proposals():
        yield CandidateProposal('custom_prop', 'user', 0.5, 0.75, 'center')

    prop_gen = generate_proposals()
    result = plan_spatiotemporal(plans, bundle, engine, creative_proposals=prop_gen)
    assert len(result.diagnostics['segments']) == len(plans)
    for seg in result.diagnostics['segments']:
        candidate_ids = [c['candidate']['candidate_id'] for c in seg['candidates']]
        assert 'custom_prop' in candidate_ids


def test_geometry_envelope_safety_creative_style(inputs):
    from magic_hour_subtitles.core.pipeline_support import _enforce_bottom_safe_margin
    plans, bundle, engine = inputs
    video = engine.video

    creative_style, creative_layout = resolve_visual_config(
        video,
        StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=60),
        LayoutConfig(margin_y=100),
    )
    creative_engine = LayoutEngine(video, creative_style, creative_layout)

    def finalize(placed):
        result = [placed]
        for eng in [engine, creative_engine]:
            result = _enforce_bottom_safe_margin(result, eng, video, safe_fraction=0.90)
        return result[0]

    result = plan_spatiotemporal(plans, bundle, engine, finalize=finalize)
    max_safe_bottom = int(round(video.height * 0.90))
    for placed, traj_eval in zip(result.placement_plans, result.trajectory.selections):
        base_bbox = engine.measure_final_visual_bbox(placed.caption_plan, placed.placement)
        assert traj_eval.candidate.visual_bbox == base_bbox

        # The solver certifies the active geometry engine, while the pipeline's
        # finalizer also applies the alternate creative envelope. Verify that the
        # finalized placement remains renderable under both geometries.
        for render_engine in (engine, creative_engine):
            left, top, right, bottom = render_engine.measure_final_visual_bbox(
                placed.caption_plan, placed.placement
            )
            assert 0 <= left < right <= video.width
            assert 0 <= top < bottom <= video.height

            is_bottom = (
                "bottom" in placed.placement.name.lower()
                or placed.placement.y > video.height * 0.5
            )
            if is_bottom:
                assert bottom <= max_safe_bottom

            states = render_engine.build_dynamic_states([placed.caption_plan], [placed])
            assert len(states) > 0


def test_portrait_relational_and_free_space_candidates_exist():
    from magic_hour_subtitles._3_creative.placement.candidates import generate_placement_candidates, CandidateConfig
    from magic_hour_subtitles._3_creative.placement.scene import build_placement_scenes
    video = VideoInfo(720, 1280, 30, 2)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    engine = LayoutEngine(video, style, layout)
    plan = CaptionPlan(Caption([Word("Portrait", 0, .5), Word("Test", .5, 1.0)]), Tone.NEUTRAL, (),
                       CaptionStyle('#FFFFFF', '#FFFFFF', '#FFFFFF'))
    person = np.zeros((64, 36), dtype=np.uint8)
    person[10:45, 8:28] = 255
    empty = np.zeros_like(person)
    frame = FrameAnalysis(0.5, 15, 36, 64, person, empty, empty, person_confidence=0.9)
    manifest = AnalysisManifest('test', 'test', 'test', 1, 720, 1280, 2, 30, (), (), ())
    bundle = AnalysisBundle('test', manifest, (frame,), EMPTY_TRACK, ())
    scenes = build_placement_scenes([plan], bundle)

    candidates = generate_placement_candidates(plan, scenes[0], engine, config=CandidateConfig())
    cand_ids = [c.candidate_id for c in candidates]

    relational = [cid for cid in cand_ids if cid.startswith("relational:")]
    free_space = [cid for cid in cand_ids if cid.startswith("free-space:")]
    assert len(relational) > 0, "Portrait must generate relational candidates"
    assert len(free_space) > 0, "Portrait must generate free-space candidates"


def test_proposal_near_edges_adjusted_and_never_escapes():
    from magic_hour_subtitles._3_creative.placement.candidates import CandidateProposal, generate_placement_candidates
    from magic_hour_subtitles._3_creative.placement.scene import build_placement_scenes
    video = VideoInfo(1280, 720, 30, 1)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    engine = LayoutEngine(video, style, layout)
    plan = CaptionPlan(Caption([Word("Edge", 0, .5), Word("Adjustment", .5, 1.0)]), Tone.NEUTRAL, (),
                       CaptionStyle('#FFFFFF', '#FFFFFF', '#FFFFFF'))
    empty = np.zeros((36, 64), dtype=np.uint8)
    frame = FrameAnalysis(0.5, 15, 64, 36, empty, empty, empty)
    manifest = AnalysisManifest('test', 'test', 'test', 1, 1280, 720, 1, 30, (), (), ())
    bundle = AnalysisBundle('test', manifest, (frame,), EMPTY_TRACK, ())
    scenes = build_placement_scenes([plan], bundle)

    proposals = [
        CandidateProposal("edge:far-left", "test", 0.01, 0.70),
        CandidateProposal("edge:far-right", "test", 0.99, 0.70),
        CandidateProposal("edge:far-bottom", "test", 0.50, 0.99),
    ]
    candidates = generate_placement_candidates(plan, scenes[0], engine, creative_proposals=proposals)
    by_id = {c.candidate_id: c for c in candidates}

    for prop_id in ("edge:far-left", "edge:far-right", "edge:far-bottom"):
        assert prop_id in by_id
        cand = by_id[prop_id]
        assert "adjusted:clamped" in cand.source
        left, top, right, bottom = cand.visual_bbox
        assert 0 <= left < right <= video.width
        assert 0 <= top < bottom <= video.height
        assert cand.visual_bbox == engine.measure_final_visual_bbox(plan, cand.placement)


def test_subpixel_numerical_margin_tolerance():
    from magic_hour_subtitles._3_creative.placement.constraints import ConstraintEngine
    from magic_hour_subtitles._3_creative.placement.contracts import PlacementCandidate, PlacementScene
    from magic_hour_subtitles.core.models import Placement
    video = VideoInfo(1280, 720, 30, 1)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(margin_x=80, margin_y=80))
    constraints = ConstraintEngine(layout)
    manifest = AnalysisManifest('test', 'test', 'test', 1, 1280, 720, 1, 30, (), (), ())
    bundle = AnalysisBundle('test', manifest, (), EMPTY_TRACK, ())
    scene = PlacementScene(0, 0, 1, bundle, ())

    # Visual bbox exactly 1px outside margin (79 vs 80), but within eps=2.0px
    cand = PlacementCandidate(
        candidate_id="subpixel:test",
        source="test",
        placement=Placement("subpixel:test", 79, 500, 300, 60, "center"),
        visual_bbox=(79, 500, 379, 560),
        geometry_revision="test.v1",
    )
    eval_res = constraints.evaluate(cand, scene)
    rejection_keys = [k for k, _ in eval_res.rejections]
    assert "safe_margin_violation" not in rejection_keys, "Subpixel 1px intrusion must not trigger safe_margin_violation"


def test_temporal_face_evidence_sustained_vs_transient():
    from magic_hour_subtitles._3_creative.placement.constraints import ConstraintEngine
    from magic_hour_subtitles._3_creative.placement.contracts import PlacementCandidate, PlacementScene
    from magic_hour_subtitles.core.models import Placement
    video = VideoInfo(1280, 720, 30, 3)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    constraints = ConstraintEngine(layout)

    # Candidate placed in the middle
    cand = PlacementCandidate(
        candidate_id="face:test",
        source="test",
        placement=Placement("face:test", 500, 450, 280, 80, "center"),
        visual_bbox=(500, 450, 780, 530),
        geometry_revision="test.v1",
    )

    # Scene 1: Transient face overlap (1 frame out of 5 has face overlap)
    frames_transient = []
    for i in range(5):
        empty = np.zeros((36, 64), dtype=np.uint8)
        if i == 0:
            # Overlap in first frame only: center at 500..780, 450..530
            # Normalized: x ~ [0.39, 0.61], y ~ [0.62, 0.74]
            # Grid: 64x36 -> x in [25, 39], y in [22, 27]
            empty[22:27, 25:39] = 255
        frames_transient.append(FrameAnalysis(i*0.2, i*6, 64, 36, empty, empty, empty, face_map=empty))
    manifest = AnalysisManifest('test', 'test', 'test', 1, 1280, 720, 1, 30, (), (), ())
    bundle_transient = AnalysisBundle('test', manifest, tuple(frames_transient), EMPTY_TRACK, ())
    scene_transient = PlacementScene(0, 0, 1, bundle_transient, (0, 1, 2, 3, 4))

    eval_transient = constraints.evaluate(cand, scene_transient)
    rejection_dict = dict(eval_transient.rejections)
    assert "transient_face_overlap" in rejection_dict
    assert "unacceptable_face_overlap" not in rejection_dict

    features = dict(eval_transient.features)
    assert features["face_persistence"] < 0.40
    assert features["face_weighted_overlap"] <= 0.20


def test_degradation_ladder_tier_selection(inputs):
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyClass, OccupancyRegion, OccupancyTrack
    plans, bundle, engine = inputs

    # 1. Normal: Tier 1 selected
    res_tier1 = plan_spatiotemporal(plans, bundle, engine)
    assert all(not p.degraded for p in res_tier1.placement_plans)
    assert all(s.cost is not None for s in res_tier1.trajectory.selections)

    # 2. Occupancy overlap: Tier 1 fails, Tier 2 selects degraded candidate
    track = OccupancyTrack('test', (OccupancyRegion((0, 0, 1, 1), 'modal',
        OccupancyClass.FORBIDDEN, .8, 0, 3, 'test', ()),))
    res_tier2 = plan_spatiotemporal(plans, replace(bundle, occupancy_track=track), engine)
    assert all(p.degraded for p in res_tier2.placement_plans)
    assert all(s.cost is None for s in res_tier2.trajectory.selections)
    for seg in res_tier2.diagnostics['segments']:
        assert seg['final_revalidation'] in ('occupancy_degraded', 'degraded')
        assert seg['fallback_reason'] is not None


def test_hard_impossibility_raises_placement_failure(inputs):
    plans, bundle, engine = inputs
    from unittest.mock import patch
    with patch.object(engine, 'measure_final_visual_bbox', return_value=(-500, -500, -100, -100)):
        with pytest.raises(PlacementFailure, match='No legal'):
            plan_spatiotemporal(plans, bundle, engine)
