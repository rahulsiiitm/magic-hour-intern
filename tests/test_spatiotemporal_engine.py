from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src._1_understanding.analysis_bundle import AnalysisBundle
from src._1_understanding.analysis_cache import AnalysisManifest
from src._1_understanding.occupancy import EMPTY_TRACK
from src._3_creative.placement.engine import PlacementFailure, plan_spatiotemporal
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src.core.models import (
    Caption, CaptionPlan, CaptionStyle, FrameAnalysis, LayoutConfig, PipelineConfig,
    StyleConfig, Tone, VideoInfo, Word,
)


@pytest.fixture
def inputs():
    video = VideoInfo(1280, 720, 30, 3)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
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
    targets = ['cv2.VideoCapture', 'src._1_understanding.vision.VisionAnalyzer.analyze',
               'src._2_speech.transcription.transcribe',
               'src._1_understanding.analysis_cache.AnalysisCache.write',
               'src.pipeline.classify_video_visual', 'src.pipeline.build_transcript_classifier']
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
    from src._3_creative.placement.temporal import TemporalOptimizer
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
    from src._1_understanding.occupancy.track import OccupancyClass, OccupancyRegion, OccupancyTrack
    plans, bundle, engine = inputs
    track = OccupancyTrack('test', (OccupancyRegion((0, 0, 1, 1), 'modal',
        OccupancyClass.FORBIDDEN, .8, 0, 3, 'test', ()),))
    result = plan_spatiotemporal(plans, replace(bundle, occupancy_track=track), engine)
    assert all(placed.degraded for placed in result.placement_plans)
    assert all(e.cost is None and not e.accepted for e in result.trajectory.selections)
    assert all(r['fallback_reason'] == 'all_candidates_forbidden_degraded' for r in result.diagnostics['segments'])


@pytest.mark.parametrize('mode', ['normal', 'creative'])
def test_pipeline_default_and_optin_routing(inputs, tmp_path, mode):
    from src.pipeline import run_pipeline
    plans, bundle, engine = inputs
    source = tmp_path/'source.mp4'
    source.write_bytes(b'fixture')
    words = [word for plan in plans for word in plan.caption.words]
    build_result = SimpleNamespace(bundle=bundle, vision_analysis_seconds=0,
                                   occupancy_detection_seconds=0, cache_diagnostics={}, device='cpu')
    captured = []
    for route in ('legacy', 'spatiotemporal'):
        config = PipelineConfig(source, tmp_path/f'{route}.mp4', StyleConfig(style_v3=True),
                                LayoutConfig(), dynamic_captions=True, smart_placement=True,
                                placement_engine=route, subtitle_mode=mode)
        with patch('src.pipeline.transcribe', return_value=words), \
             patch('src.pipeline.align_words', side_effect=lambda _p, ws, **kw: ws), \
             patch('src.pipeline.extract_audio'), \
             patch('src.pipeline.build_analysis_bundle', return_value=build_result), \
             patch('src.pipeline.compose') as compose:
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
    from src.pipeline import run_pipeline
    plans, bundle, engine = inputs
    source = tmp_path/'source.mp4'
    source.write_bytes(b'fixture')
    config = PipelineConfig(source, tmp_path/'out.mp4', StyleConfig(style_v3=True), LayoutConfig(),
                            placement_engine='spatiotemporal')
    result = SimpleNamespace(bundle=bundle, vision_analysis_seconds=0,
                             occupancy_detection_seconds=0, cache_diagnostics={}, device='cpu')
    with patch('src.pipeline.transcribe', return_value=plans[0].caption.words), \
         patch('src.pipeline.align_words', side_effect=lambda _p, ws, **kw: ws), \
         patch('src.pipeline.build_analysis_bundle', return_value=result), \
         patch('src.pipeline.compose') as render, \
         patch('src._3_creative.placement.engine.plan_spatiotemporal', side_effect=PlacementFailure('unsafe')):
        with pytest.raises(RuntimeError, match='before rendering'):
            run_pipeline(config, video_info=engine.video)
    render.assert_not_called()


def test_config_validation_and_cli_help():
    from click.testing import CliRunner
    from src.cli import main
    with pytest.raises(ValueError, match='placement_engine'):
        PipelineConfig('i', 'o', StyleConfig(), LayoutConfig(), placement_engine='unknown')
    result = CliRunner().invoke(main, ['--help'])
    assert result.exit_code == 0
    assert '--placement-engine' in result.output


def test_spatiotemporal_pipeline_routing_isolation(inputs, tmp_path):
    from src.pipeline import run_pipeline
    plans, bundle, engine = inputs
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'fixture')
    words = [word for plan in plans for word in plan.caption.words]
    build_result = SimpleNamespace(
        bundle=bundle,
        vision_analysis_seconds=0,
        occupancy_detection_seconds=0,
        cache_diagnostics={},
        device='cpu',
    )
    config = PipelineConfig(
        source,
        tmp_path / 'spatiotemporal.mp4',
        StyleConfig(style_v3=True),
        LayoutConfig(),
        dynamic_captions=True,
        smart_placement=True,
        placement_engine='spatiotemporal',
        subtitle_mode='creative',
    )
    with patch('src.pipeline.transcribe', return_value=words), \
         patch('src.pipeline.align_words', side_effect=lambda _p, ws, **kw: ws), \
         patch('src.pipeline.extract_audio'), \
         patch('src.pipeline.build_analysis_bundle', return_value=build_result), \
         patch('src.pipeline.PlacementPlanner.plan', side_effect=AssertionError('PlacementPlanner.plan must not be called')), \
         patch('src.pipeline.PodcastPlacementPlanner.plan_placements', side_effect=AssertionError('PodcastPlacementPlanner.plan_placements must not be called')), \
         patch('src._3_creative.placement.placement_policy.plan_layer3_placements', side_effect=AssertionError('plan_layer3_placements must not be called')), \
         patch('src.pipeline.compose') as compose, \
         patch('src._3_creative.placement.engine.plan_spatiotemporal', wraps=plan_spatiotemporal) as spatiotemporal_spy:
        captured = []
        run_pipeline(config, video_info=engine.video, diagnostics_callback=captured.append)
        spatiotemporal_spy.assert_called_once()
        compose.assert_called_once()
        assert len(captured) == 1
        assert captured[0].creative_diagnostics['placement_route']['effective_engine'] == 'spatiotemporal'


def test_creative_proposals_generator_reused_across_all_captions(inputs):
    from src._3_creative.placement.candidates import CandidateProposal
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
    from src.core.pipeline_support import _enforce_bottom_safe_margin
    plans, bundle, engine = inputs
    video = engine.video

    creative_style, creative_layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, font_size=60),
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
