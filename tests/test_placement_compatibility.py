"""Stage C1 measurement parity; no placement policy or evaluation logic."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest

from magic_hour_subtitles._3_creative.placement.compatibility import measure_legacy_placement
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    Caption, CaptionPlan, CaptionStyle, LayoutConfig, Placement,
    StyleConfig, Tone, VideoInfo, Word,
)


@pytest.fixture(params=[(720, 1280), (1886, 1060)], ids=['portrait', 'landscape'])
def scene(request):
    width, height = request.param
    video = VideoInfo(width, height, 30, 10)
    style, layout = resolve_visual_config(
        video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, shadow_blur=4, shadow_offset=6), LayoutConfig(),
    )
    plan = CaptionPlan(
        Caption([Word('Measured', 0, .5), Word('caption', .5, 1)]),
        Tone.NEUTRAL, (1,), CaptionStyle('#FFFFFF', '#FFFFFF', '#FFFF00'),
        dynamic_hero_index=1,
    )
    return plan, LayoutEngine(video, style, layout), width, height


def measure(plan, placement, engine):
    return measure_legacy_placement(
        plan, placement, engine,
        candidate_id='seed-1', source='legacy-fixture',
        geometry_revision='revision-1',
    )


@pytest.mark.parametrize('name,alignment,y_fraction', [
    ('bottom-center-safe', 'center', .8),
    ('center', 'center', .45),
    ('middle-left', 'left', .45),
    ('middle-right', 'right', .45),
])
def test_direct_parity_identity_immutability_and_determinism(scene, name, alignment, y_fraction):
    plan, engine, width, height = scene
    placement = Placement(name, 50, int(height * y_fraction), width - 100, 120, alignment)
    original_plan, original_placement = deepcopy(plan), deepcopy(placement)
    direct = engine.measure_final_visual_bbox(plan, placement)
    with patch.object(engine, 'measure_final_visual_bbox', wraps=engine.measure_final_visual_bbox) as spy:
        candidate = measure(plan, placement, engine)
        spy.assert_called_once_with(plan, placement)
        assert spy.call_args.args[0] is plan
        assert spy.call_args.args[1] is placement
    assert candidate.visual_bbox == direct
    assert candidate.placement is placement
    assert candidate.source == 'legacy-fixture'
    assert measure(plan, placement, engine) == candidate
    assert plan == original_plan
    assert placement == original_placement


def test_remeasurement_identity_and_revision_are_independent(scene):
    plan, engine, width, height = scene
    placement = Placement('center', 50, 300, width - 100, 120)
    first = measure(plan, placement, engine)
    moved = replace(placement, x=87, y=353)
    second = measure(plan, moved, engine)
    assert second.visual_bbox == engine.measure_final_visual_bbox(plan, moved)
    assert second.visual_bbox == tuple(v + delta for v, delta in zip(first.visual_bbox, (37, 53, 37, 53)))
    assert first.candidate_id == second.candidate_id
    changed_metadata = measure_legacy_placement(
        plan, placement, engine, candidate_id='other-id', source='other-source',
        geometry_revision='caller-revision-9',
    )
    assert changed_metadata.visual_bbox == first.visual_bbox
    assert changed_metadata.candidate_id == 'other-id'
    assert changed_metadata.source == 'other-source'
    assert changed_metadata.geometry_revision == 'caller-revision-9'


@pytest.mark.parametrize('origin', [-5000, 5000])
def test_unsafe_measured_bounds_are_not_repaired(scene, origin):
    plan, engine, width, height = scene
    placement = Placement('center', origin, origin, width - 100, 120)
    candidate = measure(plan, placement, engine)
    assert candidate.placement is placement
    assert candidate.visual_bbox == engine.measure_final_visual_bbox(plan, placement)
    if origin < 0:
        # Layer 4 may adjust positioned words; preserve its negative ink edge.
        assert candidate.visual_bbox[0] < 0
    else:
        assert candidate.visual_bbox[2] > width and candidate.visual_bbox[3] > height


def test_dynamic_effect_envelope_uses_layer4(scene):
    plan, engine, width, height = scene
    placement = Placement('center', 50, 300, width - 100, 120)
    assert engine.style.caption_style_mode is CaptionStyleMode.DYNAMIC
    effect = measure(plan, placement, engine)
    plain_engine = LayoutEngine(
        engine.video, replace(engine.style, shadow_blur=0, shadow_offset=0), engine.layout,
    )
    plain = measure(plan, placement, plain_engine)
    assert effect.visual_bbox == engine.measure_final_visual_bbox(plan, placement)
    assert plain.visual_bbox == plain_engine.measure_final_visual_bbox(plan, placement)
    assert effect.visual_bbox != plain.visual_bbox


def test_measurement_has_no_acquisition_selection_or_repair(scene):
    plan, engine, width, height = scene
    placement = Placement('center', 50, 300, width - 100, 120)
    forbidden = [
        'cv2.VideoCapture',
        'magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze',
        'magic_hour_subtitles._2_speech.transcription.transcribe',
        'magic_hour_subtitles._1_understanding.analysis_cache.AnalysisCache.write',
        'magic_hour_subtitles._3_creative.placement.placement.PlacementPlanner.plan',
        'magic_hour_subtitles.pipeline_support._enforce_bottom_safe_margin',
    ]
    with ExitStack() as stack:
        spies = [stack.enter_context(patch(target, side_effect=AssertionError(target)))
                 for target in forbidden]
        measure(plan, placement, engine)
        for spy in spies:
            spy.assert_not_called()
