"""Final Layer 4 containment, independent of candidate acceptance."""
from dataclasses import replace

import pytest

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.constraints import LayoutConstraints
from magic_hour_subtitles._4_layout.geometry import Rect
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.models import Caption, LayoutConfig, Placement, PlacementPlan, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def make_engine(video, margin=0, constraints=None):
    style, layout = resolve_visual_config(
        video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(margin_x=margin, margin_y=0)
    )
    return LayoutEngine(video, style, layout, constraints=constraints)


def make_plan(text):
    return analyze_captions([Caption([
        Word(word, i * .3, (i + 1) * .3)
        for i, word in enumerate(text.split())
    ])])[0]


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("margin", [0, 48])
def test_landscape_side_ink_and_effects_fit_without_anchor_change(side, margin):
    video = VideoInfo(1886, 1060, 30, 10)
    engine = make_engine(video, margin)
    plan = make_plan("which doesn't exist anymore")
    width, height = engine.measure_dynamic_caption(plan)
    placement = Placement("middle-" + side, margin if side == "left" else video.width - margin - width,
                          450, width, height)
    raw = engine.measure_final_visual_bbox(plan, placement)
    assert raw[0] < margin if side == "left" else raw[2] > video.width - margin
    box = engine.measure_final_visual_bbox(plan, placement, contain=True)
    assert margin <= box[0] < box[2] <= video.width - margin
    assert 0 <= box[1] < box[3] <= video.height
    states = engine.build_dynamic_states([plan], [PlacementPlan(plan, placement)])
    coordinates = {}
    for state in states:
        for word in state.rendered_words:
            coordinates.setdefault(word.text, set()).add((word.x, word.y))
    assert all(len(xy) == 1 for xy in coordinates.values())
    # Render on a padded canvas so frame clipping cannot hide overflowing ink.
    pad = 100
    renderer = SubtitleRenderer(replace(video, width=video.width + 2 * pad,
                                        height=video.height + 2 * pad), engine.style)
    final = replace(states[-1], rendered_words=[
        replace(word, x=word.x + pad, y=word.y + pad)
        for word in states[-1].rendered_words
    ])
    ink = renderer.render(final).getchannel("A").getbbox()
    assert ink is not None
    assert pad + margin <= ink[0] < ink[2] <= pad + video.width - margin
    assert pad <= ink[1] < ink[3] <= pad + video.height
    assert placement.name == "middle-" + side
    # Proposal bounds remain raw: this fix must not alter Layer 3 acceptance.
    assert engine.measure_final_visual_bbox(plan, placement) == raw


def test_long_landscape_caption_wraps_and_honors_supplied_safe_area():
    video = VideoInfo(1886, 1060, 30, 20)
    constraints = LayoutConstraints(1886, 1060, Rect(100, 120, 1686, 800))
    engine = make_engine(video, 64, constraints)
    plan = make_plan("A long wide caption about uncomfortable repetitive thoughts and becoming more aware")
    width, height = engine.measure_dynamic_caption(plan)
    line_count = engine.dynamic_line_count(plan)
    assert line_count > 1
    placement = Placement("middle-right", video.width - width, 0, width, height)
    box = engine.measure_final_visual_bbox(plan, placement, contain=True)
    assert 100 <= box[0] < box[2] <= 1786
    assert 120 <= box[1] < box[3] <= 920
    engine.build_dynamic_states([plan], [PlacementPlan(plan, placement)])
    assert engine.dynamic_line_count(plan) == line_count


@pytest.mark.parametrize("anchor", ["bottom-center-safe", "middle-center-safe"])
def test_portrait_containment_preserves_existing_word_geometry(anchor):
    video = VideoInfo(720, 1280, 30, 10)
    engine = make_engine(video)
    plan = make_plan("Keep the portrait placement unchanged")
    width, height = engine.measure_dynamic_caption(plan)
    placement = Placement(anchor, (video.width - width) // 2, 700, width, height)
    original = engine._position_dynamic_caption(plan, placement)
    assert engine._contain_dynamic_caption(plan, original) == original
    assert engine.measure_final_visual_bbox(plan, placement, contain=True) == engine.measure_final_visual_bbox(plan, placement)



def test_final_measurement_fits_late_weight_and_keeps_caption_position_stable():
    from magic_hour_subtitles._4_layout.layout import approve_execution_geometry
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds
    engine = make_engine(VideoInfo(1280, 720, 30, 4), 48)
    plan = make_plan("A wider weighted caption")
    states = engine.build_dynamic_states([plan])
    changed = [replace(state, rendered_words=[replace(word, x=word.x + 900,
        resolved_weight_boost=2) for word in state.rendered_words]) for state in states]
    approved, records = approve_execution_geometry(changed, [plan], engine.video, engine.style, engine.layout)
    assert records[0]["dx"] < 0
    coordinates = {}
    for state in approved:
        for word in state.rendered_words:
            bounds = measure_rendered_word_bounds(state.visual_style or engine.style, word)
            assert 48 <= bounds[0] < bounds[2] <= 1232
            coordinates.setdefault(word.raw_start, set()).add((word.x, word.y))
    assert all(len(points) == 1 for points in coordinates.values())
    assert [(state.start, state.end) for state in approved] == [(state.start, state.end) for state in states]
