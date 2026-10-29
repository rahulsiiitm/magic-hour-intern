"""Regression coverage for stable reading zones and reserved-slot motion."""
from dataclasses import replace

import numpy as np
import pytest
from types import SimpleNamespace

from magic_hour_subtitles.core.models import Caption, FrameAnalysis, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.semantics.phrase_prominence import resolve_phrase_prominence
from magic_hour_subtitles._3_creative.motion.motion_style_plan import resolve_motion_style_plan
from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def plan(text, start=0):
    caption = Caption([Word(t, start + i * .4, start + (i + 1) * .4)
                       for i, t in enumerate(text.split())])
    return resolve_phrase_prominence(analyze_captions([caption]), category="product-tech")[0]


@pytest.mark.parametrize("text", ["Tons of great", "can be moved", "Now this is a very"])
def test_generic_technical_speech_does_not_force_a_hero(text):
    assert not plan(text).primary_span


@pytest.mark.parametrize("text,kind", [("RTX 5090", "typewriter"), ("ASUS ROG", "pop")])
def test_technical_motion_is_semantic(text, kind):
    motion = resolve_motion_style_plan(plan(text), StyleConfig(caption_style_preset_source="tech-premium"))
    assert motion.highlight_reveal_kind == kind


def test_compiler_preserves_resolved_technical_accent():
    from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import _resolve_glow_debt_in_visual_style
    from magic_hour_subtitles._3_creative.style.caption_style_presets import resolve_caption_style_preset
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    preset = resolve_caption_style_preset("tech-premium")
    style = apply_caption_style_preset(StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), preset)
    visual = resolve_visual_style_plan(VideoInfo(720, 1280, 30., 3.), style,
                                       caption_style_preset=preset)
    result = _resolve_glow_debt_in_visual_style(visual, SimpleNamespace(glow_family="crisp_tech_glow"))
    assert result is visual
    assert result.palette.accent == "#9BD8FF"
    assert not result.backing.white_glow_enabled


def test_typewriter_reserves_slots_and_finishes_before_next_word():
    video = VideoInfo(720, 1280, 30., 3.)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, "tech-premium")
    states = LayoutEngine(video, style, layout).build_dynamic_states([plan("RTX 5090")])
    assert any(w.visible_characters is not None for s in states for w in s.rendered_words)
    for token in ("RTX", "5090"):
        words = [w for s in states for w in s.rendered_words if w.text == token]
        assert len({(w.x, w.y) for w in words}) == 1
        assert words[-1].visible_characters is None
    renderer = SubtitleRenderer(video, style)
    for state in states:
        assert renderer.render(state).size == (720, 1280)


def test_disabled_motion_never_leaves_partial_characters():
    video = VideoInfo(720, 1280, 30., 3.)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = replace(apply_caption_style_preset(style, "tech-premium"), enable_animation=False)
    states = LayoutEngine(video, style, layout).build_dynamic_states([plan("RTX 5090")])
    assert all(w.visible_characters is None for s in states for w in s.rendered_words)


def test_impact_bounce_stays_inside_final_measured_scale():
    video = VideoInfo(720, 1280, 30., 3.)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = replace(apply_caption_style_preset(style, "tech-premium"), caption_style_preset_source="none")
    caption = replace(plan("ASUS ROG"), emphasis_intent="excited")
    assert resolve_motion_style_plan(caption, style).highlight_reveal_kind == "bounce"
    states = LayoutEngine(video, style, layout).build_dynamic_states([caption])
    words = [w for s in states for w in s.rendered_words]
    assert any(w.scale < style.editorial_scale for w in words)
    assert all(w.scale <= style.editorial_scale for w in words)


def test_production_portrait_keeps_safe_middle_zone_after_obstruction_clears():
    video = VideoInfo(720, 1280, 30., 3.)
    empty = np.zeros((128, 72), dtype=np.float32)
    blocked = empty.copy()
    blocked[90:, :] = 1
    frames = [FrameAnalysis(0., 0, 72, 128, blocked, empty, empty),
              FrameAnalysis(1.6, 48, 72, 128, empty, empty, empty, scene_cut=True)]
    plans = [plan("ASUS ROG"), plan("RTX 5090", 1.6)]
    placements = PlacementPlanner(video, LayoutConfig(), production=True).plan(
        plans, frames, [(240, 70), (240, 70)])
    assert [p.placement.name for p in placements] == ["middle-center", "middle-center"]
    assert placements[-1].anchor_retained
