"""Manual design insets apply before measurement and survive sealed replay."""
from dataclasses import replace
from math import ceil
from unittest.mock import patch

import pytest

from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_adaptation import (
    adapt_template_plans, apply_template_execution_settings,
)
from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG

MARGIN_TEMPLATE_IDS = ("redline_kinetic", "sara")
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (
    compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan,
)
from magic_hour_subtitles._3_creative.creative_plan_io import load_creative_plan, save_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def settings(template_id, video, layout=None):
    template = TEMPLATE_CATALOG[template_id]
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout or LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    return template, style, layout


@pytest.mark.parametrize("template_id", MARGIN_TEMPLATE_IDS)
@pytest.mark.parametrize("dimensions", [(720, 1280), (1280, 720)])
def test_manual_canvas_is_reduced_before_measurement(template_id, dimensions):
    video = VideoInfo(*dimensions, 30, 6)
    _, style, layout = settings(template_id, video)
    minimum = ceil(video.width * (.15 if video.height > video.width else .08))
    assert layout.margin_x >= minimum
    engine = LayoutEngine(video, style, layout)
    # Template-authored width limits may make the canvas narrower still.
    assert engine.area_width <= video.width - 2 * layout.margin_x
    assert engine.constraints.safe_area.left >= minimum
    assert engine.constraints.safe_area.right <= video.width - minimum


@pytest.mark.parametrize("template_id", MARGIN_TEMPLATE_IDS)
@pytest.mark.parametrize("dimensions", [(720, 1280), (1280, 720)])
def test_stronger_user_platform_margins_are_preserved(template_id, dimensions):
    video = VideoInfo(*dimensions, 30, 6)
    stronger = ceil(video.width * .20)
    _, _, layout = settings(template_id, video, LayoutConfig(margin_x=stronger))
    assert layout.margin_x == stronger


def test_normal_fallback_does_not_acquire_manual_design_policy():
    video = VideoInfo(1280, 720, 30, 6)
    _, _, layout = settings("normal-subtitle", video, LayoutConfig(margin_x=17))
    assert layout.margin_x == 17


@pytest.mark.parametrize("template_id", MARGIN_TEMPLATE_IDS)
@pytest.mark.parametrize("dimensions", [(720, 1280), (1280, 720)])
def test_final_glyphs_effects_decorations_and_replay_respect_inset(tmp_path, template_id, dimensions):
    video = VideoInfo(*dimensions, 30, 6)
    template, style, layout = settings(template_id, video)
    phrases = ["Ambition changes everything", "A powerful transformation matters",
               "Remember the extraordinary strength of this promise"]
    original = analyze_captions([Caption([
        Word(text, i * 2 + j * .2, i * 2 + (j + 1) * .2)
        for j, text in enumerate(phrase.split())
    ]) for i, phrase in enumerate(phrases)])
    plans = adapt_template_plans(original, template, style=style, layout=layout, video_info=video)
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    plans, _, style = creative_plan_to_layout_input(draft, plans, style)
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states(plans)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source identity fixture")
    final = finalize_creative_plan(draft, states=states, plans=plans, style=style, layout=layout,
        video_info=video, source_video=source, composition=template.composition)
    renderer = SubtitleRenderer(video, style)
    # Raster validation includes real strokes, shadows/backing and serif rails,
    # rather than checking only anchor coordinates or measured word advances.
    for plan in plans:
        block = [s for s in final.approved_states
                 if plan.caption.start <= s.start < plan.caption.start + 2]
        state = max(block, key=lambda s: (len(s.rendered_words), sum(w.opacity for w in s.rendered_words)))
        alpha = renderer.render(state).getchannel("A")
        assert alpha.getbbox()
        assert alpha.crop((0, 0, layout.margin_x, video.height)).getbbox() is None
        assert alpha.crop((video.width - layout.margin_x, 0, video.width, video.height)).getbbox() is None
    assert [p.caption for p in plans] == [p.caption for p in original]
    path = tmp_path / "plan.json"
    save_creative_plan(final, path)
    loaded = load_creative_plan(path)
    assert loaded.execution_layout.margin_x == layout.margin_x
    with patch("magic_hour_subtitles._3_creative.style.template_adaptation.apply_template_execution_settings",
               side_effect=AssertionError("Replay must not resolve new margins")):
        assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)


def test_historical_sealed_layout_is_not_restyled(tmp_path):
    video = VideoInfo(1280, 720, 30, 3)
    template, style, layout = settings("sara", video)
    legacy_layout = replace(layout, margin_x=0)
    plans = analyze_captions([Caption([Word("Original", .1, .5), Word("plan", .5, 1.)])])
    draft = compile_creative_plan(plans, video, style=style, layout=legacy_layout, template=template)
    plans, _, style = creative_plan_to_layout_input(draft, plans, style)
    states = LayoutEngine(video, style, legacy_layout).build_dynamic_states(plans)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"historical identity")
    final = finalize_creative_plan(draft, states=states, plans=plans, style=style, layout=legacy_layout,
        video_info=video, source_video=source)
    path = tmp_path / "old-plan.json"
    save_creative_plan(final, path)
    loaded = load_creative_plan(path)
    assert loaded.execution_layout.margin_x == 0
    assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)
