"""Inline identity, bounded emphasis and final execution replay."""
import inspect

from src.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, ContentCategory
from src._3_creative.style.template_registry import resolve_production_template
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from src._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from src._3_creative.creative_plan_replay import build_states_from_creative_plan
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src._3_creative.typography.typography import FONT_REGISTRY


def fixture():
    phrases = ["we were just there", "neural network transforms habits", "and we can do that",
               "three times faster", "and then we were there", "social anxiety changed my life"]
    captions = [Caption([Word(t, i*2+j*.25, i*2+(j+1)*.25)
                         for j,t in enumerate(phrase.split())]) for i,phrase in enumerate(phrases)]
    template = resolve_production_template(explicit_template="inline_accent").template
    video = VideoInfo(1886,1060,30,14.)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template)
    return template, video, style, layout, analyze_captions(captions)


def test_identity_and_category_independence():
    template, video, style, layout, plans = fixture()
    assert FONT_REGISTRY[template.preset.primary_font].family == "Inter"
    assert FONT_REGISTRY[template.preset.primary_font].weight == 700
    assert style.font_path == style.editorial_font_path
    assert style.uppercase and style.normal_scale == style.editorial_scale == 1.
    assert (style.font_color, style.highlight_color) == ("#AEB4B2", "#77EAC4")
    assert layout.max_lines == 2
    a = compile_creative_plan(plans, video, style=style, layout=layout, template=template, category=ContentCategory.PRODUCT_TECH)
    b = compile_creative_plan(plans, video, style=style, layout=layout, template=template, category=ContentCategory.PODCAST_INTERVIEW)
    assert a.captions == b.captions and a.typography == b.typography
    assert a.template_id == b.template_id == "inline_accent"
    assert a.template_revision == b.template_revision == 2


def test_budget_suppresses_weak_and_adjacent_accents_without_changing_speech():
    template, _, _, _, plans = fixture()
    adapted = adapt_template_plans(plans, template)
    selected = [i for i,p in enumerate(adapted) if p.primary_span]
    assert selected and len(selected) <= int(len(plans)*.45)
    assert all(b-a > 1 for a,b in zip(selected, selected[1:]))
    assert not adapted[0].primary_span
    assert all(len(p.primary_span) <= 1 and not p.keyword_spans for p in adapted)
    assert [p.caption for p in adapted] == [p.caption for p in plans]


def test_approved_states_replay_preserves_palette_motion_and_position(tmp_path):
    template, video, style, layout, plans = fixture()
    plans = adapt_template_plans(plans, template)
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    plans, _, style = creative_plan_to_layout_input(draft, plans, style)
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states(plans)
    assert any(w.resolved_color == style.highlight_color for s in states for w in s.rendered_words)
    for p in plans:
        assert p.motion_style_plan.highlight_reveal_kind == "fade"
        assert p.motion_style_plan.normal_reveal_scale == 1.
        assert p.motion_style_plan.highlight_reveal_scale == 1.
        assert not p.motion_style_plan.caption_enter_enabled
        positions = {}
        for s in states:
            if p.caption.start <= s.start < p.caption.end:
                assert sum(w.resolved_color == style.highlight_color for w in s.rendered_words) <= 1
                for w in s.rendered_words:
                    assert w.y_offset == 0 and w.scale == 1.
                    key = (w.text,w.raw_start)
                    assert positions.setdefault(key,(w.x,w.y)) == (w.x,w.y)
    source = tmp_path/'source.mp4'; source.write_bytes(b'stable source identity')
    final = finalize_creative_plan(draft, states=states, plans=plans, style=style, layout=layout,
                                  video_info=video, source_video=source, composition=template.composition)
    path = tmp_path/'plan.json'; save_creative_plan(final,path)
    loaded = load_creative_plan(path)
    assert loaded.template_id == 'inline_accent' and loaded.template_revision == 2
    assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)
    # Catalog migration cannot restyle a sealed execution artifact.
    from unittest.mock import patch
    with patch('src._3_creative.style.template_registry.TEMPLATE_CATALOG', {}):
        assert build_states_from_creative_plan(loaded,video) == list(final.approved_states)


def test_no_renderer_semantic_or_template_branch_added():
    from src._5_render.renderer import SubtitleRenderer
    source = inspect.getsource(SubtitleRenderer)
    assert 'inline_accent' not in source and 'adapt_template_plans' not in source


def test_conversational_prominence_does_not_force_an_accent():
    template, _, _, _, _ = fixture()
    plans = analyze_captions([Caption([Word(text, i, i+.5)])
                              for i,text in enumerate(["probably", "clearly", "right", "wow", "okay", "usually"])])
    assert not any(p.primary_span for p in adapt_template_plans(plans,template))
