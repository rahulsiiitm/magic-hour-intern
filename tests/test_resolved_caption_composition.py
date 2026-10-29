"""Compiled row/word roles use production measurement, execution and replay."""
from dataclasses import replace
import pytest
from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, ResolvedCaptionLine, ResolvedWordStyle
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def test_compiled_roles_survive_plan_projection_measurement_and_saved_replay(tmp_path):
    video = VideoInfo(1886, 1060, 30, 5.)
    # This test supplies its own compiled rows, independent of manual grammar.
    template = replace(TEMPLATE_CATALOG['redline_kinetic'], kinetic_grammar=False, emphasis_threshold=None)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    plans = analyze_captions([Caption([Word('A', .1, .4), Word('promise', .4, 1.)]),
                              Caption([Word('Keep', 2., 2.3), Word('going', 2.3, 3.)])])
    rows = (ResolvedCaptionLine(0, 1, style.font_path, style.editorial_font_path, .6, 2., '#FFFFFF', '#FD060A', 'left'),
            ResolvedCaptionLine(1, 2, style.font_path, style.editorial_font_path, .6, 2., '#FFFFFF', '#FD060A', 'right'))
    roles = (ResolvedWordStyle(style.font_path, .6, '#FFFFFF'),
             ResolvedWordStyle(style.editorial_font_path, 2., '#FD060A'))
    plans[0] = replace(plans[0], resolved_lines=rows, resolved_word_styles=roles,
                       design_intensity='HERO', design_composition='support_hero')
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    projected, _, style = creative_plan_to_layout_input(draft, plans, style)
    assert projected[0].resolved_lines == rows and projected[0].resolved_word_styles == roles
    engine = LayoutEngine(video, style, layout)
    direct = LayoutEngine(video, style, layout, resolved_lines=rows, resolved_word_styles=roles)
    assert engine.measure_dynamic_caption(projected[0]) == direct.measure_dynamic_caption(projected[0])
    # A small support row does not reserve another full hero-height row.
    single = replace(projected[0], resolved_lines=(), resolved_word_styles=roles)
    assert engine.measure_dynamic_caption(projected[0])[1] < engine.measure_dynamic_caption(single)[1] * 2
    states = engine.build_dynamic_states(projected)
    assert states and any(w.resolved_font_path == style.editorial_font_path for s in states for w in s.rendered_words)
    next_reveal = min(s.start for s in states if s.start >= 2.)
    assert all(s.end <= next_reveal for s in states if s.start < 2.)
    source = tmp_path/'source.mp4'; source.write_bytes(b'identity')
    final = finalize_creative_plan(draft, states=states, plans=projected, style=style, layout=layout,
                                  video_info=video, source_video=source)
    path = tmp_path/'plan.json'; save_creative_plan(final, path)
    loaded = load_creative_plan(path)
    assert loaded.captions[0].resolved_word_styles == roles
    assert loaded.captions[0].design_intensity == 'HERO'
    assert str(style.font_path) not in path.read_text()
    assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)


def test_compiled_rows_reject_missing_source_words():
    video = VideoInfo(720, 1280, 30, 5.)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    plan = analyze_captions([Caption([Word('Keep', 0., 1.), Word('going', 1., 2.)])])[0]
    plan = replace(plan, resolved_lines=(ResolvedCaptionLine(1, 2, style.font_path, style.font_path,
                                                            1., 1., '#FFFFFF', '#FFFFFF', 'center'),))
    with pytest.raises(ValueError, match='exactly once'):
        LayoutEngine(video, style, layout).measure_dynamic_caption(plan)
