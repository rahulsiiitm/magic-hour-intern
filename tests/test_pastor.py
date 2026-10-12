"""Pastor identity, stressed headline grammar, motion, stroke option and sealed replay."""
from unittest.mock import patch

import pytest

from src.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, SemanticFontRole
from src._2_speech.prominence import WordProminence
from src._3_creative.motion.keyframe_motion import (motion_extent, onset_readability_errors,
                                                    resolve_motion_preset, validate_keyframe_motion_plan)
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.planning.creative_plan_compiler import (compile_creative_plan, creative_plan_to_layout_input,
                                                             finalize_creative_plan)
from src._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from src._3_creative.creative_plan_replay import build_states_from_creative_plan
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.stressed_headline_treatments import (HEADLINE_SCALE, SUPPORT_SCALE,
                                                                apply_headline_stroke, headline_indices)
from src._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from src._3_creative.style.template_registry import (EXPERIMENTAL_TEMPLATE_IDS, LAUNCH_TEMPLATE_IDS,
                                                     TEMPLATE_CATALOG, resolve_production_template)
from src._3_creative.typography.typography import FONT_REGISTRY
from src._4_layout.layout import LayoutEngine, resolve_visual_config

YELLOW, SOFT = '#F2E14C', '#F4EBB0'


def fixture(video=VideoInfo(1080, 1920, 30, 20.)):
    template = resolve_production_template(explicit_template='pastor').template
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    return template, video, style, layout


def plans_for(*phrases):
    return analyze_captions([Caption([Word(t, i * 3 + j * .3, i * 3 + (j + 1) * .3)
                                      for j, t in enumerate(text.split())])
                             for i, text in enumerate(phrases)])


def stress(plans, winners):
    """Measured acoustic evidence selecting ``winners[i]`` in block ``i``."""
    return tuple(tuple(WordProminence(k, w.text, .8, .8, 0., 0., SemanticFontRole.BASE,
                                      selected=k == winners[i], acoustic_confidence=1.,
                                      reasons=('stress:measured',))
                       for k, w in enumerate(p.caption.words)) for i, p in enumerate(plans))


def test_identity_fonts_palette_and_redline_speech_grammar():
    template, _, style, layout = fixture()
    redline = TEMPLATE_CATALOG['redline_kinetic']
    assert 'pastor' in EXPERIMENTAL_TEMPLATE_IDS and 'pastor' not in LAUNCH_TEMPLATE_IDS
    assert FONT_REGISTRY[template.preset.hero_font].family == 'Anton'
    assert FONT_REGISTRY[template.preset.primary_font].family == 'Montserrat'
    assert style.highlight_color == YELLOW and style.font_color == SOFT and not style.uppercase
    # Clean type: a slight soft shadow, no outline, glow or backing by default.
    assert style.shadow_alpha > 0 and style.outline_width == 0 and not style.backplate_enabled
    assert style.perceptual_word_offset_ms == 0 and layout.max_lines == 3
    # Redline's segmentation and stress settings; its own look and placement.
    for field in ('weak_boundary_words', 'release_hanging_words', 'max_block_words',
                  'emphasis_threshold', 'hero_threshold', 'hero_fraction', 'hero_gap_seconds'):
        assert getattr(template, field) == getattr(redline, field)
    assert template.stressed_headline_grammar and not template.kinetic_grammar
    assert template.reading_line_placement and template.reading_line_anchor[0] == 'top'
    assert template.reading_line_anchor[1] < .2
    # Any real overlap with a face in the top band moves the block (planner default: 20%).
    from src._3_creative.placement.placement import READING_LINE_FACE_OVERLAP
    assert template.reading_line_face_overlap < READING_LINE_FACE_OVERLAP
    assert template.keyframe_motion == 'pastor_pop' and template.frame_exact_export


def test_stressed_word_becomes_huge_upper_case_headline_above_quiet_support():
    template, video, style, layout = fixture()
    plans = plans_for('you have to break habits', 'this is the power of ambition')
    adapted = adapt_template_plans(plans, template, stress(plans, (3, 5)), style=style, layout=layout,
                                   video_info=video)
    assert [w for p in adapted for w in p.caption.words] == [w for p in plans for w in p.caption.words]
    first = adapted[0]
    # "break" was stressed; the adjacent content word "habits" joins it.
    assert first.primary_span == (3, 4) and first.design_intensity == 'ACCENT'
    assert [row.indices for row in first.resolved_lines] == [(3, 4), (0, 1, 2)]
    assert first.resolved_lines[0].gap_after_em > 0
    # Two headline words stay apart through the 1.08x pop overshoot.
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states([first])
    big = [w for w in states[-1].rendered_words if w.text in ('BREAK', 'HABITS')]
    from src._4_layout.text_measurement import measure_rendered_word_bounds
    left, right = (measure_rendered_word_bounds(style, w) for w in sorted(big, key=lambda w: w.x))
    grow = (motion_extent(resolve_motion_preset('pastor_pop')).max_scale - 1) / 2 * max(
        left[2] - left[0], right[2] - right[0])
    assert right[0] - left[2] > 2 * grow
    for k, role in enumerate(first.resolved_word_styles):
        big = k in first.primary_span
        assert role.uppercase == big and role.lowercase == (not big)
        assert role.color == (YELLOW if big else SOFT)
        # A wide headline shrinks on its own; support keeps its authored size.
        assert (2 * SUPPORT_SCALE <= role.scale <= HEADLINE_SCALE) if big else role.scale == SUPPORT_SCALE
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    texts = [w.text for w in engine.build_dynamic_states([first])[-1].rendered_words if w.text]
    assert texts == ['BREAK', 'HABITS', 'you', 'have', 'to']  # headline row first
    # Idempotent: replanning sealed plans changes nothing.
    assert adapted == adapt_template_plans(adapted, template, style=style, layout=layout, video_info=video)


def test_headline_companions_and_unaccented_blocks():
    from dataclasses import replace
    power, little, go = plans_for('the power of ambition', 'it is so', 'go')
    # "power" and "ambition" are not adjacent; a stopword never joins the headline.
    assert headline_indices(replace(power, primary_span=(1,), v3_hero_index=1)) == (1,)
    assert headline_indices(replace(little, primary_span=(1,), v3_hero_index=1)) == (1,)
    assert headline_indices(replace(go, primary_span=(), v3_hero_index=None)) == ()


def test_landing_accent_splits_into_its_own_headline_block():
    template, video, style, layout = fixture()
    plans = plans_for('this is the power of ambition')
    adapted = adapt_template_plans(plans, template, stress(plans, (5,)), style=style, layout=layout,
                                   video_info=video)
    # Redline's punch split: the lead-in stays quiet, the landing word is alone.
    assert [[w.text for w in p.caption.words] for p in adapted] == [
        ['this', 'is', 'the', 'power', 'of'], ['ambition']]
    assert adapted[0].design_intensity == 'BASE' and adapted[0].primary_span == ()
    assert adapted[1].primary_span == (0,) and adapted[1].resolved_word_styles[0].uppercase


def test_wide_support_wraps_and_blocks_fit_the_canvas():
    template, video, style, layout = fixture()
    plans = plans_for('whatever you do every single morning matters', 'Transformation')
    adapted = adapt_template_plans(plans, template, stress(plans, (6, 0)), style=style, layout=layout,
                                   video_info=video)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    for plan in adapted:
        width, _ = engine.measure_dynamic_caption(plan)
        assert width <= engine.area_width
        covered = sorted(k for row in plan.resolved_lines for k in row.indices)
        assert covered == list(range(len(plan.caption.words)))
    # The landing word split off; the long quiet lead-in wraps into two rows.
    assert [len(p.resolved_lines) for p in adapted] == [2, 1, 1]
    assert adapted[0].design_intensity == 'BASE' and adapted[2].primary_span == (0,)


def test_pastor_pop_motion_rises_with_overshoot_and_stays_readable():
    plan = resolve_motion_preset('pastor_pop')
    assert not validate_keyframe_motion_plan(plan) and not onset_readability_errors(plan)
    extent = motion_extent(plan)
    assert extent.max_scale > 1.03  # overshoot
    assert extent.dy_em[1] >= .35 and extent.dy_em[0] < 0  # from below, slight upward overshoot
    assert {t.targets for t in plan.tracks} == {'primary', 'non_primary'}


def test_stroke_option_is_thin_yellow_and_pastor_only():
    template, _, style, _ = fixture()
    stroked = apply_headline_stroke(style, template)
    assert stroked.outline_color == YELLOW and stroked.outline_alpha == 255
    assert 2 <= stroked.outline_width <= round(style.font_size * .06)
    with pytest.raises(ValueError):
        apply_headline_stroke(style, TEMPLATE_CATALOG['redline_kinetic'])
    from src.core.models import PipelineConfig
    with pytest.raises(ValueError, match='pastor'):
        PipelineConfig('input.mp4', 'output.mp4', StyleConfig(), LayoutConfig(),
                       caption_style_preset='redline_kinetic', pastor_stroke=True)
    assert PipelineConfig('input.mp4', 'output.mp4', StyleConfig(), LayoutConfig(),
                          caption_style_preset='pastor', pastor_stroke=True).pastor_stroke


def test_sealed_plan_replays_without_regrammar(tmp_path):
    template, video, style, layout = fixture(VideoInfo(1920, 1080, 30, 10.))
    plans = plans_for('you have to break habits', 'and then what')
    adapted = adapt_template_plans(plans, template, stress(plans, (3, 2)), style=style, layout=layout,
                                   video_info=video)
    draft = compile_creative_plan(adapted, video, style=style, layout=layout, template=template)
    projected, _, style = creative_plan_to_layout_input(draft, adapted, style)
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states(projected)
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'identity')
    final = finalize_creative_plan(draft, states=states, plans=projected, style=style, layout=layout,
                                   video_info=video, source_video=source)
    path = tmp_path / 'plan.json'
    save_creative_plan(final, path)
    loaded = load_creative_plan(path)
    assert loaded.template_id == 'pastor' and loaded.template_revision == 1
    assert any(role.lowercase for c in loaded.captions for role in c.resolved_word_styles)
    with patch('src._3_creative.style.template_registry.TEMPLATE_CATALOG', {}), patch(
            'src._3_creative.style.template_adaptation.adapt_template_plans',
            side_effect=AssertionError('adaptation during replay')):
        assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)


def test_landscape_face_side_only_for_blocks_a_face_pushes_off_the_top_line():
    from types import SimpleNamespace
    from src._3_creative.style.stressed_headline_treatments import _face_pushed, _legible
    assert TEMPLATE_CATALOG['pastor'].landscape_face_side
    line = [SimpleNamespace(change_reason=r) for r in (
        'initial-reading-line', 'face-occlusion-shift', 'stable-offset-line',
        'return-to-reading-line', 'occupancy-cost-shift', 'stable-offset-line', 'face-occlusion-least-bad')]
    # An occupancy shift (burned-in card) is not a reason to move beside the face.
    assert _face_pushed(line) == [False, True, True, False, False, False, True]
    template, video, style, layout = fixture(VideoInfo(1920, 1080, 30, 10.))
    plans = plans_for('you have to break habits')
    plan = adapt_template_plans(plans, template, stress(plans, (3,)), style=style, layout=layout,
                                video_info=video)[0]
    from dataclasses import replace
    assert _legible(plan, plan)
    tiny = replace(plan, resolved_word_styles=tuple(replace(w, scale=w.scale * .5)
                                                    for w in plan.resolved_word_styles))
    assert not _legible(tiny, plan)  # support below 90% of its authored size
