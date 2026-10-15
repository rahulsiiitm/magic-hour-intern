"""Milo (tscaps templates/milo) identity, anchor-word grammar, motion and blending."""
from dataclasses import replace

import numpy as np
from PIL import Image

from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, RenderedWord, SubtitleState
from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks
from magic_hour_subtitles._3_creative.motion.keyframe_motion import (KeyframeMotionPlan, onset_readability_errors,
                                                    resolve_motion_preset, validate_keyframe_motion_plan)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.anchor_word_treatments import anchor_scale, flex_rows, small_scale
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from magic_hour_subtitles._3_creative.style.template_registry import (EXPERIMENTAL_TEMPLATE_IDS, LAUNCH_TEMPLATE_IDS,
                                                     resolve_production_template)
from magic_hour_subtitles._3_creative.typography.display_text import remove_trailing_punctuation
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.keyframe_sampling import AnimatedCaption, evaluate_word_channels
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer

TEXT = "The first three seconds, decide whether anyone watches. Go to it."


def words(text=TEXT, step=.3):
    return [Word(t, .2 + i * step, .2 + i * step + .25) for i, t in enumerate(text.split())]


def fixture(video):
    template = resolve_production_template(explicit_template='milo').template
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    plans = analyze_captions(chunk_clause_char_blocks(words(), min_chars=0, max_chars=35))
    return template, style, layout, adapt_template_plans(plans, template, style=style, layout=layout,
                                                         video_info=video)


def test_identity_fonts_and_reference_values():
    template, style, layout, _ = fixture(VideoInfo(720, 1280, 30, 8.))
    assert 'milo' in EXPERIMENTAL_TEMPLATE_IDS and 'milo' not in LAUNCH_TEMPLATE_IDS
    small, anchor = FONT_REGISTRY[template.preset.primary_font], FONT_REGISTRY[template.preset.hero_font]
    assert (small.family, small.license, anchor.family) == ('Lobster', 'OFL-1.1', 'Anton')
    # 3.5cqh, white, small-word shadow 0 .04em .22em at 70%, nothing else.
    assert style.font_size == round(1280 * .035) and style.font_color == '#FFFFFF'
    assert style.shadow_alpha == 179 and not style.white_glow_enabled and not style.black_glow_enabled
    assert style.outline_width == 0 and not style.backplate_enabled and style.remove_trailing_punctuation
    assert template.clause_char_limits == (0, 35) and template.hold_gap_seconds == 1.
    assert template.keyframe_motion == 'milo_entrance' and template.frame_exact_export


def test_reference_size_formulas_and_flex_rows():
    assert anchor_scale(7) == 27 / 7 and anchor_scale(3) == 4.5 and anchor_scale(20) == 2.
    assert small_scale(23, 7) == 1. and small_scale(30, 3) == .5 and small_scale(200, 3) == .3
    assert flex_rows([10, 10, 10], 25) == [(0, 2), (2, 3)]
    assert flex_rows([10, 10], 25, gap=6) == [(0, 1), (1, 2)]


def test_single_word_rows_keep_phone_readable_size_without_resizing_the_big_word():
    from magic_hour_subtitles._4_layout.resolved_caption_fit import minimum_readable_font_size
    for video in (VideoInfo(720,1280,30,5.),VideoInfo(1920,1080,30,5.)):
        template,style,layout,_=fixture(video)
        plans=analyze_captions([Caption([Word('No,',0,.5)])])
        adapted=adapt_template_plans(plans,template,style=style,layout=layout,video_info=video)
        assert round(style.font_size*adapted[0].resolved_word_styles[0].scale)>=minimum_readable_font_size(video)
        # Landscape type is already above the floor (.060/.043 proportion).
        assert ('anchor-word:single-line-minimum' in adapted[0].prominence_reasons) == (
            style.font_size < minimum_readable_font_size(video))
        assert adapted[0].caption.words==plans[0].caption.words


def test_landscape_type_follows_the_v3_proportion_and_browser_synthetic_bold():
    from magic_hour_subtitles._3_creative.style.anchor_word_treatments import synthetic_bold
    _template, portrait, _layout, _plans = fixture(VideoInfo(1080, 1920, 30, 8.))
    _template, landscape, _layout, plans = fixture(VideoInfo(1920, 1080, 30, 8.))
    assert portrait.font_size == round(1920 * .035) and landscape.font_size == round(1080 * .0488)
    # Skia strokes 1/24 of the size at 9px easing to 1/32 at 36px+, half per side.
    assert synthetic_bold(9) == round(9 / 48, 2) and synthetic_bold(64) == 1.
    assert synthetic_bold(22.5) == round(22.5 * (1 / 24 + .5 * (1 / 32 - 1 / 24)) / 2, 2)
    small = plans[0].resolved_word_styles[0]
    assert small.weight_boost == synthetic_bold(landscape.font_size * small.scale)


def test_trailing_punctuation_is_display_only():
    assert [remove_trailing_punctuation(t) for t in ('end.', 'said "hi".', 'wait...', '15:30', 'what?!')] == \
        ['end', 'said "hi"', 'wait', '15:30', 'what?!']


def test_anchor_word_rows_in_portrait_and_landscape():
    for video in (VideoInfo(720, 1280, 30, 8.), VideoInfo(1920, 1080, 30, 8.)):
        _template, style, layout, plans = fixture(video)
        first = plans[0]
        assert [w.text for w in first.caption.words][-1] == "seconds,"
        roles = first.resolved_word_styles
        assert roles[-1].uppercase and roles[-1].blend_mode == 'difference' and roles[-1].scale == 27 / 7
        assert all(r.blend_mode is None and r.scale == roles[0].scale for r in roles[:-1])
        rows = first.resolved_lines
        assert [r.alignment for r in rows] == ['justify', 'center'] and rows[-1].indices == (3,)
        assert all(r.reveal_at_block_start and r.line_box_em for r in rows)
        engine = LayoutEngine(video, style, layout)
        snapshot = dict(engine._resolved_plan_engine(first)._position_dynamic_caption(first))
        big = snapshot[3]
        assert big.text == 'SECONDS' and big.resolved_blend_mode == 'difference'
        assert all(snapshot[i].y < big.y for i in range(3))  # small words above the anchor
        # Short last words keep the plain centred row (no anchor).
        plain = [p for p in plans if ' '.join(w.text for w in p.caption.words).startswith('Go to')]
        assert plain and 'anchor-word:plain' in plain[0].prominence_reasons


def test_entrance_slides_only_on_breathing_points():
    plan = resolve_motion_preset('milo_entrance')
    assert validate_keyframe_motion_plan(plan) == [] and onset_readability_errors(plan) == []
    assert KeyframeMotionPlan.from_dict(plan.to_dict()) == plan
    words_ = tuple(RenderedWord(t, 100 * i, 50) for i, t in enumerate(('a', 'b', 'C')))
    caption = AnimatedCaption(words_, (1., 1., 1.), (0, 0, 1), 1., 3., 40)
    ordinary = [evaluate_word_channels(plan, caption, i, 1.) for i in range(3)]
    assert all(c['dx_em'] == 0 and c['dy_em'] == .1 and c['opacity'] == .5 for c in ordinary)
    pause = replace(caption, breathing_point=True)
    small, anchor = (evaluate_word_channels(plan, pause, i, 1.) for i in (0, 2))
    assert small['dx_em'] == -1.5 and anchor['dx_em'] == 1.5 and small['dy_em'] == 0
    settled = evaluate_word_channels(plan, pause, 2, 1.5)
    assert settled['dx_em'] == 0 and settled['opacity'] == 1


def test_portrait_slide_stops_at_the_platform_safe_area():
    from fractions import Fraction
    from magic_hour_subtitles._4_layout.keyframe_sampling import _frame_words
    from magic_hour_subtitles.pipeline import _portrait_travel_rooms
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    plan = resolve_motion_preset('milo_entrance')
    words_ = tuple(RenderedWord(t, 300 + 100 * i, 50) for i, t in enumerate(('a', 'b', 'C')))
    caption = AnimatedCaption(words_, (1., 1., 1.), (0, 0, 1), 1., 3., 40, breathing_point=True)
    rate = Fraction(30)
    free = dict(_frame_words(plan, caption, 30, rate))
    bounded = dict(_frame_words(plan, replace(caption, travel_room=(20, 10)), 30, rate))
    assert free[2].x - words_[2].x == 60 and free[0].x - words_[0].x == -60  # 1.5em of 40 px
    assert bounded[2].x - words_[2].x == 10 and bounded[0].x - words_[0].x == -20
    placed = [PlacementPlan(None, Placement('bottom-center', 100, 900, 500, 120))]
    # Portrait: room to the union of platform insets (left 5%, right 12% of 720).
    assert _portrait_travel_rooms(placed, VideoInfo(720, 1280, 30, 4.), None) == [(64, 33)]
    assert _portrait_travel_rooms(placed, VideoInfo(1280, 720, 30, 4.), None) == ()


def test_per_word_difference_keeps_ordinary_words_on_support():
    style = StyleConfig(font_path=str(FONT_REGISTRY['inter_bold'].path), font_size=30, style_v3=True)
    state = SubtitleState([RenderedWord('small', 60, 40),
                           RenderedWord('BIG', 60, 110, resolved_blend_mode='difference')], start=0, end=1)
    renderer = SubtitleRenderer(VideoInfo(240, 160, 30, 1), style)
    support, glyphs = renderer.render_layers(state)
    top, bottom = (0, 0, 240, 80), (0, 80, 240, 160)
    assert support.crop(top).getbbox() and not glyphs.crop(top).getbbox()
    # BIG's fill goes to the difference mask; its soft shadow stays on support
    # (a dark edge on mid-grey video), below and right of its fill.
    assert glyphs.crop(bottom).getbbox() and support.crop(bottom).getbbox()
    assert np.asarray(support.crop(bottom))[..., :3].max() < 40  # shadow only, no white fill
    ordinary = replace(state, rendered_words=state.rendered_words[:1])
    assert support.crop(top).tobytes() == renderer.render(ordinary).crop(top).tobytes()


def test_small_words_keep_a_readable_minimum_in_both_orientations():
    def small_of(video, text):
        template = resolve_production_template(explicit_template='milo').template
        style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
        style = apply_caption_style_preset(style, template.preset)
        style, layout = apply_template_execution_settings(style, layout, template, video)
        plan = adapt_template_plans(analyze_captions([Caption(words(text))]), template,
                                    style=style, layout=layout, video_info=video)[0]
        return plan
    text = "either mum or dad would be at the"   # reference small size .45em
    portrait = small_of(VideoInfo(720, 1280, 30, 8.), text)
    landscape = small_of(VideoInfo(1886, 1060, 30, 8.), text)
    # The reference .45em top line keeps .7em in both orientations (revision 3).
    assert portrait.resolved_word_styles[0].scale == landscape.resolved_word_styles[0].scale == .7
    assert 'anchor-word:min-small' in portrait.prominence_reasons
    assert landscape.resolved_word_styles[-1].scale == portrait.resolved_word_styles[-1].scale
    small_rows = [r for r in landscape.resolved_lines if r.alignment == 'justify']
    assert len(small_rows) >= 2 and landscape.resolved_lines[-1].indices == (7,)


def test_entrance_padding_and_face_side_evidence_helpers():
    from types import SimpleNamespace as NS
    from magic_hour_subtitles._3_creative.style.anchor_word_treatments import (
        entrance_padding, _breathing_points, _face_side_epochs, _single_confident_face, anchor_poor_contrast)
    import numpy as np
    video = VideoInfo(1886, 1060, 30, 8.)
    _template, style, _layout, plans = fixture(video)
    first = plans[0]
    left, top, right, bottom = entrance_padding(first, style, True)
    assert right == round(1.5 * style.font_size * first.resolved_word_styles[-1].scale + .4999)
    assert left > 0 and top == bottom == 0
    assert entrance_padding(first, style, False)[:3] == (0, 0, 0)
    assert _breathing_points(plans)[0]
    reasons = ['initial-face-side', 'stable-face-side', 'scene-cut', 'stable-face-side:fixed-composition-fallback']
    assert _face_side_epochs([NS(change_reason=r) for r in reasons]) == [[0, 1], [2, 3]]
    face = NS(confidence=.9)
    frames = [NS(timestamp=0., face_directions=[face]), NS(timestamp=.5, face_directions=[face, face])]
    assert _single_confident_face(frames, 0., .4) and not _single_confident_face(frames, 0., 1.)
    grey = [NS(timestamp=0., gray_map=np.full((90, 160), 128, np.uint8))]
    dark = [NS(timestamp=0., gray_map=np.full((90, 160), 10, np.uint8))]
    box = NS(x=100, y=100, width=400, height=200)
    assert anchor_poor_contrast(first, box, style, video, grey, 0., 1.) == 1.
    assert anchor_poor_contrast(first, box, style, video, dark, 0., 1.) == 0.


def test_difference_anchor_is_never_replaced_by_adaptive_support():
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    video = VideoInfo(1920, 1080, 30, 8.)
    template, style, _layout, plans = fixture(video)
    policy = resolve_visual_style_plan(video, style, caption_style_preset=template.preset,
                                       preset_source='template').contrast_policy
    # The anchor keeps the difference filter on every frame: no solid-fill
    # fallback, and no adaptive shadow, edge or backing that switches per word.
    assert not (policy.allow_shadow_strengthening or policy.allow_edge_strengthening or policy.allow_backing)
    assert all(any(r.blend_mode == 'difference' for r in p.resolved_word_styles)
               for p in plans if 'anchor-word:resolved' in p.prominence_reasons)
