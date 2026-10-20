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
    assert style.font_size == round(1280 * .05) and style.font_color == '#FFFFFF'
    assert style.shadow_alpha == 230 and not style.white_glow_enabled and not style.black_glow_enabled
    assert style.outline_width == 0 and not style.backplate_enabled and style.remove_trailing_punctuation
    assert template.clause_char_limits == (0, 24) and template.hold_gap_seconds == 1.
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
    assert portrait.font_size == round(1920 * .05) and landscape.font_size == round(1080 * .067)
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
        assert roles[-1].uppercase and roles[-1].blend_mode == 'difference' and roles[-1].scale >= 2.
        assert all(r.blend_mode is None and r.scale == roles[0].scale for r in roles[:-1])
        rows = first.resolved_lines
        assert [r.alignment for r in rows] == ['center', 'center'] and rows[-1].indices == (3,)
        assert all(r.reveal_at_block_start and r.line_box_em for r in rows)
        engine = LayoutEngine(video, style, layout)
        snapshot = dict(engine._resolved_plan_engine(first)._position_dynamic_caption(first))
        big = snapshot[3]
        assert big.text == 'SECONDS' and big.resolved_blend_mode == 'difference'
        assert all(snapshot[i].y < big.y for i in range(3))  # small words above the anchor
        # A filler-only block keeps the plain centred row (no anchor).
        plain = [p for p in plans if ' '.join(w.text for w in p.caption.words).startswith('Go to')]
        assert plain and 'anchor-word:plain' in plain[0].prominence_reasons


def test_entrance_is_a_short_fade_at_breathing_points_and_ordinary_blocks():
    plan = resolve_motion_preset('milo_entrance')
    assert validate_keyframe_motion_plan(plan) == [] and onset_readability_errors(plan) == []
    assert KeyframeMotionPlan.from_dict(plan.to_dict()) == plan
    words_ = tuple(RenderedWord(t, 100 * i, 50) for i, t in enumerate(('a', 'b', 'C')))
    for breathing in (False, True):
        caption = AnimatedCaption(words_, (1., 1., 1.), (0, 0, 1), 1., 3., 40, breathing_point=breathing)
        for i in range(3):
            onset = evaluate_word_channels(plan, caption, i, 1.)
            assert onset['dx_em'] == onset['dy_em'] == 0
            assert onset['opacity'] == .65
            assert evaluate_word_channels(plan, caption, i, 1.15)['opacity'] == 1.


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
    assert portrait.resolved_word_styles[0].scale == landscape.resolved_word_styles[0].scale == 1.
    assert 'anchor-word:min-small' in portrait.prominence_reasons
    anchor = next(i for i, r in enumerate(landscape.resolved_word_styles) if r.uppercase)
    assert landscape.caption.words[anchor].text in ("mum", "dad")
    assert landscape.resolved_word_styles[anchor].scale >= portrait.resolved_word_styles[anchor].scale >= 2.
    small_rows = [r for r in landscape.resolved_lines if r.indices != (anchor,)]
    assert len(small_rows) >= 2 and any(r.indices == (anchor,) for r in landscape.resolved_lines)


def test_entrance_padding_and_face_side_evidence_helpers():
    from types import SimpleNamespace as NS
    from magic_hour_subtitles._3_creative.style.anchor_word_treatments import (
        entrance_padding, _breathing_points, _face_side_epochs, _single_confident_face)
    import numpy as np
    video = VideoInfo(1886, 1060, 30, 8.)
    _template, style, _layout, plans = fixture(video)
    first = plans[0]
    left, top, right, bottom = entrance_padding(first, style, True)
    assert left == top == right == bottom == 0
    assert entrance_padding(first, style, False)[:3] == (0, 0, 0)
    assert _breathing_points(plans)[0]
    reasons = ['initial-face-side', 'stable-face-side', 'scene-cut', 'stable-face-side:fixed-composition-fallback']
    assert _face_side_epochs([NS(change_reason=r) for r in reasons]) == [[0, 1], [2, 3]]
    face = NS(confidence=.9)
    frames = [NS(timestamp=0., face_directions=[face]), NS(timestamp=.5, face_directions=[face, face])]
    assert _single_confident_face(frames, 0., .4) and not _single_confident_face(frames, 0., 1.)


def test_only_the_anchor_is_difference_blended_and_support_stays_solid():
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    video = VideoInfo(1920, 1080, 30, 8.)
    template, style, _layout, plans = fixture(video)
    policy = resolve_visual_style_plan(video, style, caption_style_preset=template.preset,
                                       preset_source='template').contrast_policy
    # Stable authored support on every frame: no adaptive strengthening.
    assert not (policy.allow_shadow_strengthening or policy.allow_edge_strengthening or policy.allow_backing)
    for p in plans:
        if 'anchor-word:resolved' in p.prominence_reasons:
            anchor = next(r for r in p.resolved_word_styles if r.uppercase)
            assert anchor.blend_mode == 'difference'
            assert all(r.blend_mode is None and r.color == style.font_color
                       for r in p.resolved_word_styles if r is not anchor)


def test_face_side_fit_shrinks_only_the_anchor():
    from magic_hour_subtitles._3_creative.style.anchor_word_treatments import (
        ANCHOR_MIN_SUPPORT_RATIO, LANDSCAPE_FACE_SIDE_SCALES, compile_anchor_word_treatments)
    video = VideoInfo(1920, 1080, 30, 8.)
    template, style, layout, plans = fixture(video)
    first = plans[0]
    full = first.resolved_word_styles
    for factor in LANDSCAPE_FACE_SIDE_SCALES[1:]:
        fitted = compile_anchor_word_treatments([first], template, style=style, layout=layout,
                                                video_info=video, anchor_factor=factor)[0]
        *support, anchor = fitted.resolved_word_styles
        assert [r.scale for r in support] == [r.scale for r in full[:-1]]
        assert anchor.scale < full[-1].scale
        assert anchor.scale >= ANCHOR_MIN_SUPPORT_RATIO * support[0].scale - 1e-9
        assert f'anchor-word:anchor-scale:{factor:g}' in fitted.prominence_reasons


def test_portrait_containment_preserves_support_floor_and_giant_anchor():
    from magic_hour_subtitles._4_layout.layout import approve_execution_geometry
    video=VideoInfo(720,1280,30,8.)
    template,style,layout,_=fixture(video)
    plans=adapt_template_plans(analyze_captions([Caption(words('Tons of great ports'))]),template,
        style=style,layout=layout,video_info=video)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    states=engine.build_dynamic_states(plans)
    states,_=approve_execution_geometry(states,plans,video,style,layout)
    drawn=[w for state in states for w in state.rendered_words if w.text]
    assert min(w.scale*style.font_size for w in drawn)>=video.height*.045
    assert max(w.scale for w in drawn)>=2.


def test_anchor_is_the_meaningful_word_and_reading_order_is_kept():
    video = VideoInfo(1920, 1080, 30, 8.)
    template, style, layout, _ = fixture(video)
    plan = adapt_template_plans(analyze_captions([Caption(words("you still want ambition to win"))]),
                                template, style=style, layout=layout, video_info=video)[0]
    texts = [w.text for w in plan.caption.words]
    anchor = next(i for i, r in enumerate(plan.resolved_word_styles) if r.uppercase)
    assert texts[anchor] == "ambition"
    rows = [r.indices for r in plan.resolved_lines]
    assert [i for row in rows for i in row] == list(range(len(texts)))
    assert (anchor,) in rows and rows[-1] != (anchor,)
    snapshot = dict(LayoutEngine(video, style, layout)._resolved_plan_engine(plan)._position_dynamic_caption(plan))
    assert all(snapshot[i].y < snapshot[anchor].y for i in range(anchor))
    assert all(snapshot[i].y > snapshot[anchor].y for i in range(anchor + 1, len(texts)))
    # Contractions never become the anchor, with either apostrophe.
    for text in ("probably you're more", "probably you’re more"):
        weak = adapt_template_plans(analyze_captions([Caption(words(text))]),
                                    template, style=style, layout=layout, video_info=video)[0]
        assert not any(r.uppercase and w.text.lower().startswith("you")
                       for w, r in zip(weak.caption.words, weak.resolved_word_styles))
    # Filler-only blocks never get a giant word.
    filler = adapt_template_plans(analyze_captions([Caption(words("and that was it"))]),
                                  template, style=style, layout=layout, video_info=video)[0]
    assert 'anchor-word:plain' in filler.prominence_reasons


def test_difference_anchor_falls_back_to_solid_only_where_the_inversion_does_not_read():
    from magic_hour_subtitles.core.models import FrameAnalysis
    from magic_hour_subtitles._3_creative.style.readability import resolve_difference_blend_readability
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    video = VideoInfo(1920, 1080, 30, 4.)
    template, style, _layout, _ = fixture(video)
    policy = resolve_visual_style_plan(video, style, caption_style_preset=template.preset,
                                       preset_source='template').contrast_policy
    anchor = RenderedWord('SECONDS', 960, 600, resolved_blend_mode='difference', asr_start=.5)
    support = RenderedWord('first', 960, 400, asr_start=.2)
    states = [SubtitleState([support, anchor], .2, 1.8), SubtitleState([support, anchor], 2.2, 3.8)]
    boxes = [[(900, 360, 1020, 410), (700, 500, 1220, 640)]] * 2

    def frames(level):
        gray = np.full((90, 160), level, dtype=np.uint8)
        empty = np.zeros((90, 160), np.uint8)
        return [FrameAnalysis(t, int(t * 30), 160, 90, empty, empty, empty, gray_map=gray)
                for t in (.25, 1., 1.5, 2.3, 3., 3.5)]

    dark, _ = resolve_difference_blend_readability(states, style, video, frames(15), boxes, policy, [0, 1])
    assert all(s.rendered_words[1].resolved_blend_mode == 'difference' for s in dark)
    grey, records = resolve_difference_blend_readability(states, style, video, frames(128), boxes, policy, [0, 1])
    assert all(s.rendered_words[1].resolved_blend_mode == 'normal' for s in grey)
    assert all(s.rendered_words[0].resolved_blend_mode is None for s in grey)
    assert {r['treatment'] for r in records} == {'solid'}


def test_plain_blocks_are_not_small_print():
    from magic_hour_subtitles._3_creative.style.anchor_word_treatments import PLAIN_BLOCK_EM
    video = VideoInfo(1920, 1080, 30, 8.)
    template, style, layout, _ = fixture(video)
    plan = adapt_template_plans(analyze_captions([Caption(words("and that was it"))]),
                                template, style=style, layout=layout, video_info=video)[0]
    assert 'anchor-word:plain' in plan.prominence_reasons
    assert all(r.scale == PLAIN_BLOCK_EM for r in plan.resolved_word_styles)
    long_plan = adapt_template_plans(analyze_captions([Caption(words("and so it was that he did it then " * 2))]),
                                     template, style=style, layout=layout, video_info=video)[0]
    width, _ = LayoutEngine(video, style, layout, composition_policy=template.composition).measure_dynamic_caption(long_plan)
    assert width <= video.width
