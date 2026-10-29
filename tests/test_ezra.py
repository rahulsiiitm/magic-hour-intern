"""Ezra (tscaps templates/ezra) identity, isolated-word grammar, motion and placement."""
from fractions import Fraction

from magic_hour_subtitles.core.models import LayoutConfig, Placement, RenderedWord, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks
from magic_hour_subtitles._3_creative.motion.keyframe_motion import (onset_readability_errors, resolve_motion_preset,
                                                    validate_keyframe_motion_plan)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.isolated_word_treatments import isolated_word_index
from magic_hour_subtitles._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from magic_hour_subtitles._3_creative.style.template_registry import (EXPERIMENTAL_TEMPLATE_IDS, LAUNCH_TEMPLATE_IDS,
                                                     resolve_production_template)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.keyframe_sampling import AnimatedCaption, _frame_words
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode

TEXT = "I'd say sort of more than a memory. It is just a feeling that we share"


def words(text=TEXT, step=.3):
    return [Word(t, .2 + i * step, .2 + i * step + .25) for i, t in enumerate(text.split())]


def fixture(video, text=TEXT):
    template = resolve_production_template(explicit_template='ezra').template
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    captions = chunk_clause_char_blocks(words(text), min_chars=6, max_chars=35, sentence_only=True)
    plans = adapt_template_plans(analyze_captions(captions), template, style=style, layout=layout,
                                 video_info=video)
    return template, style, layout, plans


def test_identity_fonts_and_reference_values():
    template, style, layout, _ = fixture(VideoInfo(720, 1280, 30, 8.))
    assert 'ezra' in EXPERIMENTAL_TEMPLATE_IDS and 'ezra' not in LAUNCH_TEMPLATE_IDS
    small, big = FONT_REGISTRY[template.preset.primary_font], FONT_REGISTRY[template.preset.hero_font]
    assert small.path.name == 'Fraunces_72pt-Bold.ttf' and big.path.name == 'Fraunces_72pt-Black.ttf'
    # 3.6cqh; 0 .03em .25em black shadow over a 0 0 .5em black haze at 21.25%.
    assert style.font_size == round(1280 * .056)
    assert style.shadow_alpha == 255 and style.black_glow_enabled and style.black_glow_alpha == 190
    assert not style.shadow_under_glow and not style.white_glow_enabled
    assert style.outline_width == 0 and not style.backplate_enabled
    assert template.clause_char_limits == (6, 35) and template.sentence_boundaries_only
    assert template.reading_line_anchor == ('top', .55) and template.reading_line_left == .06
    assert template.keyframe_motion == 'ezra_entrance' and template.frame_exact_export
    # Only the platform's left inset bounds a left-aligned block.
    assert layout.margin_x == 36


def test_sentence_boundaries_ignore_clause_punctuation():
    captions = chunk_clause_char_blocks(words("Well, yes. I think so, really"), min_chars=6, max_chars=35,
                                        sentence_only=True)
    assert [' '.join(w.text for w in c.words) for c in captions] == ['Well, yes.', 'I think so, really']


def test_isolated_word_follows_time_on_screen():
    texts, starts = ['sort', 'of', 'more', 'than', 'a', 'memory'], [0., .2, .4, .6, .8, 1.]
    assert isolated_word_index(texts, starts, 1.85) == 5          # last word on screen .85 s
    assert isolated_word_index(texts, starts, 1.7) == 3           # 'memory' .7 s: 'than' 1.1 s wins
    # No word reaches .8 s: the looser .6 s pass picks the latest that does.
    assert isolated_word_index(['so', 'of', 'more', 'than', 'a', 'memory'], [0, .2, 1.6, 1.65, 1.7, 1.75], 2.35) == 5
    assert isolated_word_index(['memory', 'a'], [0., .1], 5.) is None  # first word never qualifies


def test_rows_left_aligned_with_big_word_second():
    for video in (VideoInfo(720, 1280, 30, 8.), VideoInfo(1920, 1080, 30, 8.)):
        _template, style, layout, plans = fixture(video)
        # "memory." leaves too soon and the other 4+ letter words are filler
        # ("sort", "more", "than"): the block stays one plain line.
        assert [w.text for w in plans[0].caption.words] == "I'd say sort of more than a memory.".split()
        assert not plans[0].primary_span and all(r.scale == 1. for r in plans[0].resolved_word_styles)
        first = plans[1]
        rows = first.resolved_lines
        big = first.primary_span
        assert len(big) == 1 and (big[0],) in [r.indices for r in rows]
        assert all(r.alignment == 'left' and r.line_box_em for r in rows)
        roles = first.resolved_word_styles
        assert 1.2 <= roles[big[0]].scale <= 2.1 and all(r.scale == 1. for i, r in enumerate(roles) if i != big[0])
        engine = LayoutEngine(video, style, layout)
        planned = engine._resolved_plan_engine(first)
        width, height = planned.measure_dynamic_caption(first)
        placement = Placement('lower-center', 40, 300, width, height)
        snapshot = dict(planned._position_dynamic_caption(first, placement))
        def left(i):  # RenderedWord.x is the slot centre.
            return snapshot[i].x - planned._dynamic_slot_width(snapshot[i].text, first, i) / 2
        start, isolated = rows[0].indices[0], big[0]
        assert snapshot[isolated].y > snapshot[start].y
        # Rows share the segment's left edge; each word's .08em margin is its indent.
        margins = .08 * (roles[isolated].scale - 1) * style.font_size
        assert abs(left(isolated) - left(start) - margins) <= 2


def test_entrance_fades_without_travel_or_scale():
    plan = resolve_motion_preset('ezra_entrance')
    assert validate_keyframe_motion_plan(plan) == [] and onset_readability_errors(plan) == []
    rest = RenderedWord('word', 100, 50, is_current=True)
    caption = AnimatedCaption(words=(rest, rest), reveal_times=(0., 0.), line_of_word=(0, 1), start=0., end=2.,
                              font_size=40, primary_span=(1,), frame_width=720)
    rate = Fraction(30)
    onset = dict(_frame_words(plan, caption, 0, rate))
    assert onset[1].x == 100 and round(onset[1].opacity, 2) == .65
    assert onset[0].x == 100 and onset[0].scale == 1.
    settled = dict(_frame_words(plan, caption, 7, rate))
    assert settled[1].x == 100 and settled[0].scale == 1. and settled[0].opacity == 1.


def test_landscape_revision_two_size_and_face_side_fallback():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.isolated_word_treatments import plan_isolated_word_face_side
    from magic_hour_subtitles._3_creative.style.presets import resolve_platform_safe_area
    video = VideoInfo(1920, 1080, 30, 8.)
    template, style, layout, plans = fixture(video)
    assert template.landscape_face_side and style.font_size == round(1080 * .075)
    assert fixture(VideoInfo(720, 1280, 30, 8.))[1].font_size == round(1280 * .056)
    engine = LayoutEngine(video, style, layout)
    measure = lambda p: engine._resolved_plan_engine(p).measure_dynamic_caption(p)
    area = resolve_platform_safe_area(None, 1920, 1080)
    reading = PlacementPlanner(video, layout, production=True).plan_reading_line(
        plans, [], [measure(p) for p in plans], safe_area=area, anchor=template.reading_line_anchor,
        left=template.reading_line_left)
    out_plans, placements = plan_isolated_word_face_side(
        plans, template, style=style, layout=layout, video_info=video, analyses=[], occupancy_track=None,
        safe_area=area, reading_line=reading, measure=measure)
    # No face evidence: every block keeps the revision 1 bottom-left reading line.
    assert [p.placement for p in placements] == [p.placement for p in reading]
    assert all(p.prominence_reasons[-1] == 'ezra:reading-line:no-reliable-face' for p in out_plans)


def test_fade_has_no_frame_travel_on_either_side_of_face():
    from dataclasses import replace
    plan = resolve_motion_preset('ezra_entrance')
    rest = RenderedWord('word', 900, 50, is_current=True)
    caption = AnimatedCaption(words=(rest,), reveal_times=(0.,), line_of_word=(0,), start=0., end=2.,
                              font_size=40, primary_span=(0,), frame_width=1920)
    assert dict(_frame_words(plan, caption, 0, Fraction(30)))[0].x == 900
    mirrored = replace(caption, mirror_frame_travel=True)
    assert dict(_frame_words(plan, mirrored, 0, Fraction(30)))[0].x == 900


def test_isolated_word_is_never_filler():
    assert isolated_word_index(['so', 'of', 'more', 'than', 'a', 'memory'], [0, .2, .4, .6, .8, 1.], 3.,
                               eligible={5}) == 5
    assert isolated_word_index(['I', 'think', 'that', 'than'], [0, .2, .4, .6], 3., eligible={1}) == 1
    assert isolated_word_index(['and', 'that', 'was'], [0, .2, .4], 3., eligible=set()) is None
