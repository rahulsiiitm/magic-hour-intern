"""Letter-by-letter typing behind a moving bar (style.typing_reveal) and the Caret template."""

import numpy as np

from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_registry import FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._3_creative.style.typing_reveal import apply_typing_reveal
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.models import (CaptionStyleMode, LayoutConfig, RenderedWord, ResolvedDecorationLine,
                                              StyleConfig, SubtitleState, VideoInfo)

VIDEO = VideoInfo(720, 1280, 30., 3.)
SPEC = TEMPLATE_CATALOG["caret"]
TYPING = SPEC.typing_reveal


def style():
    base, _ = resolve_visual_config(VIDEO, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    return apply_caption_style_preset(base, "caret")


def word(text, x, start, end):
    return RenderedWord(text=text, x=x, y=1000, raw_start=start, raw_end=end, aligned_start=start, aligned_end=end,
                        asr_start=start, asr_end=end, visual_reveal_time=start)


def typed(end=2.):
    words = [word("just", 280, 0., .4), word("one.", 440, .5, 1.)]
    return apply_typing_reveal([SubtitleState(words, 0., end)], style(), TYPING, 30.)


def shown(state):
    """{word: letters visible}, counting a fading letter."""
    counts = {}
    for w in state.rendered_words:
        counts[w.text] = max(counts.get(w.text, 0), w.visible_characters or len(w.text))
    return counts


def test_letters_appear_in_order_and_the_line_finishes_whole():
    states = typed()
    totals = [sum(shown(s).values()) for s in states]
    assert totals == sorted(totals) and totals[0] == 1 and totals[-1] == 8
    assert all(w.visible_characters is None and w.opacity == 1. for w in states[-1].rendered_words)
    assert states[0].start == 0. and states[-1].end == 2.
    assert all(a.end == b.start for a, b in zip(states, states[1:]))


def test_newest_letter_fades_in_for_one_frame_with_no_bar_then_the_bar_arrives():
    states = typed()
    first = states[0]
    assert [w.opacity for w in first.rendered_words] == [TYPING.fade_opacity] and not first.decoration_lines
    assert first.end - first.start <= 1 / 30 + 1e-6
    assert states[1].decoration_lines and all(w.opacity == 1. for w in states[1].rendered_words)


def test_earlier_letters_stay_solid_while_a_new_one_fades():
    state = next(s for s in typed() if len(s.rendered_words) >= 2 and shown(s) == {"just": 3})
    assert sorted((w.visible_characters, w.opacity) for w in state.rendered_words) == [(2, 1.), (3, TYPING.fade_opacity)]


def test_bar_is_rounded_and_sits_behind_the_newest_letter():
    states = typed()
    bars = [s.decoration_lines[0] for s in states if s.decoration_lines]
    assert all(b.radius > 0 and b.color == TYPING.bar_color for b in bars)
    assert bars == sorted(bars, key=lambda b: b.x1) or [b.x1 for b in bars] == sorted(b.x1 for b in bars)
    px = style().font_size
    assert abs(bars[0].thickness - TYPING.bar_height_em * px) <= 1


def test_bar_leaves_a_few_frames_after_the_last_letter():
    states = typed()
    assert not states[-1].decoration_lines
    last_with_bar = max(s.end for s in states if s.decoration_lines)
    assert last_with_bar < 1.2


def test_words_alternate_weights_and_the_line_stays_centred():
    states = typed()
    words = states[-1].rendered_words
    bold = str(FONT_REGISTRY[TYPING.bold_font_key].path)
    assert words[0].resolved_font_path == style().font_path and words[1].resolved_font_path == bold
    assert abs((words[0].x + words[1].x) / 2 - 360) < 20


def test_rounded_bar_draws_corners_and_plain_lines_stay_square():
    st = style()
    def alpha(radius):
        line = ResolvedDecorationLine(100, 200, 500, 100, "#5E5E5E", radius=radius)
        return np.asarray(SubtitleRenderer(VIDEO, st).render(SubtitleState([], 0., 1., decoration_lines=(line,))))[..., 3]
    rounded, plain = alpha(30), alpha(0)
    assert rounded[452, 102] == 0 and plain[452, 102] == 255
    assert rounded[500, 150] == 255 and rounded.max() == 255
    shifted = ResolvedDecorationLine(100, 200, 500.5, 100, "#5E5E5E", radius=30)
    assert np.asarray(SubtitleRenderer(VIDEO, st).render(SubtitleState([], 0., 1., decoration_lines=(shifted,))))[..., 3].max() == 255


def test_caret_keeps_normal_sizes_and_uses_face_side_placement_like_the_others():
    normal, sara = TEMPLATE_CATALOG["normal-subtitle"], TEMPLATE_CATALOG["sara"]
    assert "caret" in FINAL_TEMPLATE_IDS
    assert (SPEC.font_height_ratio, SPEC.landscape_font_height_ratio) == (normal.font_height_ratio, normal.landscape_font_height_ratio)
    assert SPEC.face_side_placement and SPEC.portrait_person_rescue
    assert SPEC.face_side_gap_ratio == sara.face_side_gap_ratio
    # Without it the row fitter has no word styles and placement falls back to the bottom.
    assert SPEC.emphasis_threshold is not None
