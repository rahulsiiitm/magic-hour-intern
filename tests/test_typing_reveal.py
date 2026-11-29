"""Letter-by-letter typing (style.typing_reveal) and the Caret template."""

import numpy as np

from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_registry import FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._3_creative.style.typing_reveal import apply_typing_reveal
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.models import (
    LayoutConfig,
    RenderedWord,
    ResolvedDecorationLine,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)
from magic_hour_subtitles.core.contracts import CaptionStyleMode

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


def test_newest_letter_fades_in_for_one_frame_then_stays_solid():
    states = typed()
    first = states[0]
    assert [w.opacity for w in first.rendered_words] == [TYPING.fade_opacity]
    assert first.end - first.start <= 1 / 30 + 1e-6
    assert all(w.opacity == 1. for w in states[1].rendered_words)


def test_no_bar_is_drawn_behind_the_letters():
    # Founder review 2026-11-11: the moving bar was too distracting.
    assert not any(s.decoration_lines for s in typed())


def test_earlier_letters_stay_solid_while_a_new_one_fades():
    state = next(s for s in typed() if len(s.rendered_words) >= 2 and shown(s) == {"just": 3})
    assert sorted((w.visible_characters, w.opacity) for w in state.rendered_words) == [(2, 1.), (3, TYPING.fade_opacity)]


def test_words_alternate_weights_and_the_line_stays_centred():
    states = typed()
    words = states[-1].rendered_words
    bold = str(FONT_REGISTRY[TYPING.bold_font_key].path)
    assert words[0].resolved_font_path == style().font_path and words[1].resolved_font_path == bold
    assert abs((words[0].x + words[1].x) / 2 - 360) < 20


def test_rounded_lines_draw_corners_and_plain_lines_stay_square():
    # Saved Caret plans from before 2026-11-11 seal a rounded bar; replay still draws it.
    st = style()
    def alpha(radius):
        line = ResolvedDecorationLine(100, 200, 500, 100, "#5E5E5E", radius=radius)
        return np.asarray(SubtitleRenderer(VIDEO, st).render(SubtitleState([], 0., 1., decoration_lines=(line,))))[..., 3]
    rounded, plain = alpha(30), alpha(0)
    assert rounded[452, 102] == 0 and plain[452, 102] == 255
    assert rounded[500, 150] == 255 and rounded.max() == 255
    shifted = ResolvedDecorationLine(100, 200, 500.5, 100, "#5E5E5E", radius=30)
    assert np.asarray(SubtitleRenderer(VIDEO, st).render(SubtitleState([], 0., 1., decoration_lines=(shifted,))))[..., 3].max() == 255


def test_caret_is_larger_than_normal_and_uses_face_side_placement_like_the_others():
    normal, sara = TEMPLATE_CATALOG["normal-subtitle"], TEMPLATE_CATALOG["sara"]
    assert "caret" in FINAL_TEMPLATE_IDS
    # Normal raised 1.25x in portrait and 1.5x in landscape (Rahul 2026-11-29).
    assert (SPEC.font_height_ratio, SPEC.landscape_font_height_ratio) == (
        normal.font_height_ratio * 1.25, normal.landscape_font_height_ratio * 1.5)
    assert SPEC.face_side_placement and SPEC.portrait_person_rescue
    assert SPEC.face_side_gap_ratio == sara.face_side_gap_ratio
    # Without it the row fitter has no word styles and placement falls back to the bottom.
    assert SPEC.emphasis_threshold is not None


def fast(end, spoken_end=.99):
    """A fast speaker: the last word is spoken right up to the block's end."""
    words = [word("so", 280, 0., .3), word("optimizing", 440, .4, spoken_end)]
    return apply_typing_reveal([SubtitleState(words, 0., end)], style(), TYPING, 30.)


def whole_from(states, length):
    return next(s.start for s in states
                if sum(shown(s).values()) == length and all(w.opacity == 1. for w in s.rendered_words))


def test_a_late_word_types_faster_so_the_finished_line_can_be_read():
    states = fast(end=1.)
    assert 1. - whole_from(states, 12) >= TYPING.finished_hold_seconds - 1 / 30
    # Block timing and word onsets are unchanged: nothing shows before it is spoken.
    assert states[0].start == 0. and states[-1].end == 1.
    assert next(s.start for s in states if "optimizing" in shown(s)) >= .4 - 1 / 60


def late(start):
    words = [word("so", 280, 0., .3), word("optimizing", 440, start, .99)]
    states = apply_typing_reveal([SubtitleState(words, 0., 29 / 30)], style(), TYPING, 30.)
    return states, [shown(s).get("optimizing", 0) for s in states]


def test_faster_typing_is_capped_at_a_few_letters_a_frame():
    _, counts = late(.8)
    assert counts[-1] == 10
    assert max(b - a for a, b in zip(counts, counts[1:])) <= TYPING.max_letters_per_frame


def test_the_last_frame_is_whole_and_solid_even_without_room_to_type():
    states, counts = late(.9)
    assert counts[-1] == 10 and states[-1].end == 29 / 30
    assert all(w.opacity == 1. and w.visible_characters is None for w in states[-1].rendered_words)


def test_a_word_with_time_to_spare_types_over_its_spoken_time():
    states = fast(end=2.)
    assert abs(whole_from(states, 12) - .99) < .05


def test_caret_never_draws_a_box_and_darkens_bright_captions_whole():
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    video = VideoInfo(1280, 720, 30., 3.)
    styled = apply_caption_style_preset(resolve_visual_config(
        video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())[0], "caret")
    policy = resolve_visual_style_plan(video, styled, caption_style_preset=SPEC.preset,
                                       preset_source="template").contrast_policy
    assert not policy.allow_backing
    assert SPEC.bright_backdrop_shadow and SPEC.block_readability
    assert not TEMPLATE_CATALOG["normal-subtitle"].preset.no_backing


def test_caret_baselines_do_not_depend_on_the_letters_in_a_row():
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._3_creative.style.balanced_row_treatments import compile_balanced_row_treatments
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from magic_hour_subtitles.core.models import Caption, Placement, Word
    video = VideoInfo(1280, 720, 30., 3.)
    layout = LayoutConfig(max_lines=2)
    styled, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout)
    styled = apply_caption_style_preset(styled, "caret")

    def baseline_and_height(text):
        words = [Word(w, i * .3, i * .3 + .25) for i, w in enumerate(text.split())]
        plans = analyze_captions([Caption(words)])
        plan = compile_balanced_row_treatments(plans, SPEC, style=styled, layout=layout, video_info=video)[0]
        engine = LayoutEngine(video, styled, layout, composition_policy=SPEC.composition)
        size = engine.measure_dynamic_caption(plan)
        placed = engine.position_caption_snapshot(plan, Placement("bottom-center", 400, 500, *size, "center"))
        return min(w.y for _, w in placed), size[1]

    # No tall letters, capitals, ascenders and descenders.
    results = [baseline_and_height(text) for text in ("on a mess", "All right", "going to", "NVIDIA GPUs.")]
    assert len(set(results)) == 1, results


def test_caret_accents_take_scene_colours_or_gold_and_never_character_colours():
    sara = TEMPLATE_CATALOG["sara"]
    assert SPEC.scene_accent and SPEC.scene_accent_variety and not SPEC.character_colors
    assert SPEC.emphasis_threshold == sara.emphasis_threshold
    # Sara's gold is the fallback; the accent word keeps Caret's size.
    assert (SPEC.preset.hero_color, SPEC.preset.hero_scale) == (sara.preset.hero_color, 1.)
    assert not TEMPLATE_CATALOG["normal-subtitle"].scene_accent
