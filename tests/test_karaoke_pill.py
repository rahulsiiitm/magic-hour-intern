"""Karaoke pill (style.karaoke_pill) and the Spotlight template."""

from dataclasses import replace

from magic_hour_subtitles._3_creative.style.caption_overrides import apply_overrides
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.karaoke_pill import apply_karaoke_pill
from magic_hour_subtitles._3_creative.style.template_registry import FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles.core.models import (
    CaptionOverrides,
    LayoutConfig,
    RenderedWord,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)
from magic_hour_subtitles.core.contracts import CaptionStyleMode

VIDEO = VideoInfo(720, 1280, 30., 3.)
SPEC = TEMPLATE_CATALOG["spotlight"]
PILL = SPEC.karaoke_pill


def style():
    base, _ = resolve_visual_config(VIDEO, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    return apply_caption_style_preset(base, "spotlight")


def word(text, x, start, end):
    return RenderedWord(text=text, x=x, y=1000, raw_start=start, raw_end=end, aligned_start=start, aligned_end=end,
                        asr_start=start, asr_end=end, visual_reveal_time=start)


def karaoke():
    first, second = word("JUST", 280, .2, .4), word("ONE.", 440, .5, 1.)
    # The layout's progressive reveal: one word, then both.
    states = [SubtitleState([first], 0., .5), SubtitleState([first, second], .5, 2.)]
    return apply_karaoke_pill(states, style(), PILL)


def test_spotlight_is_the_twelfth_final_template():
    assert len(FINAL_TEMPLATE_IDS) == 12 and FINAL_TEMPLATE_IDS[-1] == "spotlight"
    assert SPEC.listed and SPEC.label == "Spotlight"


def test_whole_block_shows_from_its_start_and_states_are_contiguous():
    states = karaoke()
    assert all([w.text for w in s.rendered_words] == ["JUST", "ONE."] for s in states)
    assert states[0].start == 0. and states[-1].end == 2.
    assert all(a.end == b.start for a, b in zip(states, states[1:]))


def test_pill_follows_the_spoken_word():
    states = karaoke()
    active = [[w.text for w in s.rendered_words if w.is_current] for s in states]
    assert active == [[], ["JUST"], ["ONE."]]
    assert [len(s.decoration_lines) for s in states] == [0, 1, 1]
    just, one = states[1].decoration_lines[0], states[2].decoration_lines[0]
    assert just.x1 < 280 < just.x2 and one.x1 < 440 < one.x2
    assert just.color == one.color == PILL.color and just.radius > 0
    # Cap-height pills: the same height and centre for every word on a line.
    assert (just.y, just.thickness) == (one.y, one.thickness) and just.y < 1000


def test_spoken_word_takes_the_pill_text_colour():
    spoken = next(w for w in karaoke()[1].rendered_words if w.is_current)
    assert spoken.resolved_color == PILL.text_color


def test_highlight_colour_override_recolours_the_pill():
    spec = apply_overrides(SPEC, CaptionOverrides(highlight_color="#FF2D55"))
    assert spec.karaoke_pill.color == "#FF2D55"


def test_spotlight_sits_beside_the_face_with_a_classic_reading_line():
    from types import SimpleNamespace
    from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
    from magic_hour_subtitles.pipeline import _uses_face_side_placement
    selection = resolve_production_template(explicit_template="spotlight")
    assert SPEC.face_side_placement and SPEC.portrait_person_rescue and SPEC.reading_line_placement
    assert _uses_face_side_placement(selection, SimpleNamespace(face_side_policy="auto"))
    assert not _uses_face_side_placement(selection, SimpleNamespace(face_side_policy="classic"))


def test_text_colour_override_leaves_the_word_on_the_pill():
    from magic_hour_subtitles._3_creative.style.caption_overrides import recolor_states
    # Pipeline order: the user's colours on the layout's states, then the karaoke pass.
    first, second = word("JUST", 280, .2, .4), word("ONE.", 440, .5, 1.)
    layout = [SubtitleState([first], 0., .5), SubtitleState([first, replace(second, is_current=True)], .5, 2.)]
    recolored = recolor_states(layout, style(), SPEC, CaptionOverrides(text_color="#FFE14D"))
    states = apply_karaoke_pill(recolored, style(), PILL)
    assert {w.text: w.resolved_color for w in states[1].rendered_words} == {"JUST": PILL.text_color, "ONE.": "#FFE14D"}
    assert {w.text: w.resolved_color for w in states[2].rendered_words} == {"JUST": "#FFE14D", "ONE.": PILL.text_color}
