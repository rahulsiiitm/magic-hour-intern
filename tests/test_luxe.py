"""Luxe (real-estate promo): lock-ups over one big gradient word; talk words one at a time."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from magic_hour_subtitles._3_creative.style import keyword_card_treatments as cards
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_registry import (
    DRAFT_TEMPLATE_IDS, TEMPLATE_CATALOG, resolve_production_template)
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    LayoutConfig, RenderedWord, StyleConfig, SubtitleState, VideoInfo, Word)

PORTRAIT = VideoInfo(720, 1280, 30.0, 12.0)
LANDSCAPE = VideoInfo(1920, 1080, 30.0, 12.0)
SPEC = TEMPLATE_CATALOG["luxe"]
SENTENCE = "I put these two luxury properties under contract in just two weeks.".split()


def one_word_plans(texts, step=.3):
    return [SimpleNamespace(caption=SimpleNamespace(words=[Word(t, i * step, i * step + step - .05)],
                                                    start=i * step, end=i * step + step - .05))
            for i, t in enumerate(texts)]


def one_word_states(texts, step=.3):
    return [SubtitleState([RenderedWord(t, 360, 700)], i * step, i * step + step - .05)
            for i, t in enumerate(texts)]


def style_for(video=PORTRAIT):
    style, _ = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    return apply_caption_style_preset(style, SPEC.preset)


def plan(texts, video=PORTRAIT, step=.3):
    return cards.plan_keyword_cards(one_word_states(texts, step), one_word_plans(texts, step), video, [],
                                    style_for(video), cards.LUXE)


def test_is_a_draft_template_with_one_word_blocks():
    assert "luxe" in DRAFT_TEMPLATE_IDS
    assert resolve_production_template(explicit_template="luxe").template is SPEC
    assert SPEC.background_card is cards.LUXE and SPEC.max_block_words == 1


def test_a_number_joins_the_big_word_and_the_words_before_it_go_small():
    assert cards._lockup_split(SENTENCE, cards.LUXE_FUNCTION_WORDS) == (3, 2)  # "I put these" + "two luxury"
    assert cards._lockup_split("and here's exactly how".split(), cards.LUXE_FUNCTION_WORDS) == (2, 1)
    assert cards._lockup_split("over 5 million people".split(), cards.LUXE_FUNCTION_WORDS) == (1, 2)


def test_function_words_and_short_words_never_score():
    word = Word("under", 0., .5)
    assert cards.lockup_score(word, .2, cards.LUXE_FUNCTION_WORDS) == 0.
    assert cards.lockup_score(Word("the", 0., .5), .2, cards.LUXE_FUNCTION_WORDS) == 0.
    assert cards.lockup_score(Word("5", 0., .2), .2, cards.LUXE_FUNCTION_WORDS) == 2.
    assert cards.lockup_score(Word("photography,", 0., .2), .2, cards.LUXE_FUNCTION_WORDS) == 2.


def test_a_picked_phrase_becomes_one_lock_up_and_the_rest_stay_talk_words():
    states, compositor, records = plan(SENTENCE)
    # The second number phrase stacks under the first, as the reference's
    # "every single month" under "5 million".
    assert [(r["text"], r["lead"]) for r in records] == [("two luxury", "I put these"), ("two weeks.", "in just")]
    talk = [w.text for s in states for w in s.rendered_words if w.resolved_font_path is None]
    talk = [t for i, t in enumerate(talk) if i == 0 or talk[i - 1] != t]  # states split at card frames
    assert talk == ["properties", "under", "contract"]  # every other word, one at a time
    assert all(len([w for w in s.rendered_words if w.resolved_font_path is None]) <= 1 for s in states)
    # Followed by talk words, the lock-up holds over them in the head lane.
    assert records[0]["end"] >= one_word_plans(SENTENCE)[SENTENCE.index("contract")].caption.end
    assert compositor["headline_blocks"][0].get("layered_words")


def test_big_words_carry_the_gradient_and_small_words_stay_white():
    states, _, _ = plan(SENTENCE)
    words = [w for s in states for w in s.rendered_words if w.resolved_font_path is not None]
    big = [w for w in words if w.text == "luxury"]
    small = [w for w in words if w.text in ("I", "put", "these")]
    assert big and all(w.fill_gradient == cards.LUXE_GOLD for w in big)
    assert all(w.fill_gradient == cards.LUXE_WHITE for w in words if w.text == "weeks.")  # stacked: white
    assert small and all(w.fill_gradient is None and w.resolved_color == "#FFFFFF" for w in small)


def test_lock_ups_alternate_gold_and_magenta():
    texts = ("We sell beautiful homes. " * 1 + "Nobody expected incredible results. "
             + "Everyone wanted gorgeous kitchens.").split()
    _, _, records = plan(texts, step=.5)
    states, _, _ = plan(texts, step=.5)
    fills = []
    for state in states:
        for word in state.rendered_words:
            if word.fill_gradient is not None and word.fill_gradient not in fills:
                fills.append(word.fill_gradient)
    assert len(records) >= 2 and fills[:2] == [cards.LUXE_GOLD, cards.LUXE_MAGENTA]


def test_talk_words_without_a_face_sit_centred_on_the_fallback_line():
    states, _, _ = plan(SENTENCE)
    talk = [w for s in states for w in s.rendered_words if w.resolved_font_path is None]
    assert {w.x for w in talk} == {PORTRAIT.width // 2}
    assert {w.y for w in talk} == {round(cards.LUXE.lockup.talk.fallback_baseline_ratio * PORTRAIT.height)}


def test_talk_words_scale_with_the_face():
    style = style_for()
    state = SubtitleState([RenderedWord("content", 360, 700)], 0., 1.)
    small_face = [(0., (.30, .34))]
    big_face = [(0., (.30, .42))]
    talk = cards.LUXE.lockup.talk
    near = cards._place_talk_word(state, style, PORTRAIT, big_face, talk).rendered_words[0]
    far = cards._place_talk_word(state, style, PORTRAIT, small_face, talk).rendered_words[0]
    assert near.scale > far.scale
    assert near.y > .42 * PORTRAIT.height  # below the chin


def test_lock_ups_stay_inside_the_frame():
    for video in (PORTRAIT, LANDSCAPE):
        for text, lead, head in (("photography", ("professional",), False), ("luxury", ("comment",), True)):
            choice = cards.CardChoice(0, text, 0., 1., (0.,), tuple((t, 0.) for t in lead),
                                      enter_from="head" if head else "chest")
            for face in (None, (.02, .08), (.4, .5)):
                geometry = cards._lockup_geometry(choice, video, cards.LUXE, face)
                x0, y0, x1, y1 = geometry.card
                assert 0 <= x0 < x1 <= video.width and 0 <= y0 < y1 <= video.height
                assert x1 - x0 <= cards.LUXE.lockup.max_width_ratio * video.width + 2


def test_words_slide_in_from_the_left_settle_drift_and_smear_out_right():
    choice = cards.CardChoice(0, "buyers", 0., 2., (0.,), (("the right", 0.),), enter_from="chest")
    geometry = cards._lockup_geometry(choice, PORTRAIT, cards.LUXE, None)
    segments = cards._slide_frames(choice, geometry, 30., cards.LUXE, PORTRAIT)
    first = segments[0][3][0][1]
    settled = next(s[3][0][1] for s in segments if s[0] >= .5)
    last = segments[-1][3][0][1]
    assert first.dx < -.25 * PORTRAIT.width and first.motion_blur > 0 and first.blur > 0
    assert abs(settled.dx) < .02 * PORTRAIT.width and settled.blur < .5
    assert last.dx > .2 * PORTRAIT.width and last.motion_blur > 10


def test_gradient_fill_runs_gold_to_lemon_across_the_ink():
    renderer = SubtitleRenderer(PORTRAIT, style_for())
    word = RenderedWord("WWWWWW", 360, 640, resolved_color="#F8C609", resolved_font_path=cards.card_font_path(cards.LUXE),
                        fill_gradient=cards.LUXE_GOLD)
    layer, _ = renderer.render_headline_layers(SubtitleState([word], 0., 1.), (0,), card_indices=(0,),
                                               layered_cards=True)
    ink = np.asarray(layer)
    solid = ink[..., 3] == 255
    cols = np.flatnonzero(solid.any(axis=0))
    left = ink[:, cols[0]:cols[0] + 10][solid[:, cols[0]:cols[0] + 10]]
    right = ink[:, cols[-1] - 10:cols[-1]][solid[:, cols[-1] - 10:cols[-1]]]
    assert left[:, 1].mean() < 205 and right[:, 1].mean() > 245  # green rises: gold to lemon


def test_overrides_reach_talk_words_small_words_and_big_words():
    import pytest
    from magic_hour_subtitles._3_creative.style import caption_overrides as co
    from magic_hour_subtitles.core.models import CaptionOverrides
    assert co.supported_overrides(SPEC) == {"font", "highlight_font", "text_color", "highlight_color"}
    with pytest.raises(ValueError):
        co.check_overrides(SPEC, CaptionOverrides(border_color="#000000"))
    spec = co.apply_overrides(SPEC, CaptionOverrides(font="inter", highlight_font="montserrat",
                                                     text_color="#111111", highlight_color="#22AA22"))
    card = spec.background_card
    assert spec.preset.primary_font == card.lead_in.font_key == co.OVERRIDE_FONTS["inter"][1]
    assert card.font_key == co.OVERRIDE_FONTS["montserrat"][1] and card.lead_in.color == "#111111"
    assert card.lockup.fills == (((0., "#22AA22"), (1., "#22AA22")),)
    assert card.lockup.second_fill == cards.LUXE_WHITE
    states, _, _ = plan(SENTENCE)
    recoloured = co.recolor_states(states, style_for(), spec, CaptionOverrides(text_color="#111111"))
    talk = [w for s in recoloured for w in s.rendered_words if w.resolved_font_path is None]
    lockup = [w for s in recoloured for w in s.rendered_words if w.resolved_font_path is not None]
    assert talk and all(w.resolved_color == "#111111" for w in talk)
    assert all(w.resolved_color != "#111111" for w in lockup)  # the card's own colours


def test_a_close_up_keeps_lock_ups_in_front_of_the_person():
    """A close-up's head would hide a head-lane word: the chest lane instead."""
    def analyses(face_height):
        return [SimpleNamespace(timestamp=t / 10, scene_cut=t == 0,
                                face_directions=[SimpleNamespace(box=(.42, .16, .58, .16 + face_height),
                                                                 confidence=.9)]) for t in range(40)]
    texts, step = SENTENCE, .3
    for face, lane in ((.07, "head"), (.15, "chest")):
        choices = cards.pick_lockups(one_word_plans(texts, step), one_word_states(texts, step), cards.LUXE,
                                     analyses(face))
        assert choices[0].enter_from == lane
