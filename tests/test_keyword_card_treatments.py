from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from magic_hour_subtitles._2_speech.prominence import WordProminence
from magic_hour_subtitles._3_creative.style import keyword_card_treatments as cards
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_registry import MANUAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.models import (
    FrameAnalysis, LayoutConfig, RenderedWord, StyleConfig, SubtitleState, VideoInfo, Word)

VIDEO = VideoInfo(1280, 720, 30.0, 4.0)
SAFE = (64, 36, 1216, 684)


def plan(texts, start=0.0, step=.4):
    words = [Word(t, start + i * step, start + (i + 1) * step - .05) for i, t in enumerate(texts)]
    return SimpleNamespace(caption=SimpleNamespace(words=words, start=words[0].start, end=words[-1].end))


def score(index, text, value, selected=False):
    return WordProminence(index, text, value, 0., .5, 0., None, selected)


def frame(time, person):
    empty = np.zeros_like(person)
    return FrameAnalysis(time, round(time * 30), person.shape[1], person.shape[0], person, empty, empty,
                         foreground_map=person, person_confidence=.95, face_map=empty)


def person_in_centre(width=160, height=90):
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[5:, 60:100] = 255
    return mask


class KeywordCardTimingTests(unittest.TestCase):
    def test_card_starts_on_spoken_onset_and_leaves_with_its_phrase(self):
        plans = [plan(["those", "things", "matter"]), plan(["you", "still", "want", "it"], start=1.7)]
        prominence = [(score(1, "things", .4), score(2, "matter", .9, True)),
                      (score(2, "want", .8, True),)]
        states = [SubtitleState([], 0.0, 1.65), SubtitleState([], 1.7, 3.2)]
        chosen = cards.choose_card_words(plans, prominence, states)
        self.assertEqual([c.text for c in chosen], ["matter", "want"])
        self.assertAlmostEqual(chosen[0].start, plans[0].caption.words[2].start)
        self.assertAlmostEqual(chosen[0].end, 1.65)
        self.assertAlmostEqual(chosen[1].start, plans[1].caption.words[2].start)
        self.assertAlmostEqual(chosen[1].end, 3.2)

    def test_short_card_holds_its_minimum_but_never_overlaps_the_next(self):
        plans = [plan(["that", "matters"]), plan(["so", "much", "more"], start=.9)]
        prominence = [(score(1, "matters", .9, True),), (score(2, "more", .9, True),)]
        states = [SubtitleState([], 0.0, .85), SubtitleState([], .9, 2.5)]
        first, second = cards.choose_card_words(plans, prominence, states)
        self.assertAlmostEqual(first.end, min(first.start + cards.MIN_CARD_SECONDS, second.start))

    def test_short_lead_word_joins_the_keyword(self):
        chosen = cards.choose_card_words([plan(["of", "course,"])], [(score(1, "course,", .9, True),)],
                                         [SubtitleState([], 0.0, 1.0)])
        self.assertEqual(chosen[0].text, "of course")
        self.assertEqual(chosen[0].word_indices, (0, 1))


class KeywordCardWordTests(unittest.TestCase):
    def test_function_words_never_become_cards(self):
        plans = [plan(["i", "was", "very"]), plan(["love", "batting"], start=1.4)]
        prominence = [(score(2, "very", .9, True),), (score(0, "love", .4), score(1, "batting", .3))]
        chosen = cards.choose_card_words(plans, prominence, [SubtitleState([], 0., 1.3), SubtitleState([], 1.4, 2.4)])
        self.assertEqual([c.text for c in chosen], ["love"])

    def test_subtitle_sentence_case(self):
        words = [Word(t, i, i + .5) for i, t in enumerate(["i'm", "sure.", "so", "i", "think"])]
        self.assertEqual([w.text for w in cards.sentence_case_words(words)], ["I'm", "sure.", "So", "I", "think"])


class KeywordCardFitTests(unittest.TestCase):
    def test_padded_ink_stays_inside_card_and_card_inside_safe_area(self):
        for text in ("i", "probably", "of course"):
            geometry = cards.fit_card(text, VIDEO, SAFE)
            x0, y0, x1, y1 = geometry.card
            self.assertTrue(SAFE[0] <= x0 < x1 <= SAFE[2] and SAFE[1] <= y0 < y1 <= SAFE[3], text)
            box, letters = cards.letter_masks(text, geometry, VIDEO)
            ink = np.logical_or.reduce(letters)
            rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
            pad = geometry.font_px * .05
            self.assertGreater(cols[0], pad, text)
            self.assertLess(cols[-1], ink.shape[1] - pad, text)
            self.assertGreater(rows[0], 0, text)
            self.assertLess(rows[-1], ink.shape[0] - 1, text)

    def test_long_keyword_shrinks_to_fit(self):
        geometry = cards.fit_card("extraordinarily", VIDEO, SAFE)
        self.assertLess(geometry.font_px, VIDEO.height * cards.KEYWORD_HEIGHT_RATIO)
        self.assertLessEqual(geometry.card[2] - geometry.card[0], SAFE[2] - SAFE[0])


class KeywordCardOcclusionTests(unittest.TestCase):
    def setUp(self):
        self.style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        self.plans = [plan(["specific", "things"], start=.5)]
        self.prominence = [(score(0, "specific", .9, True),)]
        self.states = [SubtitleState([RenderedWord("specific", 640, 650)], .5, 1.6)]

    def test_card_moves_off_the_speaker_until_every_letter_is_legible(self):
        analyses = [frame(t, person_in_centre()) for t in np.arange(0., 2.01, .25)]
        states, compositor, records = cards.plan_keyword_cards(
            self.states, self.plans, self.prominence, VIDEO, analyses, SAFE, self.style)
        record = records[0]
        self.assertEqual(record["mode"], "BEHIND_SUBJECT")
        self.assertGreater(record["centered_letter_occluded_p90"], cards.MAX_OCCLUDED_GLYPH_SHARE)
        self.assertLessEqual(record["letter_occluded_p90"], cards.MAX_OCCLUDED_GLYPH_SHARE)
        block = compositor["headline_blocks"][0]
        self.assertTrue(compositor["behind_subject"])
        self.assertEqual(block["mode"], "BEHIND_SUBJECT")
        for (start, behind), (_, card) in zip(block["states"], block["card_states"]):
            state = next(s for s in states if s.start == start)
            self.assertEqual(behind, card)
            self.assertEqual(state.rendered_words[card[0]].text, "specific")
            self.assertEqual(state.decoration_lines[-1].color, cards.CARD_COLOR)

    def test_without_person_evidence_the_card_is_drawn_in_front(self):
        states, compositor, records = cards.plan_keyword_cards(
            self.states, self.plans, self.prominence, VIDEO, [], SAFE, self.style)
        self.assertEqual(records[0]["mode"], "FOREGROUND")
        self.assertFalse(compositor["behind_subject"])
        self.assertEqual(compositor["headline_blocks"][0]["states"][0][1], ())

    def test_states_split_at_card_boundaries_keep_subtitle_words(self):
        states, _, _ = cards.plan_keyword_cards(
            self.states, self.plans, self.prominence, VIDEO, [], SAFE, self.style)
        self.assertEqual([round(s.start, 3) for s in states], [.5])
        self.assertEqual([w.text for w in states[0].rendered_words], ["specific", "specific"])


class KeywordCardRenderTests(unittest.TestCase):
    def test_card_words_render_flat_on_the_card_layer(self):
        style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        style = apply_caption_style_preset(style, TEMPLATE_CATALOG["lime_card"].preset)
        choice = cards.CardChoice(0, (0,), "now", 0., 1., 0., 1.)
        geometry = cards.fit_card("now", VIDEO, SAFE)
        word, line = cards.card_layer(choice, geometry, style.font_size)
        subtitle = RenderedWord("now", 640, 650, raw_start=0., raw_end=1.)
        state = SubtitleState([subtitle, word], 0., 1., decoration_lines=(line,))
        head, front = SubtitleRenderer(VIDEO, style).render_headline_layers(state, (1,), (1,))
        x0, y0, x1, y1 = geometry.card
        card = np.asarray(head)[y0:y1, x0:x1, :3].reshape(-1, 3)
        colours = {tuple(c) for c in card}
        # Only lime, black and their antialiased blends: no grey shadow halo.
        lime = np.array([0xB6, 0xFF, 0x3A])
        mixes = card.astype(float) / np.maximum(lime, 1)
        self.assertTrue(np.all(np.ptp(mixes, axis=1) < .05), "card pixels must be lime-black blends")
        self.assertIn((0xB6, 0xFF, 0x3A), colours)
        self.assertEqual(np.asarray(front)[y0:y1, x0:x1, 3].max(), 0)
        self.assertGreater(np.asarray(front)[600:700, :, 3].max(), 0)


class LimeCardRegistryTests(unittest.TestCase):
    def test_cli_only_experiment(self):
        self.assertIn("lime_card", TEMPLATE_CATALOG)
        self.assertNotIn("lime_card", MANUAL_TEMPLATE_IDS)
        self.assertTrue(TEMPLATE_CATALOG["lime_card"].keyword_card_grammar)
        self.assertFalse(any(TEMPLATE_CATALOG[t].keyword_card_grammar for t in MANUAL_TEMPLATE_IDS))


if __name__ == "__main__":
    unittest.main()
