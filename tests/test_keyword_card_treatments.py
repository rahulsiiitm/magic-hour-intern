from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from magic_hour_subtitles._3_creative.style import keyword_card_treatments as cards
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_registry import MANUAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.models import (
    FrameAnalysis, LayoutConfig, RenderedWord, StyleConfig, SubtitleState, VideoInfo, Word)

VIDEO = VideoInfo(1280, 720, 30.0, 4.0)


def plan(texts, start=0.0, step=.4):
    words = [Word(t, start + i * step, start + (i + 1) * step - .05) for i, t in enumerate(texts)]
    return SimpleNamespace(caption=SimpleNamespace(words=words, start=words[0].start, end=words[-1].end))


def line(texts, start, end, x=640, gap=120):
    first = x - gap * (len(texts) - 1) / 2
    return SubtitleState([RenderedWord(t, round(first + i * gap), 650) for i, t in enumerate(texts)], start, end)


def frame(time, person):
    empty = np.zeros_like(person)
    return FrameAnalysis(time, round(time * 30), person.shape[1], person.shape[0], person, empty, empty,
                         foreground_map=person, person_confidence=.95, face_map=empty)


class CardChoiceTests(unittest.TestCase):
    def setUp(self):
        self.plans = [plan(["clearly,", "you"]),
                      plan(["and", "you're", "more", "ambitious", "now"], start=1.7)]
        self.states = [line(["clearly,", "you"], 0., 1.6),
                       line(["and", "you're", "more", "ambitious", "now"], 1.7, 3.0)]

    def test_only_short_whole_phrases_go_on_the_card(self):
        chosen = cards.choose_cards(self.plans, self.states)
        self.assertEqual([(c.text, c.start, c.end) for c in chosen], [("clearly, you", 0., 1.6)])

    def test_subtitle_sentence_case(self):
        words = [Word(t, i, i + .5) for i, t in enumerate(["i'm", "sure.", "so", "i", "think"])]
        self.assertEqual([w.text for w in cards.sentence_case_words(words)], ["I'm", "sure.", "So", "I", "think"])


def card_words(state):
    return [w.text for w in state.rendered_words if w.resolved_color == cards.TEXT_COLOR]


def line_words(state):
    return [w.text for w in state.rendered_words if w.resolved_color != cards.TEXT_COLOR]


class OnePlacePerFrameTests(unittest.TestCase):
    def setUp(self):
        self.style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        self.plans = [plan(["clearly,", "you"]),
                      plan(["and", "you're", "more", "ambitious", "now"], start=1.7)]
        self.states = [line(["clearly,", "you"], 0., 1.6),
                       line(["and", "you're", "more", "ambitious", "now"], 1.7, 3.0)]

    def test_no_frame_shows_the_card_and_the_subtitle_line_together(self):
        states, _, _ = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style)
        for state in states:
            self.assertFalse(card_words(state) and line_words(state), state.start)
        shown = {" ".join(card_words(s) or line_words(s)) for s in states if s.rendered_words}
        self.assertEqual(shown, {"clearly, you", "and you're more ambitious now"})

    def test_long_phrase_is_shown_whole_on_the_line(self):
        states, _, records = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style)
        self.assertEqual([r["text"] for r in records], ["clearly, you"])
        late = [s for s in states if s.start >= 1.7 and s.rendered_words]
        self.assertTrue(late)
        for state in late:
            self.assertEqual(line_words(state), ["and", "you're", "more", "ambitious", "now"])

    def test_subtitle_line_keeps_one_baseline_and_size_whatever_the_layout_chose(self):
        # Placement moved and shrank the block and gave it a backing; the line never moves.
        moved = replace(self.states[1], visual_style=replace(self.style, backplate_enabled=True), rendered_words=[
            replace(w, x=w.x - 200, y=420, scale=.9) for w in self.states[1].rendered_words])
        result, _, _ = cards.plan_keyword_cards([self.states[0], moved], self.plans, VIDEO, [], self.style)
        shown = [s for s in result if line_words(s)]
        self.assertEqual({(w.y, w.scale) for s in shown for w in s.rendered_words},
                         {(round(cards.SUBTITLE_BASELINE_RATIO * VIDEO.height), 1.)})
        self.assertTrue(all(s.visual_style is None for s in shown))
        from magic_hour_subtitles._3_creative.typography.typography import measure_word
        words = shown[0].rendered_words
        left = words[0].x - measure_word(self.style, words[0].text, words[0].font_role, words[0].scale).width / 2
        right = words[-1].x + measure_word(self.style, words[-1].text, words[-1].font_role, words[-1].scale).width / 2
        self.assertAlmostEqual((left + right) / 2, VIDEO.width / 2, delta=1)

    def test_line_is_shown_whole_from_the_phrase_start(self):
        texts = ["and", "you're", "more", "ambitious", "now"]
        progressive = [line(texts[:n], 1.7 + (n - 1) * .2, 1.7 + n * .2) for n in range(1, 6)]
        progressive[-1] = replace(progressive[-1], end=3.0)
        states, _, _ = cards.plan_keyword_cards(progressive, self.plans[1:], VIDEO, [], self.style)
        for state in states:
            self.assertEqual(line_words(state), texts, state.start)

    def test_ghost_text_then_right_to_left_wipe_then_whole_card(self):
        states, compositor, records = cards.plan_keyword_cards(self.states[:1], self.plans[:1], VIDEO, [],
                                                               self.style)
        card_states = [s for s in states if card_words(s)]
        self.assertAlmostEqual(card_states[0].start, 0.)
        self.assertAlmostEqual(card_states[-1].end, 1.6)
        self.assertEqual(card_words(card_states[-1]), ["clearly,", "you"])
        lime = [next((d for d in s.decoration_lines if d.color == cards.CARD_COLOR), None) for s in card_states]
        # Ghost: the card text alone until the wipe starts.
        self.assertIsNone(lime[0])
        self.assertAlmostEqual(card_states[1].start, cards.WIPE_DELAY_SECONDS)
        wipe = [d for d in lime if d is not None]
        widths = [d.x2 - d.x1 for d in wipe]
        x0, _, x1, _ = records[0]["card"]
        self.assertEqual(widths, sorted(widths))
        self.assertEqual((wipe[-1].x1, wipe[-1].x2), (x0, x1))
        self.assertGreaterEqual(wipe[0].x2, x1)
        self.assertEqual(len(wipe) - 1, round(cards.WIPE_SECONDS * VIDEO.fps) - 1)
        # VEED's first visible wipe frame shows 44% of the card.
        self.assertAlmostEqual(widths[0] / (x1 - x0), .4375, delta=.02)

    def test_card_words_are_spaced_as_one_line_of_the_card_text(self):
        geometry = cards.fit_card("clearly, you wanted", VIDEO)
        slots = cards.card_word_slots("clearly, you wanted", geometry)
        self.assertEqual([w for w, _ in slots], ["clearly,", "you", "wanted"])
        xs = [x for _, x in slots]
        self.assertEqual(xs, sorted(xs))
        x0, _, x1, _ = geometry.card
        self.assertTrue(x0 < xs[0] and xs[-1] < x1)

    def test_without_person_evidence_the_card_is_drawn_in_front(self):
        _, compositor, records = cards.plan_keyword_cards(self.states[:1], self.plans[:1], VIDEO, [], self.style)
        self.assertEqual(records[0]["mode"], "FOREGROUND")
        self.assertFalse(compositor["behind_subject"])
        self.assertEqual(compositor["headline_blocks"][0]["states"][0][1], ())


def letters_from(*shapes, size=(20, 10)):
    masks = []
    for x0, x1 in shapes:
        mask = np.zeros(size[::-1], bool)
        mask[2:8, x0:x1] = True
        masks.append(mask)
    return masks


class CoverageMeasureTests(unittest.TestCase):
    def test_covered_ink_share_and_mostly_hidden_letters(self):
        letters = letters_from((0, 4), (5, 9), (10, 14))
        person = np.zeros((10, 20), bool)
        person[:, 5:8] = True  # three quarters of the middle letter
        share, hidden = cards.word_coverage(letters, person)
        self.assertAlmostEqual(share, 3 / 12)
        self.assertEqual(hidden, 1)
        self.assertEqual(cards.word_coverage(letters, np.zeros((10, 20), bool)), (0., 0))

    def test_rule_allows_partly_covered_letters_but_not_a_hidden_one_or_too_much_ink(self):
        self.assertTrue(cards.word_readable(.2, 0))
        self.assertFalse(cards.word_readable(.2, 1))
        self.assertFalse(cards.word_readable(cards.WORD_MAX_COVERED_SHARE + .01, 0))

    def test_letter_masks_split_the_word_ink_by_letter(self):
        geometry = cards.fit_card("those", VIDEO)
        canvas = (round(VIDEO.width * cards.COVERAGE_SCALE), round(VIDEO.height * cards.COVERAGE_SCALE))
        (word, slot), = cards.card_word_slots("those", geometry)
        masks = cards.letter_masks(word, slot, geometry.baseline, geometry.font_px, canvas)
        self.assertEqual(len(masks), 5)
        self.assertTrue(all(m.any() for m in masks))
        self.assertFalse(any((a & b).any() for i, a in enumerate(masks) for b in masks[i + 1:]))
        centres = [np.flatnonzero(m.any(axis=0)).mean() for m in masks]
        self.assertEqual(centres, sorted(centres))
        # Punctuation is ink but not a letter that can be "hidden".
        self.assertEqual(len(cards.letter_masks("so,", slot, geometry.baseline, geometry.font_px, canvas)), 2)


def person_column(x0, x1, width=160, height=90, y0=0, y1=90):
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask


class ReadabilityRuleTests(unittest.TestCase):
    def setUp(self):
        self.style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        self.plans = [plan(["those", "big", "things"])]
        self.states = [line(["those", "big", "things"], 0., 2.)]

    def plan_with(self, person):
        analyses = [frame(t, person) for t in np.arange(0., 2.01, .25)]
        return cards.plan_keyword_cards(self.states, self.plans, VIDEO, analyses, self.style)

    def test_uncovered_card_stays_where_veed_puts_it(self):
        _, _, records = self.plan_with(person_column(0, 1, y0=89))
        self.assertEqual(records[0]["shift_px"], 0)
        self.assertFalse(any(w["in_front"] for w in records[0]["words"]))

    def test_card_moves_off_a_person_covering_only_its_row(self):
        x0, y0, x1, y1 = cards.fit_card("those big things", VIDEO).card
        rows = (round(y0 / VIDEO.height * 90), round(y1 / VIDEO.height * 90) + 1)
        _, compositor, records = self.plan_with(person_column(0, 160, y0=rows[0], y1=rows[1]))
        self.assertNotEqual(records[0]["shift_px"], 0)
        self.assertFalse(any(w["in_front"] for w in records[0]["words"]))
        self.assertTrue(all(cards.word_readable(w["covered_share"], w["hidden_letters"])
                            for w in records[0]["words"]))

    def test_word_hidden_wherever_the_card_goes_is_drawn_in_front(self):
        geometry = cards.fit_card("those big things", VIDEO)
        middle = dict(cards.card_word_slots("those big things", geometry))["big"]
        column = round(middle / VIDEO.width * 160)
        states, compositor, records = self.plan_with(person_column(column - 4, column + 4))
        self.assertEqual([w["text"] for w in records[0]["words"] if w["in_front"]], ["big"])
        block = compositor["headline_blocks"][0]
        for (start, behind), (_, card) in zip(block["states"], block["card_states"]):
            state = next(s for s in states if s.start == start)
            self.assertEqual([state.rendered_words[i].text for i in card], ["those", "big", "things"])
            self.assertEqual([state.rendered_words[i].text for i in behind], ["those", "things"])


class CardGeometryTests(unittest.TestCase):
    def test_text_spans_the_card_width_and_long_heads_never_exceed_it(self):
        for text in ("i", "india", "clearly,", "extraordinarily"):
            x0, y0, x1, y1 = cards.fit_card(text, VIDEO).card
            self.assertLessEqual(x1 - x0, round(VIDEO.width * cards.MAX_CARD_WIDTH_RATIO) + 1, text)
            self.assertLessEqual(y1 - y0, round(VIDEO.height * cards.MAX_CARD_HEIGHT_RATIO) + 1, text)
            self.assertAlmostEqual((x0 + x1) / 2, VIDEO.width / 2, delta=1)

    def test_cards_scale_about_veeds_fixed_point(self):
        for text in ("india", "of course,"):
            _, y0, _, y1 = cards.fit_card(text, VIDEO).card
            self.assertAlmostEqual(y0 + .2 * (y1 - y0), VIDEO.height * cards.CARD_ANCHOR_RATIO, delta=1)
        _, y0, _, y1 = cards.fit_card("india", VIDEO).card
        self.assertAlmostEqual(y0 / VIDEO.height, .111, delta=.005)


class CardRenderTests(unittest.TestCase):
    def test_card_words_render_flat_on_the_card_layer(self):
        style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        style = apply_caption_style_preset(style, TEMPLATE_CATALOG["lime_card"].preset)
        states = [line(["mentor", "made", "me"], 0., 1.)]
        out, _, records = cards.plan_keyword_cards(states, [plan(["mentor", "made", "me"])], VIDEO, [], style)
        state = out[-1]
        indices = tuple(i for i, w in enumerate(state.rendered_words) if w.resolved_color == cards.TEXT_COLOR)
        head, front = SubtitleRenderer(VIDEO, style).render_headline_layers(state, indices, indices)
        x0, y0, x1, y1 = records[0]["card"]
        card = np.asarray(head)[y0:y1, x0:x1, :3].reshape(-1, 3).astype(float)
        # Only lime, the near-black text and their antialiased blends: no shadow halo.
        lime, ink = np.array([0x95, 0xFE, 0x1A]), np.array([0x16, 0x16, 0x16])
        share = (card - ink) @ (lime - ink) / ((lime - ink) @ (lime - ink))
        residual = np.abs(card - (ink + np.outer(np.clip(share, 0, 1), lime - ink))).max(axis=1)
        self.assertLess(residual.max(), 6)
        # The whole phrase is on the card: nothing on the front layer.
        self.assertEqual(np.asarray(front)[..., 3].max(), 0)


class LimeCardRegistryTests(unittest.TestCase):
    def test_cli_only_experiment(self):
        self.assertIn("lime_card", TEMPLATE_CATALOG)
        self.assertNotIn("lime_card", MANUAL_TEMPLATE_IDS)
        self.assertTrue(TEMPLATE_CATALOG["lime_card"].keyword_card_grammar)
        self.assertFalse(any(TEMPLATE_CATALOG[t].keyword_card_grammar for t in MANUAL_TEMPLATE_IDS))


class TemplatePlacedGeometryTests(unittest.TestCase):
    def test_execution_gate_checks_but_never_refits_template_placed_blocks(self):
        from magic_hour_subtitles._4_layout.layout import approve_execution_geometry
        style, layout = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        plans = [plan(["clearly,", "you", "wanted"])]
        # Below the generic safe bottom (which would refit it), inside the frame.
        low = [replace(line(["clearly,", "you", "wanted"], 0., 1.6), rendered_words=[
            replace(w, y=690) for w in line(["clearly,", "you", "wanted"], 0., 1.6).rendered_words])]
        approved, records = approve_execution_geometry(low, plans, VIDEO, style, layout, placed_by_template=True)
        self.assertEqual(approved, low)
        self.assertEqual(records[0]["scale"], 1.)
        outside = [replace(low[0], rendered_words=[replace(w, y=760) for w in low[0].rendered_words])]
        with self.assertRaises(ValueError):
            approve_execution_geometry(outside, plans, VIDEO, style, layout, placed_by_template=True)


if __name__ == "__main__":
    unittest.main()
