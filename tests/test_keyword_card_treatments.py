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


def person_in_centre(width=160, height=90):
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[5:, 60:100] = 255
    return mask


class CardHeadTests(unittest.TestCase):
    def test_opening_word_or_short_lead_pair_as_veed(self):
        # Heads read off VEED's export of the Smriti interview.
        cases = {("clearly,", "you", "wanted"): "clearly,", ("and", "you're", "winning."): "and you're",
                 ("I'm", "sure", "that"): "i'm sure", ("of", "course,", "those"): "of course,",
                 ("things", "have", "not"): "things", ("who?", "a", "mentor?"): "who?",
                 ("a", "lot", "and"): "a lot", ("mentor",): "mentor", ("those", "things"): "those",
                 # Weak function words never stand alone on the card.
                 ("have", "not", "changed."): "have not", ("because", "you", "must"): "because you"}
        for texts, expected in cases.items():
            count = cards.card_head(list(texts))
            self.assertEqual(" ".join(texts[:count]).lower(), expected, texts)

    def test_every_block_with_words_gets_a_card_for_its_whole_display(self):
        plans = [plan(["clearly,", "you", "wanted"]), plan(["and", "you're", "winning."], start=1.7)]
        states = [line(["clearly,", "you", "wanted"], 0., 1.6), line(["and", "you're", "winning."], 1.7, 3.0)]
        chosen = cards.choose_cards(plans, states)
        self.assertEqual([(c.text, c.start, c.end) for c in chosen],
                         [("clearly,", 0., 1.6), ("and you're", 1.7, 3.0)])

    def test_subtitle_sentence_case(self):
        words = [Word(t, i, i + .5) for i, t in enumerate(["i'm", "sure.", "so", "i", "think"])]
        self.assertEqual([w.text for w in cards.sentence_case_words(words)], ["I'm", "sure.", "So", "I", "think"])


class CardSplitTests(unittest.TestCase):
    def setUp(self):
        self.style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        self.plans = [plan(["clearly,", "you", "wanted", "to", "win"], start=.5)]
        self.states = [line(["clearly,", "you", "wanted", "to", "win"], .5, 2.0)]

    def test_head_leaves_the_subtitle_line_centred_on_the_frame(self):
        moved = [replace(self.states[0], rendered_words=[replace(w, x=w.x - 200) for w in self.states[0].rendered_words])]
        states, _, _ = cards.plan_keyword_cards(moved, self.plans, VIDEO, [], self.style)
        subtitle = [w for w in states[-1].rendered_words if w.resolved_color != cards.TEXT_COLOR]
        self.assertEqual([w.text for w in subtitle], ["you", "wanted", "to", "win"])
        from magic_hour_subtitles._3_creative.typography.typography import measure_word
        left = subtitle[0].x - measure_word(self.style, subtitle[0].text, subtitle[0].font_role, subtitle[0].scale).width / 2
        right = subtitle[-1].x + measure_word(self.style, subtitle[-1].text, subtitle[-1].font_role, subtitle[-1].scale).width / 2
        self.assertAlmostEqual((left + right) / 2, VIDEO.width / 2, delta=1)

    def test_subtitle_line_keeps_one_baseline_and_size_whatever_the_layout_chose(self):
        # Placement moved and shrank the second block and gave it a backing; VEED's line never moves.
        plans = [plan(["clearly,", "you", "wanted"]), plan(["and", "you're", "winning."], start=1.7)]
        states = [line(["clearly,", "you", "wanted"], 0., 1.6),
                  replace(line(["and", "you're", "winning."], 1.7, 3.0, x=500), visual_style=replace(
                      self.style, backplate_enabled=True), rendered_words=[
                      replace(w, y=420, scale=.9) for w in line(["and", "you're", "winning."], 1.7, 3.0, x=500).rendered_words])]
        result, _, _ = cards.plan_keyword_cards(states, plans, VIDEO, [], self.style)
        subtitle = [(w.y, w.scale) for s in result for w in s.rendered_words if w.resolved_color != cards.TEXT_COLOR]
        self.assertEqual(set(subtitle), {(round(cards.SUBTITLE_BASELINE_RATIO * VIDEO.height), 1.)})
        self.assertTrue(all(s.visual_style is None for s in result
                            if any(w.resolved_color != cards.TEXT_COLOR for w in s.rendered_words)))

    def test_subtitle_line_is_shown_whole_from_the_phrase_start(self):
        texts = ["clearly,", "you", "wanted", "to", "win"]
        progressive = [line(texts[:n], .5 + (n - 1) * .3, .5 + n * .3) for n in range(1, 6)]
        progressive[-1] = replace(progressive[-1], end=2.0)
        states, _, _ = cards.plan_keyword_cards(progressive, self.plans, VIDEO, [], self.style)
        for state in states:
            subtitle = [w.text for w in state.rendered_words if w.resolved_color != cards.TEXT_COLOR]
            self.assertEqual(subtitle, texts[1:], state.start)

    def test_ghost_text_then_right_to_left_wipe_then_whole_card(self):
        states, compositor, records = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style)
        self.assertEqual(records[0]["text"], "clearly,")
        card_states = [s for s in states if any(w.resolved_color == cards.TEXT_COLOR for w in s.rendered_words)]
        self.assertAlmostEqual(card_states[0].start, .5)
        self.assertAlmostEqual(card_states[-1].end, 2.0)
        lime = [next((d for d in s.decoration_lines if d.color == cards.CARD_COLOR), None) for s in card_states]
        # Ghost: the card text alone until the wipe starts.
        self.assertIsNone(lime[0])
        self.assertAlmostEqual(card_states[1].start, .5 + cards.WIPE_DELAY_SECONDS)
        wipe = [d for d in lime if d is not None]
        widths = [d.x2 - d.x1 for d in wipe]
        x0, _, x1, _ = cards.fit_card("clearly,", VIDEO).card
        self.assertEqual(widths, sorted(widths))
        self.assertEqual((wipe[-1].x1, wipe[-1].x2), (x0, x1))
        self.assertGreaterEqual(wipe[0].x2, x1)
        self.assertEqual(len(wipe) - 1, round(cards.WIPE_SECONDS * VIDEO.fps) - 1)
        # VEED's first visible wipe frame shows 44% of the card.
        self.assertAlmostEqual(widths[0] / (x1 - x0), .4375, delta=.02)

    def test_card_is_drawn_behind_a_continuous_person_mask(self):
        analyses = [frame(t, person_in_centre()) for t in np.arange(0., 2.51, .25)]
        states, compositor, records = cards.plan_keyword_cards(self.states, self.plans, VIDEO, analyses, self.style)
        self.assertEqual(records[0]["mode"], "BEHIND_SUBJECT")
        self.assertTrue(compositor["behind_subject"])
        self.assertEqual(compositor["person_matte_backend"], "sam2")
        block = compositor["headline_blocks"][0]
        for (start, behind), (_, card) in zip(block["states"], block["card_states"]):
            state = next(s for s in states if s.start == start)
            self.assertEqual(behind, card)
            self.assertEqual(state.rendered_words[card[0]].text, "clearly,")

    def test_without_person_evidence_the_card_is_drawn_in_front(self):
        _, compositor, records = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style)
        self.assertEqual(records[0]["mode"], "FOREGROUND")
        self.assertFalse(compositor["behind_subject"])
        self.assertEqual(compositor["headline_blocks"][0]["states"][0][1], ())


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
        index = next(i for i, w in enumerate(state.rendered_words) if w.resolved_color == cards.TEXT_COLOR)
        head, front = SubtitleRenderer(VIDEO, style).render_headline_layers(state, (index,), (index,))
        x0, y0, x1, y1 = records[0]["card"]
        card = np.asarray(head)[y0:y1, x0:x1, :3].reshape(-1, 3).astype(float)
        # Only lime, the near-black text and their antialiased blends: no shadow halo.
        lime, ink = np.array([0x95, 0xFE, 0x1A]), np.array([0x16, 0x16, 0x16])
        share = (card - ink) @ (lime - ink) / ((lime - ink) @ (lime - ink))
        residual = np.abs(card - (ink + np.outer(np.clip(share, 0, 1), lime - ink))).max(axis=1)
        self.assertLess(residual.max(), 6)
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
