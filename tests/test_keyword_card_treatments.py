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
PORTRAIT = VideoInfo(720, 1280, 30.0, 4.0)
LIME = cards.LIME_CARD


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


def card_texts(states):
    texts = []
    for s in states:
        text = " ".join(w.text for w in s.rendered_words if w.resolved_color == LIME.text_color)
        if text and (not texts or texts[-1] != text):
            texts.append(text)
    return texts


class CardSequenceTests(unittest.TestCase):
    def test_opening_word_or_short_lead_pair_as_veed(self):
        # Heads read off VEED's exports of the Smriti and solo podcast clips.
        cases = {("clearly,", "you", "wanted"): "clearly,", ("and", "you're", "winning."): "and you're",
                 ("I'm", "sure", "that"): "i'm sure", ("of", "course,", "those"): "of course,",
                 ("things", "have", "not"): "things", ("you", "know"): "you know",
                 ("a", "lot", "and"): "a lot", ("mentor",): "mentor", ("to", "me,"): "to me,",
                 ("have", "not", "changed."): "have not", ("because", "you", "must"): "because you"}
        for texts, expected in cases.items():
            count = cards.card_head(list(texts))
            self.assertEqual(" ".join(texts[:count]).lower(), expected, texts)

    def test_every_word_goes_on_a_card_one_card_at_a_time(self):
        plans = [plan(["clearly,", "you", "wanted", "to", "win"], start=.5)]
        states = [line(["clearly,", "you", "wanted", "to", "win"], .5, 2.6)]
        chosen = cards.choose_cards(plans, states, LIME)
        self.assertEqual([c.text for c in chosen], ["clearly,", "you wanted", "to win"])
        self.assertEqual(chosen[0].start, .5)
        self.assertEqual(chosen[-1].end, 2.6)
        # Back to back: each card holds until the next card's first word.
        for a, b in zip(chosen, chosen[1:]):
            self.assertEqual(a.end, b.start)
        self.assertAlmostEqual(chosen[2].start, plans[0].caption.words[3].start)


class OnePlaceTests(unittest.TestCase):
    def setUp(self):
        self.style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        self.plans = [plan(["clearly,", "you", "wanted"]), plan(["and", "you're", "winning."], start=1.7)]
        self.states = [line(["clearly,", "you", "wanted"], 0., 1.6), line(["and", "you're", "winning."], 1.7, 3.0)]

    def test_no_subtitle_line_layer_exists(self):
        states, _, _ = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style, LIME)
        for state in states:
            self.assertTrue(all(w.resolved_color == LIME.text_color for w in state.rendered_words), state.start)
            self.assertLessEqual(len(state.decoration_lines), 1)
        self.assertEqual(card_texts(states), ["clearly,", "you wanted", "and you're", "winning."])

    def test_ghost_text_then_right_to_left_wipe_then_whole_card(self):
        states, _, records = cards.plan_keyword_cards(self.states[:1], self.plans[:1], VIDEO, [], self.style, LIME)
        first = [s for s in states if s.start < records[0]["end"] - 1e-6 and s.rendered_words]
        lime = [next((d for d in s.decoration_lines if d.color == LIME.card_color), None) for s in first]
        # Ghost: the card text alone until the wipe starts.
        self.assertIsNone(lime[0])
        self.assertAlmostEqual(first[1].start, LIME.motion.delay_seconds)
        wipe = [d for d in lime if d is not None]
        widths = [d.x2 - d.x1 for d in wipe]
        x0, _, x1, _ = records[0]["card"]
        self.assertEqual(widths, sorted(widths))
        self.assertEqual((wipe[-1].x1, wipe[-1].x2), (x0, x1))
        # VEED's first visible wipe frame shows 44% of the card.
        self.assertAlmostEqual(widths[0] / (x1 - x0), .4375, delta=.02)

    def test_card_is_drawn_behind_a_continuous_person_mask(self):
        analyses = [frame(t, person_in_centre()) for t in np.arange(0., 3.01, .25)]
        _, compositor, records = cards.plan_keyword_cards(self.states, self.plans, VIDEO, analyses,
                                                          self.style, LIME)
        self.assertTrue(all(r["mode"] == "BEHIND_SUBJECT" for r in records))
        self.assertEqual(compositor["person_matte_backend"], "sam2")
        for block in compositor["headline_blocks"]:
            for (_, behind), (_, card) in zip(block["states"], block["card_states"]):
                self.assertEqual(behind, card)

    def test_without_person_evidence_the_card_is_drawn_in_front(self):
        _, compositor, records = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style, LIME)
        self.assertEqual(records[0]["mode"], "FOREGROUND")
        self.assertFalse(compositor["behind_subject"])
        self.assertEqual(compositor["headline_blocks"][0]["states"][0][1], ())


class CardGeometryTests(unittest.TestCase):
    def test_text_spans_the_card_width_and_never_exceeds_the_caps(self):
        for video in (VIDEO, PORTRAIT):
            portrait = video is PORTRAIT
            cap = LIME.layout.portrait_max_height_ratio if portrait else LIME.layout.max_height_ratio
            for text in ("i", "india", "clearly,", "extraordinarily"):
                x0, y0, x1, y1 = cards.fit_card(text, video, LIME).card
                self.assertLessEqual(x1 - x0, round(video.width * LIME.layout.max_width_ratio) + 1, text)
                self.assertLessEqual(y1 - y0, round(video.height * cap) + 1, text)
                self.assertAlmostEqual((x0 + x1) / 2, video.width / 2, delta=1)

    def test_cards_scale_about_veeds_fixed_point_in_each_orientation(self):
        for video, anchor in ((VIDEO, LIME.layout.anchor_ratio), (PORTRAIT, LIME.layout.portrait_anchor_ratio)):
            for text in ("india", "of course,"):
                _, y0, _, y1 = cards.fit_card(text, video, LIME).card
                self.assertAlmostEqual(y0 + .2 * (y1 - y0), video.height * anchor, delta=1)
        _, y0, _, _ = cards.fit_card("hi", VIDEO, LIME).card
        self.assertAlmostEqual(y0 / VIDEO.height, .111, delta=.005)

    def test_card_hugs_the_ink_with_veeds_tight_letter_spacing(self):
        # VEED's portrait cards, 556 px wide: "connotation." 74 px tall, "have you" 120 px.
        # Inter is a little narrower than VEED's face, so at equal width it runs ~10% taller.
        heights = {}
        for text, veed_height in (("connotation.", 74), ("have you", 120)):
            _, y0, _, y1 = cards.fit_card(text, PORTRAIT, LIME).card
            heights[text] = y1 - y0
            self.assertAlmostEqual(y1 - y0, veed_height, delta=veed_height * .15, msg=text)
        self.assertAlmostEqual(heights["have you"] / heights["connotation."], 120 / 74, delta=.08)
        # Letters tighten more than the word gap.
        geometry = cards.fit_card("have you", PORTRAIT, LIME)
        (_, have), (_, you) = geometry.words
        self.assertGreater(you - have, geometry.font_px * 1.8)
        loose = replace(LIME, tracking_em=0.)
        self.assertGreater(cards.fit_card("connotation.", PORTRAIT, LIME).font_px,
                           cards.fit_card("connotation.", PORTRAIT, loose).font_px)

    def test_portrait_matches_veeds_solo_podcast_card(self):
        # VEED's "connotation." card: 82-637 px wide, about 16-18% down a 720x1280 frame.
        x0, y0, x1, y1 = cards.fit_card("connotation.", PORTRAIT, LIME).card
        self.assertAlmostEqual((x1 - x0) / PORTRAIT.width, (637 - 82) / 720, delta=.03)
        self.assertTrue(.15 < y0 / PORTRAIT.height < .2)

    def test_layout_is_deterministic(self):
        for video in (VIDEO, PORTRAIT):
            self.assertEqual(cards.fit_card("you know", video, LIME), cards.fit_card("you know", video, LIME))


class SwappableStyleTests(unittest.TestCase):
    def setUp(self):
        self.style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        self.plans = [plan(["clearly,", "you"])]
        self.states = [line(["clearly,", "you"], 0., 1.6)]

    def test_font_colours_and_matte_come_from_the_spec(self):
        other = replace(LIME, font_key="library_inter_static_inter_28pt_regular", text_color="#FFFFFF",
                        card_color="#FF0055", matte_backend="yolo", lower_case=False)
        states, compositor, _ = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style, other)
        words = [w for s in states for w in s.rendered_words]
        self.assertTrue(words and all(w.resolved_color == "#FFFFFF" for w in words))
        self.assertTrue(all(w.resolved_font_path.endswith("Inter_28pt-Regular.ttf") for w in words))
        self.assertIn("#FF0055", {d.color for s in states for d in s.decoration_lines})
        self.assertEqual(compositor["person_matte_backend"], "yolo")

    def test_cut_motion_shows_the_whole_card_at_once(self):
        cut = replace(LIME, motion=replace(LIME.motion, kind="cut"))
        states, _, records = cards.plan_keyword_cards(self.states, self.plans, VIDEO, [], self.style, cut)
        first = next(s for s in states if s.rendered_words)
        rect = next(d for d in first.decoration_lines if d.color == cut.card_color)
        x0, _, x1, _ = records[0]["card"]
        self.assertEqual((first.start, rect.x1, rect.x2), (0., x0, x1))

    def test_geometry_comes_from_the_spec(self):
        narrow = replace(LIME, layout=replace(LIME.layout, max_width_ratio=.4))
        x0, _, x1, _ = cards.fit_card("connotation.", VIDEO, narrow).card
        self.assertLessEqual(x1 - x0, round(VIDEO.width * .4) + 1)


class CardRenderTests(unittest.TestCase):
    def test_card_words_render_flat_on_the_card_layer(self):
        style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
        style = apply_caption_style_preset(style, TEMPLATE_CATALOG["lime_card"].preset)
        out, _, records = cards.plan_keyword_cards([line(["mentor"], 0., 1.)], [plan(["mentor"])], VIDEO, [],
                                                   style, LIME)
        state = out[-1]
        index = next(i for i, w in enumerate(state.rendered_words) if w.resolved_color == LIME.text_color)
        head, front = SubtitleRenderer(VIDEO, style).render_headline_layers(state, (index,), (index,))
        x0, y0, x1, y1 = records[0]["card"]
        card = np.asarray(head)[y0:y1, x0:x1, :3].reshape(-1, 3).astype(float)
        # Only lime, the near-black text and their antialiased blends: no shadow halo.
        lime, ink = np.array([0x95, 0xFE, 0x1A]), np.array([0x16, 0x16, 0x16])
        share = (card - ink) @ (lime - ink) / ((lime - ink) @ (lime - ink))
        residual = np.abs(card - (ink + np.outer(np.clip(share, 0, 1), lime - ink))).max(axis=1)
        self.assertLess(residual.max(), 6)
        self.assertEqual(np.asarray(front)[..., 3].max(), 0)


class LimeCardRegistryTests(unittest.TestCase):
    def test_cli_only_experiment_configured_by_its_spec(self):
        self.assertIn("lime_card", TEMPLATE_CATALOG)
        self.assertNotIn("lime_card", MANUAL_TEMPLATE_IDS)
        self.assertIs(TEMPLATE_CATALOG["lime_card"].background_card, LIME)
        self.assertFalse(any(TEMPLATE_CATALOG[t].background_card for t in MANUAL_TEMPLATE_IDS))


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
