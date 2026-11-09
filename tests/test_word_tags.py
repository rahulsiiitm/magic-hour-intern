"""Word tags (style.word_tags) and the Swatch template that uses them."""

import unittest
from dataclasses import replace

import numpy as np

from magic_hour_subtitles._3_creative.style.caption_style_presets import (CaptionStylePresetName,
                                                                         apply_caption_style_preset)
from magic_hour_subtitles._3_creative.style.template_registry import CLI_ONLY_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._3_creative.style.word_tags import SWATCH_TAGS, WordTagStyle, apply_word_tags
from magic_hour_subtitles._3_creative.typography.display_text import title_case_display_text
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.caption_composition import CaptionCompositionPolicy
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.models import (CaptionStyleMode, LayoutConfig, RenderedWord, StyleConfig,
                                              SubtitleState, VideoInfo)

FONT = str(FONT_REGISTRY["library_londrina_solid_londrinasolid_black"].path)
STYLE = StyleConfig(font_path=FONT, font_size=60)
A = (("#111111", "#AAAAAA"), ("#222222", "#BBBBBB"), ("#333333", "#CCCCCC"))
B = (("#444444", "#DDDDDD"), ("#555555", "#EEEEEE"))
TAGS = WordTagStyle(palettes=(A, B))


def word(text, x, y, start, **kw):
    return RenderedWord(text=text, x=x, y=y, aligned_start=start, **kw)


def growing(*words, start=0.):
    """The states of one block building up word by word."""
    return [SubtitleState(list(words[:n]), start + n, start + n + 1) for n in range(1, len(words) + 1)]


class WordTagTests(unittest.TestCase):
    def setUp(self):
        self.states = apply_word_tags(growing(word("When", 200, 300, 1.), word("There", 400, 300, 1.4),
                                              word("Are", 200, 400, 1.8)), STYLE, TAGS)

    def test_each_word_gets_one_tag_beneath_it_in_its_palette_text_colour(self):
        last = self.states[-1]
        self.assertEqual([w.resolved_color for w in last.rendered_words], ["#AAAAAA", "#BBBBBB", "#CCCCCC"])
        self.assertEqual([line.color for line in last.decoration_lines], ["#111111", "#222222", "#333333"])

    def test_a_word_keeps_its_colour_in_every_state(self):
        self.assertEqual({s.decoration_lines[0].color for s in self.states}, {"#111111"})
        self.assertEqual({s.rendered_words[0].resolved_color for s in self.states}, {"#AAAAAA"})

    def test_blocks_alternate_palettes_and_each_restarts_its_palette(self):
        first = growing(word("Smile", 100, 300, 1.), word("Though", 300, 300, 1.5))
        second = growing(word("Is", 100, 300, 3.), word("Aching", 300, 300, 3.5), start=3.)
        third = growing(word("When", 100, 300, 5.), start=5.)
        states = apply_word_tags(first + second + third, STYLE, TAGS)
        self.assertEqual([line.color for line in states[1].decoration_lines], ["#111111", "#222222"])
        self.assertEqual([line.color for line in states[3].decoration_lines], ["#444444", "#555555"])
        self.assertEqual([line.color for line in states[4].decoration_lines], ["#111111"])

    def test_the_tag_hugs_the_word_from_cap_height_down_past_its_descender(self):
        level = apply_word_tags([SubtitleState([word("Smile", 200, 300, 1.), word("Though", 400, 300, 2.)])],
                                STYLE, TAGS)[0]
        smile, though = level.decoration_lines
        for w, line in zip(level.rendered_words, level.decoration_lines):
            x1, y1, x2, y2 = measure_rendered_word_bounds(STYLE, w)
            self.assertLess(line.x1, x1)
            self.assertGreater(line.x2, x2)
            self.assertLessEqual(line.y - line.thickness / 2, y1)
            self.assertGreaterEqual(line.y + line.thickness / 2, y2)
        # Same top; the "g" makes Though's tag taller.
        self.assertAlmostEqual(smile.y - smile.thickness / 2, though.y - though.thickness / 2, delta=1)
        self.assertGreater(though.thickness, smile.thickness)

    def test_an_entering_word_brings_its_tag_in_with_it(self):
        state = apply_word_tags([SubtitleState([word("Hi", 100, 300, 0., opacity=.4)], 0., 1.)], STYLE, TAGS)[0]
        self.assertEqual(state.decoration_lines[0].opacity, .4)

    def test_an_empty_palette_is_rejected(self):
        for palettes in ((), (A, ())):
            with self.assertRaises(ValueError):
                WordTagStyle(palettes=palettes)


class TapeAndGrainTests(unittest.TestCase):
    """Swatch's reusable textures: masking-tape glyphs and grained decorations."""

    def setUp(self):
        self.video = VideoInfo(1280, 720, 30., 2.)
        style, _ = resolve_visual_config(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
                                         LayoutConfig())
        self.style = apply_caption_style_preset(style, "swatch")
        self.state = apply_word_tags([SubtitleState([word("Clouds", 640, 360, 0.)], 0., 1.)], self.style,
                                     SWATCH_TAGS)[0]

    def render(self, **changes):
        return np.asarray(SubtitleRenderer(self.video, replace(self.style, **changes)).render(self.state)).astype(int)

    def test_both_textures_only_vary_tone_inside_the_shapes_they_texture(self):
        textured, flat = self.render(), self.render(glyph_tape=0., decoration_grain=0.)
        # Nothing is drawn where neither the tag nor the word was.
        self.assertFalse(((textured[..., 3] > 0) & (flat[..., 3] == 0)).any())
        # Tag pixels only: straight cuts move the glyph outline a little.
        colours, counts = np.unique(flat[flat[..., 3] == 255][:, :3], axis=0, return_counts=True)
        inside = (flat[..., 3] == 255) & (flat[..., :3] == colours[counts.argmax()]).all(axis=-1)
        self.assertGreater(np.abs(textured[inside][:, :3] - flat[inside][:, :3]).max(), 10)
        self.assertLess(np.abs(textured[inside][:, :3] - flat[inside][:, :3]).mean(), 20)

    def test_tape_letters_keep_their_weight_with_straight_cut_outlines(self):
        import cv2
        video = VideoInfo(1280, 720, 30., 2.)
        plain = SubtitleState([word("Clouds", 640, 360, 0.)], 0., 1.)
        def ink(**changes):
            image = np.asarray(SubtitleRenderer(video, replace(self.style, decoration_grain=0., **changes)).render(plain))
            return (image[..., 3] > 127).astype(np.uint8)
        cut, clean = ink(), ink(glyph_tape=0.)
        self.assertAlmostEqual(cut.sum() / clean.sum(), .85, delta=.15)
        # A circle comes out as a polygon: far fewer straight sides than the curve needs.
        circle = np.zeros((200, 200), np.float32)
        cv2.circle(circle, (100, 100), 60, 1., -1)
        polygon = SubtitleRenderer(video, self.style)._cut_from_tape(circle)
        def sides(alpha):
            contours, _ = cv2.findContours((alpha > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            return len(cv2.approxPolyDP(contours[0], 1., True))
        self.assertLess(sides(polygon), .8 * sides(circle))

    def test_textures_are_fixed_to_the_frame(self):
        self.assertTrue((self.render() == self.render()).all())


class TitleCaseTests(unittest.TestCase):
    def test_first_letter_capitalized_and_inner_capitals_kept(self):
        self.assertEqual(title_case_display_text("clouds"), "Clouds")
        self.assertEqual(title_case_display_text("you're"), "You're")
        self.assertEqual(title_case_display_text("\"smile"), "\"Smile")
        self.assertEqual(title_case_display_text("iPhone"), "iPhone")
        self.assertEqual(title_case_display_text("386"), "386")


class SwatchTemplateTests(unittest.TestCase):
    def test_swatch_is_a_cli_only_tag_template_with_its_reference_style(self):
        spec = TEMPLATE_CATALOG["swatch"]
        self.assertIn("swatch", CLI_ONLY_TEMPLATE_IDS)
        self.assertIs(spec.word_tags, SWATCH_TAGS)
        self.assertEqual(spec.preset.name, CaptionStylePresetName.SWATCH)
        self.assertTrue(spec.preset.title_case and spec.preset.remove_trailing_punctuation)
        self.assertGreater(spec.preset.glyph_tape, 0)
        self.assertGreater(spec.preset.decoration_grain, 0)
        self.assertTrue(spec.composition.center_rows)
        self.assertIsNone(spec.background_card)
        self.assertGreater(spec.face_side_gap_ratio, TEMPLATE_CATALOG["sara"].face_side_gap_ratio)
        # Two alternating sets; neighbours within a block never repeat a colour.
        self.assertEqual(len(SWATCH_TAGS.palettes), 2)
        for palette in SWATCH_TAGS.palettes:
            self.assertEqual(len({tag for tag, _ in palette}), len(palette))

    def test_line_gap_multiplier_accepts_tag_row_spacing(self):
        self.assertEqual(CaptionCompositionPolicy(line_gap_multiplier=4.6).line_gap_multiplier, 4.6)
        with self.assertRaises(ValueError):
            CaptionCompositionPolicy(line_gap_multiplier=7.)


class CenterRowsTests(unittest.TestCase):
    def rows(self, center_rows):
        from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
        from magic_hour_subtitles._4_layout.layout import LayoutEngine
        from magic_hour_subtitles.core.models import Caption, Placement, PlacementPlan, Word
        video = VideoInfo(1280, 720, 30., 4.)
        style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
                                              LayoutConfig(max_lines=2))
        style = apply_caption_style_preset(style, "swatch")
        policy = CaptionCompositionPolicy(word_spacing_multiplier=3., center_rows=center_rows)
        plan = analyze_captions([Caption([Word(t, .4 + i * .5, .8 + i * .5)
                                          for i, t in enumerate("Smile even though your heart is aching".split())])])[0]
        engine = LayoutEngine(video, style, LayoutConfig(**{**layout.__dict__, "max_lines": 2}), policy)
        placed = PlacementPlan(plan, Placement("FACE_RIGHT", 700, 200, 500, 300))
        last = engine.build_dynamic_states([plan], [placed])[-1]
        rows = {}
        for w in last.rendered_words:
            b = measure_rendered_word_bounds(style, w)
            rows.setdefault(w.y, []).append(b)
        return [(min(b[0] for b in r), max(b[2] for b in r)) for _, r in sorted(rows.items())]

    def test_center_rows_centres_rows_that_face_side_placement_would_align(self):
        rows = self.rows(True)
        self.assertEqual(len(rows), 2)
        centres = [(a + b) / 2 for a, b in rows]
        self.assertAlmostEqual(centres[0], centres[1], delta=3)
        aligned = self.rows(False)
        self.assertNotAlmostEqual(*[(a + b) / 2 for a, b in aligned], delta=3)


if __name__ == "__main__":
    unittest.main()
