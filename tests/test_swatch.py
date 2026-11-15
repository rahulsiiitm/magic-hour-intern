"""Swatch: ransom-note cut-out letters (StyleConfig.cutout_letters) and its layout."""

import unittest
from dataclasses import replace

import numpy as np

from magic_hour_subtitles._3_creative.creative_plan_io import _execution_decode, _execution_encode
from magic_hour_subtitles._3_creative.style.caption_style_presets import (SWATCH_CUTOUTS, CaptionStylePresetName,
                                                                         apply_caption_style_preset)
from magic_hour_subtitles._3_creative.style.template_registry import FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._3_creative.typography.display_text import title_case_display_text
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.caption_composition import CaptionCompositionPolicy
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._4_layout.text_measurement import (measure_rendered_state_bounds,
                                                             measure_rendered_word_bounds)
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.models import (
    CutoutLetters,
    LayoutConfig,
    RenderedWord,
    ResolvedDecorationLine,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)
from magic_hour_subtitles.core.contracts import CaptionStyleMode

VIDEO = VideoInfo(1280, 720, 30., 2.)


def word(text, x, y, start, **kw):
    return RenderedWord(text=text, x=x, y=y, aligned_start=start, **kw)


def swatch_style():
    style, _ = resolve_visual_config(VIDEO, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    return apply_caption_style_preset(style, "swatch")


class CutoutLetterTests(unittest.TestCase):
    def setUp(self):
        self.style = swatch_style()

    def render(self, *words, style=None):
        state = SubtitleState(list(words), 0., 1.)
        return np.asarray(SubtitleRenderer(VIDEO, style or self.style).render(state)).astype(int)

    def test_each_letter_is_a_paper_scrap_from_the_magazine_palette(self):
        image = self.render(word("Clouds", 640, 360, 0.))
        solid = image[image[..., 3] == 255][:, :3]
        papers = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c, _ in SWATCH_CUTOUTS.papers]
        # Scraps carry grain, so match within a few levels.
        near = [any(np.abs(px - p).max() <= 25 for p in papers) for px in solid[::7]]
        self.assertGreater(np.mean(near), .5)

    def test_scraps_span_the_words_measured_box(self):
        w = word("Clouds", 640, 360, 0.)
        image = self.render(w)
        x1, _, x2, _ = measure_rendered_word_bounds(self.style, w)
        cols = np.flatnonzero((image[..., 3] > 200).any(axis=0))
        px = self.style.font_size
        self.assertAlmostEqual((cols[0] + cols[-1]) / 2, (x1 + x2) / 2, delta=.1 * px)
        self.assertAlmostEqual(cols[-1] - cols[0], x2 - x1 + .28 * px, delta=.35 * px)

    def test_a_word_looks_the_same_in_every_state_and_differs_by_onset(self):
        first, again = self.render(word("Clouds", 640, 360, 0.)), self.render(word("Clouds", 640, 360, 0.))
        self.assertTrue((first == again).all())
        self.assertFalse((first == self.render(word("Clouds", 640, 360, 1.))).all())

    def test_opacity_fades_the_whole_word(self):
        full = self.render(word("Hi", 640, 360, 0.))
        half = self.render(word("Hi", 640, 360, 0., opacity=.5))
        self.assertAlmostEqual(half[..., 3].max(), full[..., 3].max() * .5, delta=3)

    def test_ordinary_styles_draw_no_scraps(self):
        plain = self.render(word("Clouds", 640, 360, 0.), style=replace(self.style, cutout_letters=None))
        cut = self.render(word("Clouds", 640, 360, 0.))
        self.assertLess((plain[..., 3] > 0).sum(), (cut[..., 3] > 0).sum())

    def test_state_bounds_include_the_scraps(self):
        w = word("Clouds", 640, 360, 0.)
        cut = measure_rendered_state_bounds(self.style, SubtitleState([w], 0., 1.))
        plain = measure_rendered_state_bounds(replace(self.style, cutout_letters=None), SubtitleState([w], 0., 1.))
        self.assertLess(cut[0], plain[0])
        self.assertGreater(cut[3], plain[3])
        cols = np.flatnonzero((self.render(w)[..., 3] > 0).any(axis=0))
        self.assertLessEqual(cut[0], cols[0] + 2)
        self.assertGreaterEqual(cut[2], cols[-1] - 2)

    def test_every_looks_scraps_stay_inside_the_state_bounds(self):
        words = "I'd Say Sort Of More Than A Memory Photographer Comedian Always Home Kids".split()
        for name, look in TEMPLATE_CATALOG["swatch"].variants:
            style = replace(self.style, cutout_letters=look.preset.cutout_letters,
                            primary_tracking_em=look.preset.primary_tracking_em)
            for i, text in enumerate(words):
                w = word(text, 640, 360, float(i))
                x0, y0, x1, y1 = measure_rendered_state_bounds(style, SubtitleState([w], 0., 1.))
                alpha = self.render(w, style=style)[..., 3]
                rows, cols = np.flatnonzero((alpha > 8).any(axis=1)), np.flatnonzero((alpha > 8).any(axis=0))
                with self.subTest(look=name, word=text):
                    self.assertTrue(x0 <= cols[0] and cols[-1] <= x1 and y0 <= rows[0] and rows[-1] <= y1)

    def test_the_setting_survives_plan_serialization(self):
        self.assertEqual(_execution_decode(_execution_encode(self.style)).cutout_letters, SWATCH_CUTOUTS)

    def test_settings_need_fonts_and_papers(self):
        with self.assertRaises(ValueError):
            CutoutLetters(font_keys=(), papers=SWATCH_CUTOUTS.papers)


class ReplayTextureTests(unittest.TestCase):
    """Swatch revision 1 plans seal tape letters on grained tags; replay still draws them."""

    def test_tape_and_grain_only_vary_tone_inside_their_shapes(self):
        style = replace(swatch_style(), cutout_letters=None, glyph_tape=.9, decoration_grain=.12)
        tag = ResolvedDecorationLine(560, 720, 360, 90, "#DCA2A3")
        state = SubtitleState([word("Clouds", 640, 360, 0., resolved_color="#84442D")], 0., 1.,
                              decoration_lines=(tag,))

        def render(**changes):
            return np.asarray(SubtitleRenderer(VIDEO, replace(style, **changes)).render(state)).astype(int)
        textured, flat = render(), render(glyph_tape=0., decoration_grain=0.)
        self.assertFalse(((textured[..., 3] > 0) & (flat[..., 3] == 0)).any())
        self.assertTrue((render() == textured).all())
        self.assertGreater(np.abs(textured[..., :3] - flat[..., :3]).max(), 10)


class TitleCaseTests(unittest.TestCase):
    def test_first_letter_capitalized_and_inner_capitals_kept(self):
        self.assertEqual(title_case_display_text("clouds"), "Clouds")
        self.assertEqual(title_case_display_text("you're"), "You're")
        self.assertEqual(title_case_display_text("\"smile"), "\"Smile")
        self.assertEqual(title_case_display_text("iPhone"), "iPhone")
        self.assertEqual(title_case_display_text("386"), "386")


class SwatchVariantTests(unittest.TestCase):
    """The three looks Rahul kept (2026-11-11) under the one Swatch template."""

    def test_three_named_looks_with_magazine_the_default(self):
        spec = TEMPLATE_CATALOG["swatch"]
        self.assertEqual([name for name, _ in spec.variants], ["magazine", "chaotic", "swatch-colours"])
        self.assertIs(spec.variants[0][1].preset, spec.preset)
        looks = {name: look.preset.cutout_letters for name, look in spec.variants}
        self.assertEqual(len({(c.papers, c.tilt_deg) for c in looks.values()}), 3)
        self.assertGreater(looks["chaotic"].tilt_deg, looks["magazine"].tilt_deg)
        self.assertTrue(all(key in FONT_REGISTRY for c in looks.values() for key in c.font_keys))

    def test_a_selection_uses_its_variants_preset(self):
        from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
        default = resolve_production_template(explicit_template="swatch")
        chaotic = resolve_production_template(explicit_template="swatch", variant="chaotic")
        self.assertIs(default.template.preset, TEMPLATE_CATALOG["swatch"].preset)
        self.assertEqual(chaotic.variant, "chaotic")
        self.assertIs(chaotic.template.preset, dict(TEMPLATE_CATALOG["swatch"].variants)["chaotic"].preset)
        self.assertEqual(chaotic.template.version, default.template.version)

    def test_an_unknown_or_unsupported_variant_fails_naming_the_choices(self):
        from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
        from magic_hour_subtitles.core.models import PipelineConfig
        with self.assertRaisesRegex(ValueError, "magazine, chaotic, swatch-colours"):
            resolve_production_template(explicit_template="swatch", variant="neon")
        base = dict(input_video="in.mp4", output_video="out.mp4",
                    style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout=LayoutConfig())
        with self.assertRaisesRegex(ValueError, "has no variant"):
            PipelineConfig(**base, caption_style_preset="sara", template_variant="chaotic")
        with self.assertRaisesRegex(ValueError, "needs a template"):
            PipelineConfig(**base, template_variant="chaotic")
        self.assertEqual(PipelineConfig(**base, caption_style_preset="swatch",
                                        template_variant="swatch-colours").template_variant, "swatch-colours")


class SwatchTemplateTests(unittest.TestCase):
    def test_swatch_is_a_final_ransom_note_template(self):
        spec = TEMPLATE_CATALOG["swatch"]
        self.assertIn("swatch", FINAL_TEMPLATE_IDS)
        self.assertEqual(spec.version, 2)
        self.assertEqual(spec.preset.name, CaptionStylePresetName.SWATCH)
        self.assertIs(spec.preset.cutout_letters, SWATCH_CUTOUTS)
        self.assertEqual((spec.preset.glyph_tape, spec.preset.decoration_grain), (0., 0.))
        self.assertTrue(spec.preset.title_case and spec.preset.remove_trailing_punctuation)
        self.assertTrue(spec.composition.center_rows)
        self.assertIsNone(spec.background_card)
        self.assertGreater(spec.face_side_gap_ratio, TEMPLATE_CATALOG["sara"].face_side_gap_ratio)
        # Every magazine face is a bundled, registered font.
        self.assertTrue(all(key in FONT_REGISTRY for key in SWATCH_CUTOUTS.font_keys))
        self.assertGreaterEqual(len(SWATCH_CUTOUTS.font_keys), 10)

    def test_line_gap_multiplier_accepts_row_spacing(self):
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
