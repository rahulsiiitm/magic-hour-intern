"""Tests for EDITORIAL_STYLE_DEFAULTS typography, hybrid fonts, and micro-animation."""

import unittest
from dataclasses import replace
from pathlib import Path
from PIL import ImageFont

from magic_hour_subtitles._3_creative.planning.caption_analysis import (
    analyze_captions,
    select_hero_emphasis_index,
)
from magic_hour_subtitles._4_layout.layout import (
    LayoutEngine,
    resolve_visual_config,
)
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    ExpressionType,
    FontRole,
    LayoutConfig,
    RenderedWord,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import (
    EDITORIAL_STYLE_DEFAULTS,
    get_bundled_font_path,
    get_word_font_role,
    resolve_editorial_style,
)


class StyleV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal_font_path = str(get_bundled_font_path("Montserrat/static/Montserrat-Bold.ttf"))
        cls.editorial_font_path = str(get_bundled_font_path("Allura/Allura-Regular.ttf"))
        cls.video = VideoInfo(width=1920, height=1080, fps=30.0, duration=10.0)
        cls.base_style = StyleConfig(
            font_path=cls.normal_font_path,
            editorial_font_path=cls.editorial_font_path,
            font_size=54,
            caption_style_mode=CaptionStyleMode.EDITORIAL,
        )
        cls.layout = LayoutConfig(mode="karaoke", margin_x=192, margin_y=54)

    def test_bundled_fonts_exist_and_load(self):
        """Ensure both Montserrat and Instrument Serif Italic exist and load via PIL."""
        self.assertTrue(Path(self.normal_font_path).is_file())
        self.assertTrue(Path(self.editorial_font_path).is_file())
        f1 = ImageFont.truetype(self.normal_font_path, 32)
        f2 = ImageFont.truetype(self.editorial_font_path, 32)
        self.assertIsNotNone(f1)
        self.assertIsNotNone(f2)

    def test_hero_emphasis_selection(self):
        """Verify strongest semantic candidate selection prioritizes semantic anchors."""
        words = [
            Word("I'd", 0.0, 0.2),
            Word("say", 0.2, 0.4),
            Word("sort", 0.4, 0.7),
            Word("of", 0.7, 0.8),
            Word("more", 0.8, 1.1),
        ]
        caption = Caption(words=words)
        ranked = [2, 4]  # 'sort', 'more'
        exprs = (
            ExpressionType.NONE,
            ExpressionType.NONE,
            ExpressionType.CONTENT_KEYWORD,
            ExpressionType.NONE,
            ExpressionType.NONE,
        )
        hero = select_hero_emphasis_index(caption, ranked, exprs)
        self.assertEqual(hero, 2)  # 'sort'

        # Contrast reveal should take precedence
        exprs_contrast = (
            ExpressionType.NONE,
            ExpressionType.NONE,
            ExpressionType.CONTENT_KEYWORD,
            ExpressionType.NONE,
            ExpressionType.CONTRAST_REVEAL,
        )
        hero2 = select_hero_emphasis_index(caption, ranked, exprs_contrast)
        self.assertEqual(hero2, 4)  # 'more' is contrast

    def test_font_role_assignment_and_limit(self):
        """Verify only the hero candidate receives EDITORIAL role in editorial mode."""
        words = [
            Word("Hello", 0.0, 0.3),
            Word("world", 0.3, 0.6),
            Word("again", 0.6, 1.0),
        ]
        plan = CaptionPlan(
            caption=Caption(words=words),
            tone=Tone.NEUTRAL,
            keyword_indices=(1,),
            style=CaptionStyle("#FFF", "#FFF", "#FFF"),
            hero_emphasis_index=1,
        )

        # Outside editorial mode, all words are NORMAL
        legacy_style = StyleConfig()
        self.assertEqual(get_word_font_role(plan, 0, legacy_style), FontRole.NORMAL)
        self.assertEqual(get_word_font_role(plan, 1, legacy_style), FontRole.NORMAL)
        self.assertEqual(get_word_font_role(plan, 2, legacy_style), FontRole.NORMAL)

        # In editorial mode, only word 1 is EDITORIAL
        v1_style = StyleConfig(caption_style_mode=CaptionStyleMode.EDITORIAL, editorial_word_limit=1)
        self.assertEqual(get_word_font_role(plan, 0, v1_style), FontRole.NORMAL)
        self.assertEqual(get_word_font_role(plan, 1, v1_style), FontRole.EDITORIAL)
        self.assertEqual(get_word_font_role(plan, 2, v1_style), FontRole.NORMAL)

        # When limit is 0, none are EDITORIAL
        zero_limit = StyleConfig(caption_style_mode=CaptionStyleMode.EDITORIAL, editorial_word_limit=0)
        self.assertEqual(get_word_font_role(plan, 1, zero_limit), FontRole.NORMAL)

    def test_hybrid_font_width_measurement_and_stable_wrapping(self):
        """Verify hybrid font slot width reserves space without reflow across states."""
        words = [
            Word("I'd", 0.0, 0.2),
            Word("say", 0.2, 0.4),
            Word("sort", 0.4, 0.7),
            Word("of", 0.7, 0.8),
            Word("more", 0.8, 1.2),
        ]
        plans = analyze_captions([Caption(words=words)])
        engine = LayoutEngine(self.video, self.base_style, self.layout)

        # Measure dynamic caption
        width, height = engine.measure_dynamic_caption(plans[0])
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)

        # Build dynamic states
        states = engine.build_dynamic_states(plans)
        self.assertGreater(len(states), 0)

        # Every state must preserve identical word slot X positions across all rendered words
        first_state = states[0]
        ref_x = [w.x for w in first_state.rendered_words]
        for state in states[1:]:
            curr_x = [w.x for w in state.rendered_words]
            self.assertEqual(curr_x, ref_x, "Word X positions shifted between active states!")

    def test_baseline_alignment_sanity(self):
        """Verify baseline alignment offset is applied to editorial words."""
        normal_font = ImageFont.truetype(self.normal_font_path, 54)
        editorial_font = ImageFont.truetype(self.editorial_font_path, 54)
        normal_asc, normal_desc = normal_font.getmetrics()
        ed_asc, ed_desc = editorial_font.getmetrics()
        expected_diff = normal_asc - ed_asc

        words = [Word("hello", 0.0, 0.5), Word("italic", 0.5, 1.0)]
        plan = CaptionPlan(
            caption=Caption(words=words),
            tone=Tone.NEUTRAL,
            keyword_indices=(1,),
            style=CaptionStyle("#FFF", "#FFF", "#FFF"),
            hero_emphasis_index=1,
        )
        engine = LayoutEngine(self.video, self.base_style, self.layout)
        positioned = engine._position_dynamic_caption(plan)

        w0 = positioned[0][1]
        w1 = positioned[1][1]
        self.assertEqual(w0.font_role, FontRole.NORMAL)
        self.assertEqual(w1.font_role, FontRole.EDITORIAL)
        # Difference in Y between w1 and w0 must equal the baseline difference
        self.assertEqual(w1.y - w0.y, expected_diff)

    def test_animation_micro_states_positive_duration_and_bounds(self):
        """Verify micro-states have strictly positive durations, proper ordering, and no boundary violations."""
        words = [
            Word("Short", 0.0, 0.05),     # < 0.09s -> 1 state
            Word("Medium", 0.05, 0.18),   # 0.13s -> 2 states
            Word("Longer", 0.18, 0.50),   # 0.32s -> 3 states
        ]
        plans = analyze_captions([Caption(words=words)])
        engine = LayoutEngine(self.video, self.base_style, self.layout)
        states = engine.build_dynamic_states(plans)

        prev_end = 0.0
        for i, s in enumerate(states):
            self.assertGreater(s.end, s.start, f"State {i} has non-positive duration: {s.start} -> {s.end}")
            self.assertGreaterEqual(s.start, prev_end - 1e-6, f"State {i} starts before previous ends")
            prev_end = s.end

        # Total duration must equal the last word end
        self.assertAlmostEqual(states[-1].end, 0.50, places=2)

    def test_resolve_editorial_style_responsive_properties(self):
        """Verify responsive outline and shadow scaling with caps."""
        # Landscape
        res_landscape = resolve_editorial_style(self.video, self.base_style)
        self.assertTrue(res_landscape.caption_style_mode is CaptionStyleMode.EDITORIAL)
        self.assertEqual(res_landscape.font_color, "#FFFFFF")
        self.assertIn(res_landscape.outline_width, (2, 3, 4))
        self.assertIn(res_landscape.shadow_offset, (2, 3, 4))

        # Portrait
        portrait_video = VideoInfo(width=1080, height=1920, fps=30.0, duration=10.0)
        res_portrait, _ = resolve_visual_config(
            portrait_video,
            self.base_style,
            self.layout,
        )
        self.assertTrue(res_portrait.caption_style_mode is CaptionStyleMode.EDITORIAL)
        self.assertLessEqual(res_portrait.font_size, int(round(1920 * 0.039)))

    def test_renderer_renders_editorial_image(self):
        """Verify SubtitleRenderer produces valid RGBA image with hybrid fonts."""
        words = [
            Word("I'd", 0.0, 0.2),
            Word("say", 0.2, 0.4),
            Word("sort", 0.4, 0.7),
        ]
        plans = analyze_captions([Caption(words=words)])
        engine = LayoutEngine(self.video, self.base_style, self.layout)
        states = engine.build_dynamic_states(plans)
        renderer = SubtitleRenderer(self.video, self.base_style)

        for state in states:
            img = renderer.render(state)
            self.assertEqual(img.size, (1920, 1080))
            self.assertEqual(img.mode, "RGBA")


if __name__ == "__main__":
    unittest.main()
