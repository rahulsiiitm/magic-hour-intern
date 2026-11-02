from __future__ import annotations

import unittest
from dataclasses import replace

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.caption_composition import (
    CaptionComposition,
    CaptionCompositionPolicy,
    apply_composition_effects,
)
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import (
    Caption,
    FontRole,
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.typography.typography import measure_word
from magic_hour_subtitles.core.contracts import CaptionStyleMode


class CaptionCompositionTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(720, 1280, 30.0, 5.0)
        self.base_style, self.layout = resolve_visual_config(
            self.video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(position="bottom-center-safe", max_lines=2),
        )

    @staticmethod
    def plan(text="Make every moment count", hero_index=2):
        words = [
            Word(token, 0.4 + index * 0.55, 0.9 + index * 0.55)
            for index, token in enumerate(text.split())
        ]
        return replace(
            analyze_captions([Caption(words)])[0],
            dynamic_hero_index=hero_index,
        )

    def engine(self, preset, policy):
        style = apply_composition_effects(
            apply_caption_style_preset(self.base_style, preset),
            policy,
        )
        return style, LayoutEngine(self.video, style, self.layout, policy)

    def test_display_composition_never_changes_word_timing_or_chunk(self):
        plan = self.plan()
        before = [(word.text, word.start, word.end) for word in plan.caption.words]
        policy = CaptionCompositionPolicy(
            CaptionComposition.HERO_CENTERED,
            hero_span=(2,),
        )
        _style, engine = self.engine("creator-story", policy)
        engine.build_dynamic_states([plan])
        self.assertEqual(
            [(word.text, word.start, word.end) for word in plan.caption.words],
            before,
        )
        self.assertEqual(plan.caption.text, "Make every moment count")

    def test_hero_only_casing_preserves_primary_words(self):
        plan = self.plan()
        policy = CaptionCompositionPolicy(
            CaptionComposition.HERO_SECOND_LINE,
            hero_span=(2,),
            hero_uppercase=True,
        )
        _style, engine = self.engine("social-punch", policy)
        states = engine.build_dynamic_states([plan])
        final = states[-1].rendered_words
        self.assertEqual([word.text for word in final], ["Make", "every", "MOMENT", "count"])
        self.assertEqual([word.text for word in plan.caption.words], ["Make", "every", "moment", "count"])

    def test_one_word_hero_remains_backward_compatible(self):
        plan = self.plan()
        style = apply_caption_style_preset(self.base_style, "creator-story")
        default_states = LayoutEngine(self.video, style, self.layout).build_dynamic_states([plan])
        policy = CaptionCompositionPolicy(
            CaptionComposition.INLINE,
            hero_span=(2,),
        )
        explicit_states = LayoutEngine(
            self.video, style, self.layout, policy,
        ).build_dynamic_states([plan])
        self.assertEqual(default_states, explicit_states)

    def test_short_phrase_uses_hero_font_for_every_span_word(self):
        plan = self.plan("This changed everything", hero_index=1)
        timing = [(word.start, word.end) for word in plan.caption.words]
        policy = CaptionCompositionPolicy(
            CaptionComposition.HERO_CENTERED,
            hero_span=(1, 2),
        )
        _style, engine = self.engine("creator-story", policy)
        states = engine.build_dynamic_states([plan])
        final = states[-1].rendered_words
        self.assertEqual(
            [word.font_role for word in final],
            [FontRole.PRIMARY, FontRole.HIGHLIGHT, FontRole.HIGHLIGHT],
        )
        self.assertEqual([(word.start, word.end) for word in plan.caption.words], timing)
        self.assertEqual(
            engine.get_composition_diagnostics(plan).resolved_lines,
            ("This", "changed", "everything"),
        )

    def test_expressive_metrics_use_actual_role_font(self):
        cases = (
            ("creator-story", "moment"),
            ("creator-casual", "moment"),
            ("social-punch", "MOMENT"),
            ("cinematic-minimal", "moment"),
            ("clean-editorial", "moment"),
        )
        for preset, text in cases:
            with self.subTest(preset=preset):
                plan = self.plan()
                policy = CaptionCompositionPolicy(
                    CaptionComposition.HERO_SECOND_LINE,
                    hero_span=(2,),
                    hero_uppercase=preset == "social-punch",
                )
                style, engine = self.engine(preset, policy)
                self.assertAlmostEqual(
                    engine._dynamic_slot_width(text, plan, 2),
                    measure_word(
                        style,
                        text,
                        FontRole.HIGHLIGHT,
                        style.editorial_scale,
                    ).width,
                )

    def test_unsafe_centered_layout_falls_back_deterministically(self):
        plan = self.plan("This caption has far too many words for centered hero layout", 4)
        policy = CaptionCompositionPolicy(
            CaptionComposition.HERO_CENTERED,
            hero_span=(4,),
        )
        results = []
        for _ in range(2):
            _style, engine = self.engine("social-punch", policy)
            engine.build_dynamic_states([plan])
            results.append(engine.get_composition_diagnostics(plan))
        self.assertEqual(results[0], results[1])
        self.assertNotEqual(results[0].resolved_policy, CaptionComposition.HERO_CENTERED.value)
        self.assertTrue(results[0].clipping_prevention_triggered)
        self.assertIsNotNone(results[0].fallback_composition)

    def test_all_supported_compositions_remain_inside_portrait_canvas(self):
        plan = self.plan()
        for composition in CaptionComposition:
            with self.subTest(composition=composition.value):
                policy = CaptionCompositionPolicy(
                    composition,
                    hero_span=(2,),
                    hero_uppercase=True,
                    line_gap_multiplier=1.7 if composition is CaptionComposition.HERO_CENTERED else 1.0,
                )
                style, engine = self.engine("social-punch", policy)
                states = engine.build_dynamic_states([plan])
                bbox = SubtitleRenderer(self.video, style).render(states[-1]).getbbox()
                self.assertIsNotNone(bbox)
                self.assertGreaterEqual(bbox[0], 0)
                self.assertGreaterEqual(bbox[1], 0)
                self.assertLessEqual(bbox[2], self.video.width)
                self.assertLessEqual(bbox[3], self.video.height - self.layout.margin_y)

    def test_dynamic_stroke_and_backplate_are_explicit_and_default_inert(self):
        plan = self.plan()
        default_style = apply_caption_style_preset(self.base_style, "tech-premium")
        self.assertEqual(default_style.outline_width, 0)
        self.assertFalse(default_style.backplate_enabled)
        preserved = apply_composition_effects(
            replace(default_style, outline_width=2, backplate_enabled=True),
            CaptionCompositionPolicy(CaptionComposition.INLINE),
        )
        self.assertEqual(preserved.outline_width, 2)
        self.assertTrue(preserved.backplate_enabled)
        policy = CaptionCompositionPolicy(
            CaptionComposition.TWO_LINE_BALANCED,
            hero_span=(2,),
            stroke_width=1,
            stroke_alpha=180,
            backplate_enabled=True,
            backplate_alpha=82,
        )
        style = apply_composition_effects(default_style, policy)
        states = LayoutEngine(self.video, style, self.layout, policy).build_dynamic_states([plan])
        image = SubtitleRenderer(self.video, style).render(states[-1])
        self.assertEqual(style.outline_width, 1)
        self.assertEqual(style.outline_alpha, 180)
        self.assertTrue(style.backplate_enabled)
        self.assertIsNotNone(image.getbbox())

    def test_default_pipeline_and_classification_configuration_are_unchanged(self):
        config = PipelineConfig(
            "input.mp4",
            "output.mp4",
            self.base_style,
            self.layout,
            ai_creative=False, auto_classify_content=True,
            content_classifier_mode="semantic",
        )
        before = (
            config.auto_classify_content,
            config.content_classifier_mode,
            config.caption_style_preset,
        )
        apply_composition_effects(
            config.style,
            CaptionCompositionPolicy(CaptionComposition.INLINE),
        )
        self.assertEqual(
            before,
            (config.auto_classify_content, config.content_classifier_mode, None),
        )


    def test_portrait_inline_preserves_measured_wrap_without_policy_switch(self):
        phrase = "we can say that this"
        plan = analyze_captions([Caption([Word(t, i * 0.5, (i + 1) * 0.5) for i, t in enumerate(phrase.split())])])[0]
        # INLINE preserves measured wrapping. Callers that want editorial
        # balancing must select TWO_LINE_BALANCED explicitly.
        engine_portrait = LayoutEngine(
            self.video, self.base_style, self.layout,
            CaptionCompositionPolicy(CaptionComposition.INLINE),
        )
        geom_portrait = engine_portrait._dynamic_caption_geometry(plan)
        lines_portrait = [[w.text for _, w in line] for line in geom_portrait[0]]
        diag_portrait = engine_portrait.get_composition_diagnostics(plan)
        self.assertEqual(lines_portrait, [["we", "can", "say", "that"], ["this"]])
        self.assertEqual(diag_portrait.resolved_policy, CaptionComposition.INLINE.value)
        self.assertIsNone(diag_portrait.fallback_composition)

        # In landscape: remains INLINE (fits on one line or does not trigger portrait fallback)
        video_landscape = VideoInfo(1280, 720, 30.0, 5.0)
        style_landscape, layout_landscape = resolve_visual_config(
            video_landscape, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(position="bottom-center-safe", max_lines=2),
        )
        engine_landscape = LayoutEngine(
            video_landscape, style_landscape, layout_landscape,
            CaptionCompositionPolicy(CaptionComposition.INLINE),
        )
        geom_landscape = engine_landscape._dynamic_caption_geometry(plan)
        diag_landscape = engine_landscape.get_composition_diagnostics(plan)
        self.assertEqual(diag_landscape.resolved_policy, CaptionComposition.INLINE.value)
        self.assertIsNone(diag_landscape.fallback_composition)


if __name__ == "__main__":
    unittest.main()
