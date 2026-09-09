"""Focused safety and intent differentiation tests for Creative Motion V1."""
from dataclasses import replace
import unittest

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_composition import CaptionComposition
from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles.creative_intent import (
    CreativeCaptionIntent,
    CreativeIntentMode,
    PlacementTendency,
    RevealMode,
    VisualIntensity,
    resolve_creative_intent,
)
from magic_hour_subtitles.creative_motion import (
    INTENSITY_ENVELOPES,
    AccentBehavior,
    MotionGrammar,
    resolve_creative_motion,
)
from magic_hour_subtitles.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word


def make_plan(text, duration=.35):
    words = [
        Word(token, i * duration, (i + 1) * duration,
             aligned_start=i * duration, aligned_end=(i + 1) * duration)
        for i, token in enumerate(text.split())
    ]
    return analyze_captions([Caption(words)], opening_word=words[0])[0]


class CreativeMotionTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(720, 1280, 30, 4)
        self.style, self.layout = resolve_visual_config(
            self.video,
            StyleConfig(style_v3=True, perceptual_word_offset_ms=30),
            LayoutConfig(position="bottom-center-safe", max_lines=2),
        )

    def decision(self, text, category, preset):
        plan = make_plan(text)
        intent = resolve_creative_intent(plan, category=category)
        style = apply_caption_style_preset(self.style, preset)
        return plan, intent, resolve_creative_motion(intent, plan, style, self.layout)

    def test_neutral_maps_to_restrained_grammar(self):
        _plan, intent, decision = self.decision(
            "and when someone reacts", "podcast-interview", "clean-editorial",
        )
        self.assertEqual(intent.mode, CreativeIntentMode.NEUTRAL)
        self.assertEqual(decision.motion_grammar, MotionGrammar.QUIET_CONVERSATION)
        self.assertEqual(decision.placement, "bottom-center-safe")
        self.assertEqual(decision.composition_policy.composition, CaptionComposition.INLINE)
        self.assertEqual(decision.composition_policy.hero_span, ())
        self.assertEqual(decision.style.editorial_word_limit, 0)
        self.assertEqual(decision.accent_behavior, AccentBehavior.NONE)

    def test_emphasis_maps_to_bounded_semantic_span_grammar(self):
        _plan, intent, decision = self.decision(
            "display gaming laptop", "product-tech", "tech-premium",
        )
        self.assertEqual(intent.mode, CreativeIntentMode.EMPHASIS)
        self.assertEqual(decision.motion_grammar, MotionGrammar.SEMANTIC_LANDING)
        self.assertEqual(decision.composition_policy.hero_span, intent.emphasis_span)
        self.assertGreaterEqual(len(intent.emphasis_span), 2)
        self.assertLessEqual(decision.style.editorial_scale, 1.27)

    def test_short_punch_can_use_center_weighting(self):
        plan, intent, decision = self.decision("What?", "gaming-stream", "social-punch")
        self.assertEqual(intent.mode, CreativeIntentMode.PUNCH)
        self.assertEqual(decision.motion_grammar, MotionGrammar.ISOLATED_PUNCH)
        self.assertEqual(decision.placement, "center")
        self.assertEqual(decision.composition_policy.hero_span, (0,))

    def test_long_punch_stays_bottom_safe(self):
        plan = make_plan("Look out behind you!")
        intent = resolve_creative_intent(plan, category="gaming-stream")
        style = apply_caption_style_preset(self.style, "social-punch")
        decision = resolve_creative_motion(intent, plan, style, self.layout)
        self.assertEqual(intent.mode, CreativeIntentMode.PUNCH)
        self.assertEqual(decision.motion_grammar, MotionGrammar.BOTTOM_SAFE_PUNCH)
        self.assertEqual(decision.placement, "bottom-center-safe")
        self.assertEqual(decision.style.normal_scale, 1.08)

    def test_cinematic_is_distinct_from_punch(self):
        _cp, _ci, cinematic = self.decision(
            "There are no accidents", "cinematic-story", "cinematic-minimal",
        )
        _pp, _pi, punch = self.decision("What?", "gaming-stream", "social-punch")
        self.assertEqual(cinematic.motion_grammar, MotionGrammar.EDITORIAL_CINEMATIC)
        self.assertGreater(cinematic.style.caption_enter_duration_ms, punch.style.caption_enter_duration_ms)
        self.assertGreater(cinematic.style.caption_enter_scale_start, punch.style.caption_enter_scale_start)
        self.assertLess(cinematic.style.white_glow_highlight_alpha, punch.style.white_glow_highlight_alpha)

    def test_unknown_and_explicit_fallback_use_mvp_inline(self):
        plan = make_plan("ordinary words")
        unknown = resolve_creative_motion(object(), plan, self.style, self.layout)
        explicit = resolve_creative_motion(
            replace(CreativeCaptionIntent(), fallback_used=True),
            plan, self.style, self.layout,
        )
        for decision in (unknown, explicit):
            self.assertTrue(decision.fallback_used)
            self.assertEqual(decision.motion_grammar, MotionGrammar.MVP_FALLBACK)
            self.assertEqual(decision.style, self.style)
            self.assertEqual(decision.composition_policy.composition, CaptionComposition.INLINE)
            self.assertFalse(decision.composition_policy.phrase_accumulate)

    def test_all_intensity_envelopes_stay_within_safe_bounds(self):
        for intensity, envelope in INTENSITY_ENVELOPES.items():
            with self.subTest(intensity=intensity.value):
                self.assertGreaterEqual(envelope.hero_scale_min, 1.0)
                self.assertLessEqual(envelope.hero_scale_max, 1.36)
                self.assertGreaterEqual(envelope.normal_scale, .98)
                self.assertLessEqual(envelope.normal_scale, 1.08)
                self.assertLessEqual(envelope.hero_glow_alpha, 110)
                self.assertGreaterEqual(envelope.entrance_scale, .90)
                self.assertLessEqual(envelope.entrance_scale, 1.0)
                self.assertGreaterEqual(envelope.entrance_duration_ms, 100)
                self.assertLessEqual(envelope.entrance_duration_ms, 320)

    def test_geometry_does_not_reflow_during_reveal(self):
        plan, _intent, decision = self.decision(
            "display gaming laptop", "product-tech", "tech-premium",
        )
        states = LayoutEngine(
            self.video, decision.style, decision.layout, decision.composition_policy,
        ).build_dynamic_states([plan])
        coordinates = {}
        for state in states:
            for word in state.rendered_words:
                key = (word.raw_start, word.text)
                coordinates.setdefault(key, set()).add((word.x, word.y))
        self.assertTrue(coordinates)
        self.assertTrue(all(len(values) == 1 for values in coordinates.values()))

    def test_acoustic_timestamps_remain_unchanged(self):
        plan, _intent, decision = self.decision(
            "fourteen thousand", "educational-tutorial", "educational-focus",
        )
        before = [(w.start, w.end, w.aligned_start, w.aligned_end) for w in plan.caption.words]
        LayoutEngine(
            self.video, decision.style, decision.layout, decision.composition_policy,
        ).build_dynamic_states([plan])
        self.assertEqual(before, [
            (w.start, w.end, w.aligned_start, w.aligned_end) for w in plan.caption.words
        ])

    def test_same_input_is_deterministic(self):
        plan = make_plan("There are no accidents")
        intent = resolve_creative_intent(plan, category="cinematic-story")
        style = apply_caption_style_preset(self.style, "cinematic-minimal")
        first = resolve_creative_motion(intent, plan, style, self.layout)
        second = resolve_creative_motion(intent, plan, style, self.layout)
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())


if __name__ == "__main__":
    unittest.main()
