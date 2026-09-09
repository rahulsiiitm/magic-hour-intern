"""Unit tests for Creative Direction V1 intent resolution and evaluation."""
import unittest

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_composition import CaptionComposition
from magic_hour_subtitles.creative_intent import (
    CreativeCaptionIntent,
    CreativeIntentMode,
    PlacementTendency,
    RevealMode,
    VisualIntensity,
    find_semantic_phrase_span,
    resolve_creative_intent,
    resolve_creative_intents,
)
from magic_hour_subtitles.models import Caption, StyleConfig, Tone, Word


def _make_plan(text: str, duration: float = 0.35, start: float = 0.0):
    words = [
        Word(w, start + i * duration, start + (i + 1) * duration,
             aligned_start=start + i * duration, aligned_end=start + (i + 1) * duration)
        for i, w in enumerate(text.split())
    ]
    return analyze_captions([Caption(words)])[0]


class CreativeIntentTests(unittest.TestCase):
    def test_01_neutral_intent_for_ordinary_explanatory_speech(self):
        # Explanatory lines without strong heroes should be visually quiet
        plan = _make_plan("and when someone reacts")
        intent = resolve_creative_intent(plan, category="podcast-interview")
        self.assertEqual(intent.mode, CreativeIntentMode.NEUTRAL)
        self.assertEqual(intent.intensity, VisualIntensity.LOW)
        self.assertEqual(intent.emphasis_span, ())
        self.assertEqual(intent.composition, CaptionComposition.INLINE)
        self.assertFalse(intent.fallback_used)

    def test_02_punch_intent_for_short_reactions_and_exclamations(self):
        cases = (
            ("What?", 1),
            ("That was crazy!", 3),
            ("Never stop!", 2),
            ("Boom!", 1),
        )
        for text, count in cases:
            with self.subTest(text=text):
                plan = _make_plan(text)
                intent = resolve_creative_intent(plan, category="gaming-stream")
                self.assertEqual(intent.mode, CreativeIntentMode.PUNCH)
                self.assertEqual(intent.intensity, VisualIntensity.HIGH)
                self.assertIn("punch", intent.reason)

    def test_03_cinematic_intent_for_reflective_and_emotional_phrases(self):
        cases = (
            ("more than a memory", "cinematic-story"),
            ("is just a feeling that we", "podcast-interview"),
            ("There are no accidents", "cinematic-story"),
            ("friendships are so hard to explain", "cinematic-story"),
        )
        for text, cat in cases:
            with self.subTest(text=text):
                plan = _make_plan(text)
                intent = resolve_creative_intent(plan, category=cat)
                self.assertEqual(intent.mode, CreativeIntentMode.CINEMATIC)
                self.assertIn(intent.intensity, (VisualIntensity.MEDIUM, VisualIntensity.HIGH))
                expected_reveal = RevealMode.PHRASE_ACCUMULATE if len(intent.emphasis_span) >= 2 else RevealMode.WORD
                self.assertEqual(intent.reveal_mode, expected_reveal)

    def test_04_emphasis_intent_for_substantive_content(self):
        plan = _make_plan("display gaming laptop")
        intent = resolve_creative_intent(plan, category="product-tech")
        self.assertEqual(intent.mode, CreativeIntentMode.EMPHASIS)
        self.assertEqual(intent.intensity, VisualIntensity.MEDIUM)
        self.assertTrue(len(intent.emphasis_span) >= 1)

    def test_05_semantic_phrase_span_resolution(self):
        # Multi-word semantic units expand hero index to full phrase
        asus_plan = _make_plan("This is the brand new ASUS")
        span = find_semantic_phrase_span(asus_plan.caption, 4)  # "new"
        self.assertEqual(span, (3, 4))  # "brand new"

        num_plan = _make_plan("over fourteen thousand tons")
        span_num = find_semantic_phrase_span(num_plan.caption, 1)  # "fourteen"
        self.assertEqual(span_num, (1, 2))  # "fourteen thousand"

        # Fallback to single word when no compound exists
        single_plan = _make_plan("a massive machine")
        span_single = find_semantic_phrase_span(single_plan.caption, 1)  # "massive"
        self.assertEqual(span_single, (1,))

    def test_06_safe_fallback_on_error_or_flag(self):
        plan = _make_plan("ordinary explanatory statement")
        fallback = resolve_creative_intent(plan, force_fallback=True)
        self.assertTrue(fallback.fallback_used)
        self.assertEqual(fallback.mode, CreativeIntentMode.NEUTRAL)
        self.assertEqual(fallback.intensity, VisualIntensity.LOW)
        self.assertEqual(fallback.composition, CaptionComposition.INLINE)

    def test_07_deterministic_reproducibility(self):
        plan = _make_plan("This changed everything forever")
        intents1 = resolve_creative_intents([plan], category="cinematic-story")
        intents2 = resolve_creative_intents([plan], category="cinematic-story")
        self.assertEqual(intents1[0], intents2[0])
        self.assertEqual(intents1[0].to_dict(), intents2[0].to_dict())

    def test_08_style_intensity_application_within_safe_bounds(self):
        base_style = StyleConfig(style_v3=True, editorial_scale=1.10)
        low_intent = CreativeCaptionIntent(intensity=VisualIntensity.LOW)
        high_intent = CreativeCaptionIntent(intensity=VisualIntensity.HIGH)

        low_style = low_intent.apply_to_style(base_style)
        high_style = high_intent.apply_to_style(base_style)

        # Low intensity is quieter
        self.assertLessEqual(low_style.editorial_scale, 1.06)
        self.assertEqual(low_style.white_glow_alpha, 0)

        # High intensity has bounded pop and entrance
        self.assertGreaterEqual(high_style.editorial_scale, 1.15)
        self.assertLessEqual(high_style.editorial_scale, 1.25)
        self.assertTrue(high_style.caption_enter_enabled)

    def test_09_weak_opening_words_never_promoted_to_creative_emphasis(self):
        for weak in ("I'd", "This", "That", "Every", "So"):
            plan = _make_plan(f"{weak} is how it was")
            intent = resolve_creative_intent(plan, category="podcast-interview")
            # Opening token index 0 must NOT be in emphasis span
            self.assertNotIn(0, intent.emphasis_span)


if __name__ == "__main__":
    unittest.main()
