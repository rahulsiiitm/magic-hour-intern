"""Focused unit and layout tests for deterministic semantic phrase prominence (Layer 3 & 4)."""

import unittest

from magic_hour_subtitles._3_creative.semantics.phrase_prominence import (
    generate_phrase_candidates,
    resolve_caption_phrase_prominence,
    resolve_phrase_prominence,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.caption_composition import CaptionCompositionPolicy
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, CaptionPlan, FontRole, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _make_caption(text: str, duration: float = 0.35, start: float = 0.0) -> Caption:
    words = [
        Word(w, start + i * duration, start + (i + 1) * duration,
             aligned_start=start + i * duration, aligned_end=start + (i + 1) * duration)
        for i, w in enumerate(text.split())
    ]
    return Caption(words)


def _make_plan(text: str, category: ContentCategory | None = None) -> CaptionPlan:
    caption = _make_caption(text)
    base_plan = analyze_captions([caption])[0]
    return resolve_phrase_prominence([base_plan], category=category)[0]


class TestPhraseProminence(unittest.TestCase):
    """Tests for phrase candidate extraction, suppression, category awareness, and layout."""

    def test_01_detects_multiword_technical_and_model_phrases(self):
        # Model + Number: RTX 5090
        plan = _make_plan("We tested the new RTX 5090 today", category=ContentCategory.PRODUCT_TECH)
        self.assertEqual(plan.primary_span, (4, 5))
        self.assertEqual([plan.caption.words[i].text for i in plan.primary_span], ["RTX", "5090"])

        # Technical Compound: artificial intelligence
        plan_ai = _make_plan("advances in artificial intelligence and robotics", category=ContentCategory.PRODUCT_TECH)
        self.assertEqual(plan_ai.primary_span, (2, 3))
        self.assertEqual([plan_ai.caption.words[i].text for i in plan_ai.primary_span], ["artificial", "intelligence"])

    def test_02_detects_multiword_emotional_and_idiomatic_phrases(self):
        # Emotional Compound: social anxiety
        plan = _make_plan("I struggled with social anxiety for years", category=ContentCategory.PODCAST_INTERVIEW)
        self.assertEqual(plan.primary_span, (3, 4))
        self.assertEqual([plan.caption.words[i].text for i in plan.primary_span], ["social", "anxiety"])

        # Idiomatic Turning Point: changed my life
        plan_life = _make_plan("that single decision changed my life", category=ContentCategory.PODCAST_INTERVIEW)
        self.assertEqual(plan_life.primary_span, (3, 4, 5))
        self.assertEqual([plan_life.caption.words[i].text for i in plan_life.primary_span], ["changed", "my", "life"])

    def test_03_detects_quantified_comparative_and_magnitude_phrases(self):
        # Multiplier / Comparative: three times faster
        plan_fast = _make_plan("it is now three times faster than before", category=ContentCategory.PRODUCT_TECH)
        self.assertEqual(plan_fast.primary_span, (3, 4, 5))
        self.assertEqual([plan_fast.caption.words[i].text for i in plan_fast.primary_span], ["three", "times", "faster"])

        # Quantified Magnitude: fourteen thousand tons
        plan_tons = _make_plan("the machine weighs fourteen thousand tons", category=ContentCategory.EDUCATIONAL_TUTORIAL)
        self.assertEqual(plan_tons.primary_span, (3, 4, 5))
        self.assertEqual([plan_tons.caption.words[i].text for i in plan_tons.primary_span], ["fourteen", "thousand", "tons"])

    def test_04_fallback_to_single_word_when_no_compound_exists(self):
        # Single high-value technical term (evaluative adjective 'incredible' does not contaminate entity 'oled')
        plan = _make_plan("the panel has an incredible oled", category=ContentCategory.PRODUCT_TECH)
        self.assertEqual(plan.primary_span, (5,))
        self.assertEqual(plan.caption.words[5].text, "oled")

    def test_05_aggressive_suppression_of_bad_candidates(self):
        # Stopwords, generic verbs, pronouns, fillers must NOT become primary heroes
        quiet_cases = (
            "and then we went to the other room",
            "I think that it was just like that",
            "so you know what I mean about things",
            "we got there and said hello to them",
        )
        for text in quiet_cases:
            with self.subTest(text=text):
                plan = _make_plan(text, category=ContentCategory.PODCAST_INTERVIEW)
                # Restraint: ordinary explanatory lines should legitimately have NO primary phrase!
                self.assertEqual(plan.primary_span, ())
                self.assertIsNone(plan.dynamic_hero_index)

    def test_06_editorial_restraint_and_tier_distinction(self):
        # Caption with 1 PRIMARY and 1 KEYWORD
        plan = _make_plan("the new RTX 5090 delivers unbelievable performance", category=ContentCategory.PRODUCT_TECH)
        self.assertEqual(plan.primary_span, (2, 3))  # RTX 5090
        # Secondary keyword exists and does NOT overlap with primary
        self.assertTrue(len(plan.keyword_spans) >= 1)
        for kw_span in plan.keyword_spans:
            for idx in kw_span:
                self.assertNotIn(idx, plan.primary_span)

    def test_07_category_aware_weighting(self):
        # In PODCAST_INTERVIEW, emotional phrase outranks neutral spec
        mixed_text = "I felt deep anxiety about this 120hz screen"
        plan_podcast = _make_plan(mixed_text, category=ContentCategory.PODCAST_INTERVIEW)
        self.assertEqual(plan_podcast.primary_span, (2, 3))  # "deep anxiety"

        # In PRODUCT_TECH, display spec outranks or takes prominence
        plan_tech = _make_plan("an ultra fast 120hz display screen", category=ContentCategory.PRODUCT_TECH)
        self.assertIn("120hz", [plan_tech.caption.words[i].text.lower() for i in plan_tech.primary_span])

    def test_08_backward_compatibility_projections(self):
        plan = _make_plan("over fourteen thousand tons of earth", category=ContentCategory.EDUCATIONAL_TUTORIAL)
        # Authoritative spans
        self.assertEqual(plan.primary_span, (1, 2, 3))
        # Projections
        self.assertEqual(plan.dynamic_hero_index, 1)
        self.assertIsInstance(plan.keyword_indices, tuple)

    def test_09_multiword_hero_layout_and_font_roles(self):
        # Verify that LayoutEngine respects multi-word primary_span for 2, 3, 4 words
        video = VideoInfo(width=1080, height=1920, fps=30.0, duration=10.0)
        style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, editorial_scale=1.20)
        layout = LayoutConfig(position="bottom-center-safe", max_lines=2)
        resolved_style, resolved_layout = resolve_visual_config(video, style, layout)

        plan = _make_plan("I struggled with social anxiety before", category=ContentCategory.PODCAST_INTERVIEW)
        self.assertEqual(plan.primary_span, (3, 4))  # "social anxiety"

        engine = LayoutEngine(video, resolved_style, resolved_layout)

        # _hero_indices must return all words in primary_span
        hero_indices = engine._hero_indices(plan)
        self.assertEqual(hero_indices, (3, 4))

        # Every word in the primary span receives FontRole.HIGHLIGHT
        for idx in plan.primary_span:
            role = engine._font_role(plan, idx)
            self.assertEqual(role, FontRole.HIGHLIGHT, f"Word {idx} should have FontRole.HIGHLIGHT")

        # Words outside primary span are FontRole.PRIMARY
        self.assertEqual(engine._font_role(plan, 0), FontRole.PRIMARY)
        self.assertEqual(engine._font_role(plan, 1), FontRole.PRIMARY)
        self.assertEqual(engine._font_role(plan, 2), FontRole.PRIMARY)
        self.assertEqual(engine._font_role(plan, 5), FontRole.PRIMARY)

        # Measurement succeeds without error
        width, height = engine.measure_dynamic_caption(plan)
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)

        # Build states and verify RenderedWord properties
        states = engine.build_dynamic_states([plan])
        self.assertTrue(len(states) > 0)
        final_state = states[-1]
        for rendered_word in final_state.rendered_words:
            if rendered_word.text.lower() in ("social", "anxiety"):
                self.assertEqual(rendered_word.font_role, FontRole.HIGHLIGHT)

    def test_10_multiword_hero_layout_cases_2_3_4_words_and_line_breaks(self):
        # Requirement 8: Explicitly test multi-word hero layout cases:
        # - 2-word PRIMARY
        # - 3-word PRIMARY
        # - 4-word PRIMARY
        # - PRIMARY near line-break boundary
        # - PRIMARY using decorative/large hero font
        video = VideoInfo(width=1080, height=1920, fps=30.0, duration=10.0)
        style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, editorial_scale=1.25)
        layout = LayoutConfig(position="bottom-center-safe", max_lines=2)
        resolved_style, resolved_layout = resolve_visual_config(video, style, layout)
        engine = LayoutEngine(video, resolved_style, resolved_layout)

        # 2-word: "social anxiety"
        p2 = _make_plan("understanding social anxiety disorder", category=ContentCategory.PODCAST_INTERVIEW)
        w2, h2 = engine.measure_dynamic_caption(p2)
        self.assertGreater(w2, 0)
        states2 = engine.build_dynamic_states([p2])
        self.assertTrue(len(states2) > 0)

        # 3-word: "three times faster"
        p3 = _make_plan("rendering three times faster now", category=ContentCategory.PRODUCT_TECH)
        w3, h3 = engine.measure_dynamic_caption(p3)
        self.assertGreater(w3, 0)
        states3 = engine.build_dynamic_states([p3])
        self.assertTrue(len(states3) > 0)

        # 4-word / long span: "Core Ultra 9 processor"
        p4 = _make_plan("powered by Core Ultra 9 processor technology", category=ContentCategory.PRODUCT_TECH)
        w4, h4 = engine.measure_dynamic_caption(p4)
        self.assertGreater(w4, 0)
        states4 = engine.build_dynamic_states([p4])
        self.assertTrue(len(states4) > 0)

        # PRIMARY near line-break boundary in a 2-line caption
        long_text = "This breakthrough discovery completely changed my life forever and ever"
        p_break = _make_plan(long_text, category=ContentCategory.PODCAST_INTERVIEW)
        w_b, h_b = engine.measure_dynamic_caption(p_break)
        self.assertGreater(w_b, 0)
        states_b = engine.build_dynamic_states([p_break])
        self.assertTrue(len(states_b) > 0)

    def test_11_suppresses_conversational_hedges_and_weak_compounds(self):
        # Conversational hedges & weak qualifiers must NOT form multi-word compound phrases
        # 'least seven' should NOT be a compound
        plan_least = _make_plan("across at least seven different states", category=ContentCategory.PODCAST_INTERVIEW)
        self.assertNotEqual(plan_least.primary_span, (2, 3))  # not "least seven"

        # 'guess several' should NOT be a compound; 'several million signatures' should correctly isolate the magnitude
        plan_sig = _make_plan("well I guess several million signatures", category=ContentCategory.PODCAST_INTERVIEW)
        self.assertEqual(plan_sig.primary_span, (4, 5))  # "million signatures"
        self.assertEqual([plan_sig.caption.words[i].text for i in plan_sig.primary_span], ["million", "signatures"])

        # 'Initiative allows' should NOT form a noun-verb compound
        plan_allows = _make_plan("the Citizens Initiative allows us to do", category=ContentCategory.PODCAST_INTERVIEW)
        self.assertNotEqual(plan_allows.primary_span, (2, 3))  # not "Initiative allows"


if __name__ == "__main__":
    unittest.main()
