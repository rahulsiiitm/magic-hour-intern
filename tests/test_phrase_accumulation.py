"""Speech-safe PHRASE_ACCUMULATE behavior for Creative Direction V1."""
from dataclasses import replace
import unittest

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, FontRole, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.core.contracts import CaptionStyleMode


class PhraseAccumulationTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(720, 1280, 30.0, 4.0)
        self.style, self.layout = resolve_visual_config(
            self.video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, perceptual_word_offset_ms=30),
            LayoutConfig(position="bottom-center-safe", margin_x=72, margin_y=64, max_lines=2),
        )

    @staticmethod
    def plan(tokens=("over", "fourteen", "thousand", "tons")):
        words = [
            Word(token, index * .40, index * .40 + .30,
                 aligned_start=index * .40, aligned_end=index * .40 + .30)
            for index, token in enumerate(tokens)
        ]
        return replace(analyze_captions([Caption(words)])[0], dynamic_hero_index=1)

    def states(self, plan, *, span=(1, 2), phrase=True, layout=None, style=None):
        policy = CaptionCompositionPolicy(
            composition=CaptionComposition.INLINE,
            hero_span=span,
            phrase_accumulate=phrase,
        )
        engine = LayoutEngine(
            self.video, style or self.style, layout or self.layout, policy,
        )
        return engine, engine.build_dynamic_states([plan])

    @staticmethod
    def first_visible(states, index):
        source_start = index * .40
        return next(
            state.start for state in states
            if any(abs(word.raw_start - source_start) < 1e-9 for word in state.rendered_words)
        )

    def test_phrase_words_reveal_on_their_own_speech_safe_clocks(self):
        plan = self.plan()
        _engine, states = self.states(plan)
        self.assertAlmostEqual(self.first_visible(states, 1), .43)
        self.assertAlmostEqual(self.first_visible(states, 2), .83)

    def test_later_phrase_word_is_never_visible_at_first_phrase_onset(self):
        plan = self.plan()
        _engine, states = self.states(plan)
        first = self.first_visible(states, 1)
        at_fourteen = next(state for state in states if abs(state.start - first) < 1e-9)
        self.assertIn("fourteen", [word.text for word in at_fourteen.rendered_words])
        self.assertNotIn("thousand", [word.text for word in at_fourteen.rendered_words])

    def test_complete_phrase_shares_one_settle_after_final_word_reveal(self):
        plan = self.plan(("fourteen", "thousand"))
        _engine, states = self.states(plan, span=(0, 1))
        final_onset = self.first_visible(states, 1)
        settling = next(state for state in states if abs(state.start - final_onset) < 1e-9)
        phrase = [word for word in settling.rendered_words if word.text in {"fourteen", "thousand"}]
        self.assertEqual([word.font_role for word in phrase], [FontRole.HIGHLIGHT, FontRole.HIGHLIGHT])
        normalized = [word.scale / self.style.editorial_scale for word in phrase]
        self.assertAlmostEqual(normalized[0], normalized[1])
        self.assertLess(normalized[0], 1.0)
        settled = states[-1]
        for word in settled.rendered_words:
            if word.text in {"fourteen", "thousand"}:
                self.assertAlmostEqual(word.scale, self.style.editorial_scale)

    def test_single_word_span_retains_word_behavior(self):
        plan = self.plan(("One",))
        _candidate_engine, candidate = self.states(plan, span=(0,), phrase=True)
        _word_engine, word = self.states(plan, span=(0,), phrase=False)
        self.assertEqual(candidate, word)

    def test_caption_without_semantic_span_retains_word_behavior(self):
        plan = self.plan(("ordinary", "speech", "continues"))
        _candidate_engine, candidate = self.states(plan, span=(), phrase=True)
        _word_engine, word = self.states(plan, span=(), phrase=False)
        self.assertEqual(candidate, word)

    def test_unsafe_resolved_layout_falls_back_deterministically(self):
        plan = self.plan(("over", "fourteen", "thousand", "tons"))
        one_line = replace(self.layout, max_lines=1)
        _candidate_engine, candidate = self.states(plan, layout=one_line)
        _word_engine, word = self.states(plan, phrase=False, layout=one_line)
        self.assertEqual(candidate, word)
        _again_engine, again = self.states(plan, layout=one_line)
        self.assertEqual(candidate, again)

    def test_acoustic_word_objects_are_never_changed(self):
        plan = self.plan()
        before = [(word.start, word.end, word.aligned_start, word.aligned_end) for word in plan.caption.words]
        self.states(plan)
        self.assertEqual(
            before,
            [(word.start, word.end, word.aligned_start, word.aligned_end) for word in plan.caption.words],
        )

    def test_existing_thirty_ms_safety_offset_is_preserved(self):
        plan = self.plan()
        engine, states = self.states(plan)
        for index, word in enumerate(plan.caption.words):
            self.assertAlmostEqual(self.first_visible(states, index), word.aligned_start + .03)
        self.assertTrue(all(abs(item.offset_applied - .03) < 1e-9 for item in engine.timing_diagnostics))


if __name__ == "__main__":
    unittest.main()
