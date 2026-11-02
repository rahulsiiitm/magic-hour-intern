from dataclasses import replace
import unittest

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import (
    FontRole,
    get_word_font_role,
    resolve_editorial_style,
    resolve_polished_style,
    resolve_dynamic_style,
)


def _make_plan(text: str, duration: float = 0.35, start: float = 0.0):
    words = [
        Word(w, start + i * duration, start + (i + 1) * duration)
        for i, w in enumerate(text.split())
    ]
    return analyze_captions([Caption(words)])[0]


class WordRevealTimingTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(1080, 1920, 30, 10)
        self.base_style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC)
        self.style, self.layout = resolve_visual_config(
            self.video, self.base_style, LayoutConfig(margin_x=108, margin_y=192)
        )
        self.engine = LayoutEngine(self.video, self.style, self.layout)

    def test_01_delay_zero_preserves_existing_behavior(self):
        style_zero = replace(self.style, word_reveal_delay_ms=0, speech_anchored_reveal=False)
        engine_zero = LayoutEngine(self.video, style_zero, self.layout)
        plan = _make_plan("Build robust systems today")
        states = engine_zero.build_dynamic_states([plan])
        # With delay=0 and speech_anchored_reveal=False, each word's visual appearance starts at raw start
        first_states = {}
        for s in states:
            for w in s.rendered_words:
                if w.text not in first_states:
                    first_states[w.text] = s.start
        for w in plan.caption.words:
            self.assertAlmostEqual(first_states[w.text], w.start, places=4)

    def test_02_dynamic_resolves_to_130ms(self):
        resolved = resolve_dynamic_style(self.video, StyleConfig())
        self.assertEqual(resolved.word_reveal_delay_ms, 130)

    def test_03_raw_word_timestamps_remain_untouched(self):
        plan = _make_plan("So we had this amazing")
        orig_starts = [w.start for w in plan.caption.words]
        orig_ends = [w.end for w in plan.caption.words]
        _ = self.engine.build_dynamic_states([plan])
        self.assertEqual([w.start for w in plan.caption.words], orig_starts)
        self.assertEqual([w.end for w in plan.caption.words], orig_ends)

    def test_04_first_visible_state_gte_raw_word_start(self):
        plan = _make_plan("So we had this amazing")
        states = self.engine.build_dynamic_states([plan])
        first_starts = {}
        for s in states:
            for w in s.rendered_words:
                if w.text not in first_starts:
                    first_starts[w.text] = s.start
        for w in plan.caption.words:
            self.assertGreaterEqual(
                first_starts[w.text],
                w.start - 1e-6,
                f"Word '{w.text}' visible start ({first_starts[w.text]}) is earlier than raw start ({w.start})",
            )

    def test_05_normal_word_receives_approx_requested_delay(self):
        plan = _make_plan("Build robust systems today", duration=0.40)
        _ = self.engine.build_dynamic_states([plan])
        for diag in self.engine.timing_diagnostics:
            self.assertFalse(diag.delay_clamped)
            self.assertAlmostEqual(diag.effective_delay_ms, 30.0, delta=1.0)

    def test_06_tight_neighboring_words_safely_reduce_delay(self):
        # Words crammed into 60ms total
        words = [Word("So", 0.0, 0.02), Word("we", 0.02, 0.04), Word("now", 0.04, 0.06)]
        plan = analyze_captions([Caption(words)])[0]
        states = self.engine.build_dynamic_states([plan])
        self.assertTrue(all(s.end > s.start for s in states))
        summary = self.engine.get_timing_diagnostics_summary()
        self.assertGreater(summary["num_clamped"], 0)
        self.assertLessEqual(summary["mean_effective_delay_ms"], 80.0)

    def test_07_overlapping_timestamps_remain_valid(self):
        # Overlapping words with identical start times
        words = [Word("So", 1.0, 1.2), Word("we", 1.0, 1.3), Word("had", 1.3, 1.5)]
        plan = analyze_captions([Caption(words)])[0]
        states = self.engine.build_dynamic_states([plan])
        self.assertTrue(all(s.end > s.start for s in states))
        self.assertTrue(all(states[i].end <= states[i + 1].start + 1e-6 for i in range(len(states) - 1)))

    def test_08_very_short_words_do_not_generate_invalid_states(self):
        for dur in (0.01, 0.02, 0.03, 0.04):
            words = [Word(f"w{i}", i * dur, (i + 1) * dur) for i in range(4)]
            plan = analyze_captions([Caption(words)])[0]
            states = self.engine.build_dynamic_states([plan])
            self.assertTrue(all(s.end > s.start for s in states))

    def test_09_reveal_animation_starts_at_calibrated_start_never_before(self):
        plan = _make_plan("Build robust systems today", duration=0.35)
        states = self.engine.build_dynamic_states([plan])
        diag_map = {d.word: d for d in self.engine.timing_diagnostics}
        for w in plan.caption.words:
            d = diag_map[w.text]
            # Find the very first state where w appears
            first_state = next(s for s in states if any(rw.text == w.text for rw in s.rendered_words))
            self.assertAlmostEqual(first_state.start, d.actual_visual_start, places=4)
            self.assertGreaterEqual(first_state.start, d.raw_start)

    def test_10_cumulative_reveal_remains_unchanged(self):
        plan = _make_plan("Build robust systems today", duration=0.35)
        states = self.engine.build_dynamic_states([plan])
        token_sequences = []
        for s in states:
            seq = [w.text for w in s.rendered_words]
            if not token_sequences or seq != token_sequences[-1]:
                token_sequences.append(seq)
        expected = [
            ["Build"],
            ["Build", "robust"],
            ["Build", "robust", "systems"],
            ["Build", "robust", "systems", "today"],
        ]
        self.assertEqual(token_sequences, expected)

    def test_11_previous_token_coordinates_remain_identical(self):
        plan = _make_plan("So we had this amazing", duration=0.35)
        states = self.engine.build_dynamic_states([plan])
        final_coords = {w.text: (w.x, w.y) for w in states[-1].rendered_words}
        for s in states:
            for w in s.rendered_words:
                self.assertEqual(
                    (w.x, w.y),
                    final_coords[w.text],
                    f"Token '{w.text}' moved from {final_coords[w.text]} to {(w.x, w.y)} in state at {s.start}",
                )

    def test_12_state_intervals_remain_strictly_valid(self):
        for text in ("Single", "So we had this amazing foundation where no matter"):
            plan = _make_plan(text, duration=0.30)
            states = self.engine.build_dynamic_states([plan])
            for i, s in enumerate(states):
                self.assertGreater(
                    s.end, s.start, f"State {i} has non-positive duration: {s.start} -> {s.end}"
                )

    def test_13_legacy_styles_remain_unchanged(self):
        v1 = resolve_editorial_style(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.EDITORIAL))
        v2 = resolve_polished_style(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED))
        default = StyleConfig()
        self.assertEqual(v1.word_reveal_delay_ms, 0)
        self.assertEqual(v2.word_reveal_delay_ms, 0)
        self.assertIsNone(default.word_reveal_delay_ms)  # Unset until style resolution.

    def test_14_highlight_density_deterministic_and_max_one(self):
        captions = [
            Caption([Word("more", 0.0, 0.2), Word("than", 0.2, 0.4), Word("a", 0.4, 0.5), Word("memory", 0.5, 0.8)]),
            Caption([Word("felt", 1.0, 1.2), Word("so", 1.2, 1.3), Word("solid", 1.3, 1.7)]),
            Caption([Word("and", 2.0, 2.2), Word("I", 2.2, 2.3), Word("had", 2.3, 2.5), Word("was", 2.5, 2.7)]),
        ]
        plans1 = analyze_captions(captions)
        plans2 = analyze_captions(captions)
        for p1, p2 in zip(plans1, plans2):
            self.assertEqual(p1.dynamic_hero_index, p2.dynamic_hero_index)
            self.assertEqual(p1.hero_score, p2.hero_score)
            self.assertEqual(p1.hero_reason, p2.hero_reason)
            # Max 1 highlight
            roles = [get_word_font_role(p1, i, self.style) for i in range(len(p1.caption.words))]
            self.assertLessEqual(roles.count(FontRole.HIGHLIGHT), 1)

    def test_15_function_words_never_selected_as_fallback(self):
        for phrase in ("and I had was", "which is why like I", "that we I can say", "it is just like that"):
            plan = _make_plan(phrase)
            self.assertIsNone(plan.dynamic_hero_index, f"Phrase '{phrase}' should have no hero but got index {plan.dynamic_hero_index}")

    def test_16_meaningful_fallback_content_words_selected(self):
        for phrase, expected in (
            ("more than a memory", "memory"),
            ("felt so kind of solid", "solid"),
            ("as a family", "family"),
            ("kind of have this dream", "dream"),
        ):
            plan = _make_plan(phrase)
            self.assertIsNotNone(plan.dynamic_hero_index)
            self.assertEqual(plan.caption.words[plan.dynamic_hero_index].text, expected)

    def test_17_white_glow_defaults_and_resolution(self):
        default = StyleConfig()
        self.assertFalse(default.white_glow_enabled)
        v1 = resolve_editorial_style(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.EDITORIAL))
        self.assertFalse(v1.white_glow_enabled)
        v2 = resolve_polished_style(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED))
        self.assertFalse(v2.white_glow_enabled)
        v3 = resolve_dynamic_style(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        self.assertTrue(v3.white_glow_enabled)
        self.assertEqual(v3.white_glow_alpha, 55)
        self.assertEqual(v3.white_glow_highlight_alpha, 75)
        self.assertEqual(v3.outline_width, 0)
        self.assertGreater(v3.shadow_alpha, 0)

    def test_18_white_glow_rendering_and_alpha(self):
        from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
        from PIL import Image
        renderer = SubtitleRenderer(self.video, self.style)
        plan = _make_plan("So we had this amazing")
        states = self.engine.build_dynamic_states([plan])
        rendered = renderer.render(states[-1])
        self.assertIsInstance(rendered, Image.Image)
        # Verify rendered image has visible non-zero alpha
        alpha_channel = rendered.split()[-1]
        self.assertGreater(max(alpha_channel.getdata()), 0)


    def test_19_restricted_opening_word_heroes(self):
        # Weak opening tokens such as "I'd", "This", "That", "Every", "So" must NOT be forced as heroes
        for phrase in (
            "I'd say maybe around",
            "This is what it was",
            "That is just how it goes",
            "Every single day of it",
            "So we had it like this",
        ):
            words = [
                Word(w, i * 0.3, (i + 1) * 0.3)
                for i, w in enumerate(phrase.split())
            ]
            plan = analyze_captions([Caption(words)], opening_word=words[0])[0]
            self.assertNotEqual(
                plan.dynamic_hero_index, 0,
                f"Weak opening token '{words[0].text}' should not be forced as hero",
            )
            self.assertNotEqual(plan.hero_reason, "opening-word")

        # When an opening token is weak but a later word is a strong semantic hero, the later hero is kept
        asus_words = [
            Word(w, i * 0.3, (i + 1) * 0.3)
            for i, w in enumerate("This is the brand new ASUS Zephyrus".split())
        ]
        asus_plan = analyze_captions([Caption(asus_words)], opening_word=asus_words[0])[0]
        self.assertIsNotNone(asus_plan.dynamic_hero_index)
        self.assertNotEqual(asus_plan.dynamic_hero_index, 0)
        self.assertIn(asus_plan.caption.words[asus_plan.dynamic_hero_index].text, {"brand", "ASUS", "Zephyrus"})

        # Meaningful opening content word can be promoted when no other hero exists
        content_words = [Word("Close", 0.1, 0.4), Word("to", 0.45, 0.55), Word("them", 0.6, 0.8)]
        content_plan = analyze_captions([Caption(content_words)], opening_word=content_words[0])[0]
        self.assertEqual(content_plan.dynamic_hero_index, 0)
        self.assertEqual(content_plan.hero_reason, "opening-word")


if __name__ == "__main__":
    unittest.main()
