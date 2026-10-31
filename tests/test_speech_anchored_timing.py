"""Unit tests for Speech-Anchored Word Reveal Timing & Caption Entrance Animation in Style V3."""

from __future__ import annotations

import unittest
from dataclasses import replace

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    FontRole,
    LayoutConfig,
    StyleConfig,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import resolve_dynamic_style
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _make_plan(text: str, duration: float = 0.35, start: float = 0.0) -> CaptionPlan:
    tokens = text.split()
    words = []
    for i, t in enumerate(tokens):
        s = start + i * duration
        e = s + duration
        words.append(
            Word(
                text=t,
                start=s,
                end=e,
                confidence=0.98,
                aligned_start=s,
                aligned_end=e,
            )
        )
    return analyze_captions([Caption(words)])[0]


class SpeechAnchoredTimingTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(width=1280, height=720, fps=30.0, duration=10.0)
        self.style, self.layout = resolve_visual_config(
            self.video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(margin_x=128),
        )
        self.engine = LayoutEngine(self.video, self.style, self.layout)

    def test_01_no_word_appears_before_aligned_acoustic_onset(self):
        """All visual reveal onsets must be >= aligned acoustic start."""
        plan = _make_plan("So we had this amazing foundation", duration=0.25)
        states = self.engine.build_dynamic_states([plan])
        first_appearances: dict[str, float] = {}
        for s in states:
            for w in s.rendered_words:
                if w.text not in first_appearances:
                    first_appearances[w.text] = s.start

        for w in plan.caption.words:
            aligned_s = w.aligned_start if w.aligned_start is not None else w.start
            self.assertGreaterEqual(
                first_appearances[w.text],
                aligned_s - 1e-6,
                f"Word '{w.text}' visual onset ({first_appearances[w.text]}) appears before aligned onset ({aligned_s})",
            )

    def test_02_meaningful_inter_word_pauses_preserved(self):
        """Pauses > 80ms and > 200ms must not have next-word reveal jump into the silence."""
        # Word 0: 0.0 -> 0.4s
        # Pause: 0.4 -> 0.8s (400ms pause)
        # Word 1: 0.8 -> 1.2s
        words = [
            Word("hello", start=0.0, end=0.4, aligned_start=0.0, aligned_end=0.4),
            Word("world", start=0.8, end=1.2, aligned_start=0.8, aligned_end=1.2),
        ]
        plan = analyze_captions([Caption(words)])[0]
        states = self.engine.build_dynamic_states([plan])

        # Find the state where 'world' first appears
        world_appear_state = next(s for s in states if any(w.text == "world" for w in s.rendered_words))
        # It must not appear during the pause (0.4s to 0.8s)
        self.assertGreaterEqual(
            world_appear_state.start,
            0.80,
            f"'world' appeared at {world_appear_state.start}, which is during the 400ms pause (0.4-0.8s)!",
        )

    def test_03_fast_consecutive_words_remain_monotonic(self):
        """Extremely fast consecutive words must remain strictly monotonic and non-overlapping."""
        words = [
            Word("quick", start=0.00, end=0.03, aligned_start=0.00, aligned_end=0.03),
            Word("brown", start=0.03, end=0.06, aligned_start=0.03, aligned_end=0.06),
            Word("fox", start=0.06, end=0.09, aligned_start=0.06, aligned_end=0.09),
        ]
        plan = analyze_captions([Caption(words)])[0]
        states = self.engine.build_dynamic_states([plan])

        self.assertGreater(len(states), 0)
        for i in range(len(states) - 1):
            self.assertGreater(states[i].end, states[i].start)
            self.assertLessEqual(states[i].end, states[i + 1].start + 1e-6)

    def test_04_animation_duration_shortens_or_skips_on_fast_speech(self):
        """Animation duration must never delay speech; fast speech shortens or skips."""
        # Short words under 80ms each
        words = [
            Word("we", start=0.00, end=0.05, aligned_start=0.00, aligned_end=0.05),
            Word("can", start=0.05, end=0.10, aligned_start=0.05, aligned_end=0.10),
            Word("go", start=0.10, end=0.15, aligned_start=0.10, aligned_end=0.15),
        ]
        plan = analyze_captions([Caption(words)])[0]
        _ = self.engine.build_dynamic_states([plan])

        diags = self.engine.timing_diagnostics
        statuses = [d.animation_status for d in diags]
        # Under 100ms duration, animations should be skipped or shortened
        self.assertTrue(any(s in ("shortened", "skipped") for s in statuses))

    def test_reveal_is_legible_at_word_onset_without_long_fade(self):
        plan = _make_plan("Every word appears promptly", duration=0.35)
        states = self.engine.build_dynamic_states([plan])
        for word in plan.caption.words:
            first = next(state for state in states if any(
                rendered.text == word.text for rendered in state.rendered_words
            ))
            revealed = next(rendered for rendered in first.rendered_words if rendered.text == word.text)
            self.assertGreaterEqual(revealed.opacity, 0.65)
        self.assertTrue(all(
            diagnostic.reveal_animation_duration <= 0.09 + 1e-6
            for diagnostic in self.engine.timing_diagnostics
        ))

    def test_05_caption_entrance_happens_once_per_caption(self):
        """Caption-level entrance applies ONLY to the first visible state and not subsequent words."""
        plan = _make_plan("So we had this amazing", duration=0.30)
        states = self.engine.build_dynamic_states([plan])

        entrance_states = [s for s in states if getattr(s, "is_caption_entrance", False)]
        self.assertGreater(len(entrance_states), 0, "No caption entrance states generated")

        # Entrance belongs to the first word, without holding it for the next.
        first_visible_end = plan.caption.words[0].end
        for s in entrance_states:
            self.assertLessEqual(s.start, first_visible_end + 0.15)
            rendered_texts = [w.text for w in s.rendered_words]
            self.assertEqual(rendered_texts, ["So"])

        # States that reveal beyond the first accepted prefix must not restart it.
        subsequent_states = [s for s in states if len(s.rendered_words) > 1]
        for s in subsequent_states:
            self.assertFalse(
                getattr(s, "is_caption_entrance", False),
                "Subsequent word state incorrectly marked as caption entrance!",
            )

    def test_06_legacy_styles_remain_unchanged(self):
        """V1, V2, and default styles must not enable speech_anchored_reveal or caption entrance."""
        for mode in (CaptionStyleMode.EDITORIAL, CaptionStyleMode.POLISHED):
            conf, _ = resolve_visual_config(
                self.video,
                StyleConfig(caption_style_mode=mode),
                LayoutConfig(),
            )
            self.assertFalse(conf.speech_anchored_reveal)
            self.assertFalse(conf.caption_enter_enabled)

    def test_07_raw_asr_timestamps_untouched(self):
        """Raw ASR timestamps on Word objects must be completely untouched."""
        plan = _make_plan("Speech anchored timing test", duration=0.35)
        orig_starts = [w.start for w in plan.caption.words]
        orig_ends = [w.end for w in plan.caption.words]

        _ = self.engine.build_dynamic_states([plan])

        self.assertEqual([w.start for w in plan.caption.words], orig_starts)
        self.assertEqual([w.end for w in plan.caption.words], orig_ends)

    def test_08_rendered_word_retains_acoustic_metadata(self):
        """RenderedWord must retain raw_start, aligned_start, confidence, and visual_reveal_time."""
        plan = _make_plan("So we had this amazing", duration=0.30)
        states = self.engine.build_dynamic_states([plan])

        for state in states:
            for rw in state.rendered_words:
                self.assertIsNotNone(rw.raw_start)
                self.assertIsNotNone(rw.aligned_start)
                self.assertGreater(rw.confidence, 0.0)
                self.assertGreaterEqual(rw.visual_reveal_time, rw.aligned_start)

    def test_09_glow_shadow_text_uniform_transform_renders_cleanly(self):
        """Renderer renders glow, shadow, and text without error during entrance and settled states."""
        plan = _make_plan("Amazing entrance test", duration=0.30)
        states = self.engine.build_dynamic_states([plan])
        renderer = SubtitleRenderer(self.video, self.style)

        for s in states:
            img = renderer.render(s)
            self.assertEqual(img.size, (self.video.width, self.video.height))
            self.assertEqual(img.mode, "RGBA")


if __name__ == "__main__":
    unittest.main()
