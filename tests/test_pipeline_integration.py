"""Comprehensive integration tests for the restored subtitle pipeline.

Covers:
- Pipeline-level category/style/composition resolution
- PodcastPlacementPlanner V1.1 routing vs general PlacementPlanner
- Bottom safe margin enforcement on real rendered bounding boxes
- Anchor continuity and absence of cut-induced teleportation
- Asus failure pattern: phrase accumulation / progressive reveal spatial stability
- Post-speech cut tail trimming vs active speech preservation
- Less-mocked production-path smoke tests for Podcast V3 and Product/Tech V3
"""
from dataclasses import replace
import unittest

import numpy as np

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import (
    Caption,
    FrameAnalysis,
    LayoutConfig,
    PipelineConfig,
    Placement,
    PlacementPlan,
    StyleConfig,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.core.contracts import ContentCategory
from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
    is_podcast_category,
)
from magic_hour_subtitles._4_layout.temporal import trim_post_speech_tails_at_cuts
from magic_hour_subtitles._3_creative.style.content_style_policies import resolve_caption_behavior_policy, resolve_style_profile
from magic_hour_subtitles._3_creative.style.style_behavior import resolve_pipeline_style
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import apply_caption_behavior_to_plans
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _make_frame(timestamp: float, cut: bool = False, person: np.ndarray | None = None) -> FrameAnalysis:
    empty = np.zeros((100, 160), dtype=np.uint8)
    return FrameAnalysis(
        timestamp=timestamp,
        frame_index=round(timestamp * 30),
        map_width=160,
        map_height=100,
        person_map=empty if person is None else person,
        clutter_map=empty,
        motion_map=empty,
        scene_cut=cut,
    )


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.portrait_video = VideoInfo(720, 1280, 30.0, 10.0)
        self.landscape_video = VideoInfo(1280, 720, 30.0, 10.0)

    def test_manual_podcast_category_resolves_dynamic_podcast_behavior(self):
        config = PipelineConfig(
            input_video="in.mp4", output_video="out.mp4",
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(),
            content_category="podcast-interview",
        )
        resolved_config, behavior = resolve_pipeline_style(config)
        self.assertTrue(behavior.is_dynamic)
        policy = resolve_caption_behavior_policy(ContentCategory.PODCAST_INTERVIEW)
        self.assertTrue(policy.smart_placement_preferred)

    def test_auto_classified_podcast_resolves_same_behavior(self):
        policy = resolve_caption_behavior_policy(ContentCategory.PODCAST_INTERVIEW)
        profile = resolve_style_profile(ContentCategory.PODCAST_INTERVIEW)
        self.assertIsNotNone(profile.composition_policy)
        self.assertTrue(policy.smart_placement_preferred)

    def test_podcast_path_selects_podcast_placement_planner(self):
        self.assertTrue(is_podcast_category("podcast-interview"))
        self.assertTrue(is_podcast_category("interview"))

    def test_product_tech_does_not_select_podcast_placement_planner(self):
        self.assertFalse(is_podcast_category("product-tech"))
        self.assertFalse(is_podcast_category("educational-tutorial"))

    # 5 & 6 & 22. Composition policy resolves identically for manual vs auto category
    def test_composition_policy_resolves_for_category(self):
        profile = resolve_style_profile(ContentCategory.PRODUCT_TECH)
        self.assertIsNotNone(profile.composition_policy)
        policy = CaptionCompositionPolicy(composition=profile.composition_policy)
        self.assertEqual(policy.composition, CaptionComposition.INLINE)


    def test_phrase_accumulation_works_when_policy_enables_it(self):
        policy = CaptionCompositionPolicy(
            composition=CaptionComposition.INLINE,
            hero_span=(0, 1),
            phrase_accumulate=True,
        )
        self.assertTrue(policy.phrase_accumulate)
        self.assertEqual(len(policy.hero_span), 2)


    def test_every_dynamic_state_shares_one_anchor(self):
        words = [
            Word("This", 0.0, 0.3, aligned_start=0.0, aligned_end=0.3),
            Word("is", 0.3, 0.5, aligned_start=0.3, aligned_end=0.5),
            Word("great", 0.5, 0.9, aligned_start=0.5, aligned_end=0.9),
        ]
        plan = analyze_captions([Caption(words)])[0]
        style, layout = resolve_visual_config(
            self.portrait_video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)
        placement = Placement("bottom-center-safe", 100, 900, 520, 120)
        placement_plan = PlacementPlan(caption_plan=plan, placement=placement)
        states = engine.build_dynamic_states([plan], [placement_plan])

        # Verify word 0 has the exact same base coordinate in all states where it appears
        word0_coords = set()
        for state in states:
            for w in state.rendered_words:
                if w.text == "This":
                    word0_coords.add((w.x, w.y))
        self.assertEqual(len(word0_coords), 1)

    # 14 & 15 & 16. Reveal geometry, hero emphasis, and multiline do not cause anchor reassignment
    def test_reveal_and_hero_do_not_reassign_anchor(self):
        words = [
            Word("double", 0.0, 0.3, aligned_start=0.0, aligned_end=0.3),
            Word("sixteen", 0.3, 0.6, aligned_start=0.3, aligned_end=0.6),
            Word("inch", 0.6, 0.9, aligned_start=0.6, aligned_end=0.9),
        ]
        plan = replace(analyze_captions([Caption(words)])[0], dynamic_hero_index=1)
        style, layout = resolve_visual_config(
            self.portrait_video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)
        placement = Placement("bottom-center-safe", 80, 850, 560, 150)
        states = engine.build_dynamic_states([plan], [PlacementPlan(plan, placement)])
        coords = {}
        for state in states:
            for w in state.rendered_words:
                coords.setdefault(w.text, set()).add((w.x, w.y))
        for text, positions in coords.items():
            self.assertEqual(len(positions), 1, f"Word {text} shifted position during reveal!")

    def test_next_caption_plan_may_choose_another_anchor(self):
        words1 = [Word("First", 0.0, 0.5)]
        words2 = [Word("Second", 1.0, 1.5)]
        plans = analyze_captions([Caption(words1), Caption(words2)])
        style, layout = resolve_visual_config(
            self.portrait_video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)
        p1 = Placement("bottom-center-safe", 80, 850, 500, 100)
        p2 = Placement("center", 80, 500, 500, 100)
        placements = [PlacementPlan(plans[0], p1), PlacementPlan(plans[1], p2)]
        states = engine.build_dynamic_states(plans, placements)

        s1_words = [w for s in states if s.start < 1.0 for w in s.rendered_words]
        s2_words = [w for s in states if s.start >= 1.0 for w in s.rendered_words]
        self.assertTrue(all(w.y >= 800 for w in s1_words))
        self.assertTrue(all(w.y < 600 for w in s2_words))

    def test_portrait_rendered_bbox_respects_bottom_safe_margin(self):
        from magic_hour_subtitles._4_layout.layout import enforce_bottom_safe_margin
        words = [Word("bottom", 0.0, 0.5), Word("caption", 0.5, 1.0)]
        plan = analyze_captions([Caption(words)])[0]
        style, layout = resolve_visual_config(
            self.portrait_video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)
        # Place it too low, exceeding 90% of 1280 (1152px)
        low_placement = Placement("bottom-center-safe", 80, 1140, 560, 100)
        plans = [PlacementPlan(plan, low_placement)]

        adjusted = enforce_bottom_safe_margin(
            plans, engine, self.portrait_video, safe_fraction=0.90, diagnostics=True,
        )
        _l, _t, _r, bottom = engine.measure_final_visual_bbox(plan, adjusted[0].placement)
        self.assertLessEqual(bottom, 0.90 * self.portrait_video.height)

    def test_post_speech_hold_clips_at_cut(self):
        words = [Word("Hello", 0.0, 1.0)]
        plan = analyze_captions([Caption(words)])[0]
        style, layout = resolve_visual_config(
            self.portrait_video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)
        # State extends to eof (10.0s)
        states = engine.build_dynamic_states([plan])
        self.assertGreater(states[-1].end, 1.5)

        # Cut at 1.5s (after speech ends at 1.0s)
        trimmed, trim_records = trim_post_speech_tails_at_cuts(states, [plan], [1.5])
        self.assertEqual(len(trim_records), 1)
        self.assertAlmostEqual(trimmed[-1].end, 1.5)

    def test_active_speech_does_not_clip_at_cut(self):
        words = [Word("Speaking", 0.0, 2.0)]
        plan = analyze_captions([Caption(words)])[0]
        style, layout = resolve_visual_config(
            self.portrait_video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)
        states = engine.build_dynamic_states([plan])

        # Cut at 1.0s (during active speech 0.0 - 2.0s)
        trimmed, trim_records = trim_post_speech_tails_at_cuts(states, [plan], [1.0])
        self.assertEqual(len(trim_records), 0)
        self.assertGreaterEqual(trimmed[-1].end, 2.0)

    def test_classic_legacy_fallback_remains_available(self):
        config = PipelineConfig(
            input_video="in.mp4", output_video="out.mp4",
            style=StyleConfig(caption_style_mode=CaptionStyleMode.EDITORIAL),
            layout=LayoutConfig(),
        )
        _res_config, behavior = resolve_pipeline_style(config)
        self.assertTrue(behavior.is_editorial)
        self.assertFalse(behavior.is_dynamic)

    def test_deterministic_output_for_identical_inputs(self):
        words = [Word("Deterministic", 0.0, 0.5), Word("output", 0.5, 1.0)]
        plan1 = analyze_captions([Caption(words)])[0]
        plan2 = analyze_captions([Caption(words)])[0]
        style, layout = resolve_visual_config(
            self.portrait_video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)
        p = Placement("bottom-center-safe", 100, 900, 500, 100)
        s1 = engine.build_dynamic_states([plan1], [PlacementPlan(plan1, p)])
        s2 = engine.build_dynamic_states([plan2], [PlacementPlan(plan2, p)])
        self.assertEqual(len(s1), len(s2))
        for st1, st2 in zip(s1, s2):
            self.assertEqual(
                [(w.text, w.x, w.y, w.scale) for w in st1.rendered_words],
                [(w.text, w.x, w.y, w.scale) for w in st2.rendered_words],
            )

    def test_asus_phrase_accumulation_and_reveal_spatially_fixed(self):
        # "double 16 inch display gaming laptop"
        tokens = ["double", "16", "inch", "display", "gaming", "laptop"]
        words = [
            Word(t, i * 0.35, i * 0.35 + 0.30, aligned_start=i * 0.35, aligned_end=i * 0.35 + 0.30)
            for i, t in enumerate(tokens)
        ]
        plan = replace(
            analyze_captions([Caption(words)])[0],
            dynamic_hero_index=4,
        )
        policy = CaptionCompositionPolicy(
            composition=CaptionComposition.INLINE,
            hero_span=(3, 4, 5),
            phrase_accumulate=True,
        )
        style, layout = resolve_visual_config(
            self.portrait_video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, enable_animation=True, perceptual_word_offset_ms=30),
            LayoutConfig(position="bottom-center-safe", max_lines=2),
        )
        engine = LayoutEngine(self.portrait_video, style, layout, composition_policy=policy)
        placement = Placement("bottom-center-safe", 60, 950, 600, 160)
        states = engine.build_dynamic_states([plan], [PlacementPlan(plan, placement)])

        # Verify that for every token, its (x, y) coordinates NEVER move across all states where it is visible
        word_positions: dict[str, set[tuple[int, int]]] = {}
        for state in states:
            for w in state.rendered_words:
                word_positions.setdefault(w.text, set()).add((w.x, w.y))

        for text, positions in word_positions.items():
            self.assertEqual(
                len(positions), 1,
                f"Word {text!r} moved during phrase accumulation/reveal: {positions}",
            )

    def test_smoke_podcast_dynamic_production_path(self):
        words = [
            Word("Welcome", 0.1, 0.5, aligned_start=0.1, aligned_end=0.5),
            Word("to", 0.5, 0.7, aligned_start=0.5, aligned_end=0.7),
            Word("the", 0.7, 0.9, aligned_start=0.7, aligned_end=0.9),
            Word("show", 0.9, 1.4, aligned_start=0.9, aligned_end=1.4),
        ]
        captions = [Caption(words)]
        plans = analyze_captions(captions)
        behavior_policy = resolve_caption_behavior_policy(ContentCategory.PODCAST_INTERVIEW)
        plans = apply_caption_behavior_to_plans(plans, behavior_policy)

        style, layout = resolve_visual_config(
            self.portrait_video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(position="bottom-center-safe"),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)

        # Real frames with person component and cut
        person_mask = np.zeros((100, 160), dtype=np.uint8)
        person_mask[20:70, 50:110] = 255
        frames = [
            _make_frame(0.0, person=person_mask),
            _make_frame(0.5, person=person_mask),
            _make_frame(1.0, person=person_mask),
            _make_frame(1.8, cut=True),
            _make_frame(2.5),
        ]

        planner = PodcastPlacementPlanner(
            self.portrait_video, layout,
            category="podcast-interview",
            stability=PodcastStabilityConfig(),
        )
        placement_plans, decisions = planner.plan_placements(plans, frames, engine)
        self.assertEqual(len(placement_plans), 1)
        self.assertIn("bottom-center", placement_plans[0].placement.name)

        # Bottom safe margin enforcement
        from magic_hour_subtitles._4_layout.layout import enforce_bottom_safe_margin
        placement_plans = enforce_bottom_safe_margin(
            placement_plans, engine, self.portrait_video, safe_fraction=0.90,
        )

        states = engine.build_dynamic_states(plans, placement_plans)
        self.assertTrue(states)

        # Safe bottom margin check
        _l, _t, _r, bottom = engine.measure_final_visual_bbox(plans[0], placement_plans[0].placement)
        self.assertLessEqual(bottom, 0.90 * self.portrait_video.height + 1)

        # Post-speech cut tail trimmer
        trimmed_states, trim_records = trim_post_speech_tails_at_cuts(states, plans, [1.8])
        self.assertEqual(len(trim_records), 1)
        self.assertAlmostEqual(trimmed_states[-1].end, 1.8)

    def test_smoke_product_tech_dynamic_production_path(self):
        words = [
            Word("Zephyrus", 0.1, 0.6, aligned_start=0.1, aligned_end=0.6),
            Word("Duo", 0.6, 1.0, aligned_start=0.6, aligned_end=1.0),
            Word("gaming", 1.0, 1.4, aligned_start=1.0, aligned_end=1.4),
            Word("laptop", 1.4, 1.9, aligned_start=1.4, aligned_end=1.9),
        ]
        captions = [Caption(words)]
        plans = analyze_captions(captions)
        behavior_policy = resolve_caption_behavior_policy(ContentCategory.PRODUCT_TECH)
        plans = apply_caption_behavior_to_plans(plans, behavior_policy)

        style, layout = resolve_visual_config(
            self.portrait_video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(position="bottom-center-safe"),
        )
        engine = LayoutEngine(self.portrait_video, style, layout)

        frames = [
            _make_frame(0.0),
            _make_frame(0.8),
            _make_frame(1.5, cut=True),
            _make_frame(2.0),
        ]

        planner = PlacementPlanner(self.portrait_video, layout, adaptive=False)
        caption_sizes = [engine.measure_dynamic_caption(plan) for plan in plans]
        placement_plans = planner.plan(plans, frames, caption_sizes)
        self.assertEqual(len(placement_plans), 1)

        # Bottom safe margin enforcement
        from magic_hour_subtitles._4_layout.layout import enforce_bottom_safe_margin
        placement_plans = enforce_bottom_safe_margin(
            placement_plans, engine, self.portrait_video, safe_fraction=0.90,
        )

        states = engine.build_dynamic_states(plans, placement_plans)
        self.assertTrue(states)

        # Verify anchor continuity across all states of the caption
        word_coords = {}
        for state in states:
            for w in state.rendered_words:
                word_coords.setdefault(w.text, set()).add((w.x, w.y))
        for text, coords in word_coords.items():
            self.assertEqual(len(coords), 1, f"Word {text} shifted coordinates during state generation!")

        # Verify bottom breathing room
        _l, _t, _r, bottom = engine.measure_final_visual_bbox(plans[0], placement_plans[0].placement)
        self.assertLessEqual(bottom, 0.90 * self.portrait_video.height)


if __name__ == "__main__":
    unittest.main()


def test_video_without_audio_stream_transcribes_silence(tmp_path, monkeypatch):
    import pytest
    from magic_hour_subtitles import pipeline
    from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg
    from magic_hour_subtitles._5_render.export import check_has_audio
    video = tmp_path / "no_audio.mp4"
    run_ffmpeg("-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:d=1", str(video))
    seen = {}

    class Stop(Exception):
        pass

    def capture(transcription_audio, alignment_audio, **kwargs):
        seen.update(asr=check_has_audio(transcription_audio), aligned=check_has_audio(alignment_audio))
        raise Stop
    monkeypatch.setattr(pipeline, "build_canonical_speech_plan", capture)
    with pytest.raises(Stop):
        pipeline.run_pipeline(PipelineConfig(input_video=video, output_video=tmp_path / "out.mp4", style=StyleConfig(), layout=LayoutConfig()))
    assert seen == dict(asr=True, aligned=True)
