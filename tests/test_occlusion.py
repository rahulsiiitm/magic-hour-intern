from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from magic_hour_subtitles._5_render.compositor import restore_foreground_pixels
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FrameAnalysis,
    Placement,
    PlacementPlan,
    PipelineConfig,
    LayoutConfig,
    StyleConfig,
    SubtitleState,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._3_creative.placement.occlusion_policy import (
    MAX_DROPOUT_FRAMES,
    MAX_DILATION_RADIUS,
    MAX_FEATHER_KERNEL,
    MaskStabilizationStats,
    OCCLUSION_HEAD_TOLERANCE,
    TemporalMaskProvider,
    OcclusionPlanner,
    clean_person_mask,
    decide_occlusion,
    iter_dense_masks,
    occlusion_opportunity_score,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles._3_creative.style.style_behavior import resolve_pipeline_style


STYLE = CaptionStyle("#fff", "#ff0", "#ff0")
FONT_PATH = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "fonts"
    / "Montserrat"
    / "static"
    / "Montserrat-Bold.ttf"
)
PLAN = CaptionPlan(
    caption=Caption([Word("foreground", 0.0, 1.0)]),
    tone=Tone.NEUTRAL,
    keyword_indices=(),
    style=STYLE,
)


def analysis(
    timestamp: float,
    index: int,
    mask,
    *,
    foreground=None,
    foreground_type: str = "none",
) -> FrameAnalysis:
    empty = np.zeros((4, 4), dtype=np.uint8)
    return FrameAnalysis(
        timestamp=timestamp,
        frame_index=index,
        map_width=4,
        map_height=4,
        person_map=mask,
        clutter_map=empty,
        motion_map=empty,
        foreground_map=foreground,
        foreground_type=foreground_type,
    )


class OcclusionDecisionTests(unittest.TestCase):
    def test_behind_subject_remains_explicit_only_for_every_category(self):
        for category in ContentCategory:
            disabled, _ = resolve_pipeline_style(PipelineConfig(
                "in.mp4", "out.mp4", StyleConfig(), LayoutConfig(),
                ai_creative=False, content_category=category,
            ))
            enabled, _ = resolve_pipeline_style(PipelineConfig(
                "in.mp4", "out.mp4", StyleConfig(), LayoutConfig(),
                ai_creative=False, content_category=category,
                behind_subject=True,
            ))
            self.assertFalse(disabled.behind_subject)
            self.assertTrue(enabled.behind_subject)

    def test_zero_mask_means_normal_caption(self):
        decision = decide_occlusion(
            PLAN,
            has_mask=False,
            person_overlap=0.0,
            caption_occlusion=0.0,
            min_overlap=0.10,
            max_occlusion=0.45,
        )
        self.assertFalse(decision.enabled)
        self.assertEqual(decision.reason, "no-foreground")

    def test_moderate_overlap_enables_effect(self):
        decision = decide_occlusion(
            PLAN,
            has_mask=True,
            person_overlap=0.18,
            caption_occlusion=0.22,
            min_overlap=0.10,
            max_occlusion=0.45,
        )
        self.assertTrue(decision.enabled)
        self.assertEqual(decision.reason, "natural-overlap-sweet-spot")
        self.assertGreater(decision.opportunity_score, 0.8)

    def test_face_overlap_hard_rejects_behind_person(self):
        decision = decide_occlusion(
            PLAN,
            has_mask=True,
            person_overlap=0.18,
            caption_occlusion=0.16,
            min_overlap=0.10,
            max_occlusion=0.45,
            head_overlap=OCCLUSION_HEAD_TOLERANCE + 0.01,
        )

        self.assertFalse(decision.enabled)
        self.assertFalse(decision.head_safe)
        self.assertEqual(decision.reason, "protected-head-region")
        self.assertEqual(decision.rejection_code, "head_overlap")

    def test_shoulder_overlap_remains_eligible_when_head_is_clear(self):
        decision = decide_occlusion(
            PLAN,
            has_mask=True,
            person_overlap=0.18,
            caption_occlusion=0.16,
            min_overlap=0.10,
            max_occlusion=0.45,
            head_overlap=0.0,
        )

        self.assertTrue(decision.enabled)
        self.assertTrue(decision.head_safe)
        self.assertEqual(decision.reason, "natural-overlap-sweet-spot")

    def test_excessive_occlusion_disables_effect(self):
        decision = decide_occlusion(
            PLAN,
            has_mask=True,
            person_overlap=0.50,
            caption_occlusion=0.63,
            min_overlap=0.10,
            max_occlusion=0.45,
        )
        self.assertFalse(decision.enabled)
        self.assertIn("63%", decision.reason)
        self.assertEqual(decision.rejection_code, "high_occlusion")

    def test_sweet_spot_scores_above_barely_visible_overlap(self):
        sweet = occlusion_opportunity_score(0.18, 0.16, 3, 0.8)
        subtle = occlusion_opportunity_score(0.18, 0.03, 3, 0.8)
        self.assertGreater(sweet, subtle)

    def test_tiny_caption_is_not_preferred_over_meaningful_caption(self):
        tiny_plan = CaptionPlan(
            Caption([Word("days.", 0.0, 0.5)]),
            Tone.NEUTRAL,
            (),
            STYLE,
        )
        meaningful_plan = CaptionPlan(
            Caption([
                Word("code", 0.5, 0.8),
                Word("contributors", 0.8, 1.2),
                Word("arrive", 1.2, 1.5),
            ]),
            Tone.NEUTRAL,
            (),
            STYLE,
        )
        decisions = [
            decide_occlusion(
                tiny_plan,
                has_mask=True,
                person_overlap=0.18,
                caption_occlusion=0.20,
                min_overlap=0.10,
                max_occlusion=0.45,
            ),
            decide_occlusion(
                meaningful_plan,
                has_mask=True,
                person_overlap=0.18,
                caption_occlusion=0.20,
                min_overlap=0.10,
                max_occlusion=0.45,
            ),
        ]

        preferred = OcclusionPlanner._prefer_meaningful_opportunities(decisions)

        self.assertFalse(preferred[0].enabled)
        self.assertTrue(preferred[1].enabled)

    def test_subtle_one_word_caption_is_rejected_as_too_short(self):
        decision = decide_occlusion(
            PLAN,
            has_mask=True,
            person_overlap=0.18,
            caption_occlusion=0.08,
            min_overlap=0.10,
            max_occlusion=0.45,
        )
        self.assertFalse(decision.enabled)
        self.assertEqual(decision.rejection_code, "too_short")

    def test_readable_object_occlusion_can_activate(self):
        decision = decide_occlusion(
            CaptionPlan(
                Caption([
                    Word("useful", 0.0, 0.4),
                    Word("object", 0.4, 0.8),
                    Word("overlap", 0.8, 1.2),
                ]),
                Tone.NEUTRAL,
                (),
                STYLE,
            ),
            has_mask=True,
            person_overlap=0.0,
            foreground_overlap=0.18,
            foreground_type="object",
            caption_occlusion=0.16,
            min_overlap=0.10,
            max_occlusion=0.45,
        )
        self.assertTrue(decision.enabled)
        self.assertEqual(decision.person_overlap, 0.0)
        self.assertEqual(decision.foreground_overlap, 0.18)
        self.assertEqual(decision.foreground_type, "object")

    def test_unsafe_object_occlusion_is_rejected(self):
        decision = decide_occlusion(
            PLAN,
            has_mask=True,
            person_overlap=0.0,
            foreground_overlap=0.60,
            foreground_type="object",
            caption_occlusion=0.60,
            min_overlap=0.10,
            max_occlusion=0.45,
        )
        self.assertFalse(decision.enabled)
        self.assertEqual(decision.rejection_code, "high_occlusion")

    def test_natural_overlap_is_evaluated_at_unchanged_chosen_placement(self):
        video = VideoInfo(100, 100, 30.0, 1.0)
        chosen = Placement("bottom-center", 20, 70, 60, 20)
        plan = CaptionPlan(
            Caption([
                Word("natural", 0.0, 0.3),
                Word("shoulder", 0.3, 0.6),
                Word("overlap", 0.6, 0.9),
            ]),
            Tone.NEUTRAL,
            (),
            STYLE,
        )
        placement_plan = PlacementPlan(
            plan,
            chosen,
            person_overlaps={"bottom-center": 1 / 6},
            head_overlaps={"bottom-center": 0.0},
            foreground_overlaps={"bottom-center": 1 / 6},
            foreground_type="person",
            persistent_anchor="bottom-center",
            temporary_placement=False,
        )
        foreground = np.zeros((10, 10), dtype=np.uint8)
        foreground[7:9, 2:3] = 255
        empty = np.zeros_like(foreground)
        frames = [FrameAnalysis(
            timestamp=0.45,
            frame_index=0,
            map_width=10,
            map_height=10,
            person_map=foreground,
            clutter_map=empty,
            motion_map=empty,
            foreground_map=foreground,
            foreground_type="person",
        )]
        planner = OcclusionPlanner(
            video,
            StyleConfig(font_path=str(FONT_PATH), font_size=12),
            frames,
        )
        rendered = np.zeros((100, 100, 4), dtype=np.uint8)
        rendered[70:90, 20:80, 3] = 255
        planner.renderer.render = lambda _state: Image.fromarray(rendered, "RGBA")

        decision = planner.plan(
            [placement_plan],
            [SubtitleState(start=0.0, end=0.9)],
        )[0]

        self.assertIs(placement_plan.placement, chosen)
        self.assertFalse(placement_plan.temporary_placement)
        self.assertTrue(decision.enabled)
        self.assertAlmostEqual(decision.caption_occlusion, 1 / 6, places=2)


class MaskTests(unittest.TestCase):
    def test_mask_resize(self):
        mask = np.zeros((2, 2), dtype=np.uint8)
        mask[0, 0] = 255
        resized = clean_person_mask(mask, 8, 6, dilate=0, blur=0)
        self.assertEqual(resized.shape, (6, 8))
        self.assertEqual(resized.dtype, np.uint8)

    def test_mask_feathering_produces_soft_boundary(self):
        mask = np.zeros((9, 9), dtype=np.uint8)
        mask[3:6, 3:6] = 255
        feathered = clean_person_mask(mask, 9, 9, dilate=0, blur=5)
        self.assertTrue(np.any((feathered > 0) & (feathered < 255)))

    def test_unavailable_mask_lookup_returns_none(self):
        provider = TemporalMaskProvider([], output_width=8, output_height=6)
        self.assertIsNone(provider.mask_at(0.5))

    def test_first_and_last_frame_mask_lookup(self):
        first = np.zeros((4, 4), dtype=np.uint8)
        first[:, :2] = 255
        last = np.zeros((4, 4), dtype=np.uint8)
        last[:, 2:] = 255
        provider = TemporalMaskProvider(
            [analysis(1.0, 1, first), analysis(2.0, 2, last)],
            output_width=4,
            output_height=4,
            dilate=0,
            blur=0,
        )
        np.testing.assert_array_equal(provider.reduced_mask_at(0.0), first)
        np.testing.assert_array_equal(provider.reduced_mask_at(3.0), last)

    def test_temporal_lookup_interpolates_between_sampled_masks(self):
        first = np.full((4, 4), 64, dtype=np.uint8)
        last = np.full((4, 4), 192, dtype=np.uint8)
        provider = TemporalMaskProvider(
            [analysis(0.0, 0, first), analysis(1.0, 1, last)],
            output_width=4,
            output_height=4,
            dilate=0,
            blur=0,
        )
        middle = provider.reduced_mask_at(0.5)
        self.assertTrue(np.all(middle == 128))

    def test_zero_mask_is_an_unavailable_detection(self):
        provider = TemporalMaskProvider(
            [analysis(0.0, 0, np.zeros((4, 4), dtype=np.uint8))],
            output_width=4,
            output_height=4,
        )
        self.assertIsNone(provider.mask_at(0.0))

    def test_foreground_mask_is_preferred_without_changing_person_map(self):
        person = np.zeros((4, 4), dtype=np.uint8)
        foreground = np.full((4, 4), 255, dtype=np.uint8)
        frame = analysis(
            0.0,
            0,
            person,
            foreground=foreground,
            foreground_type="object",
        )
        provider = TemporalMaskProvider(
            [frame],
            output_width=4,
            output_height=4,
            dilate=0,
            blur=0,
        )

        np.testing.assert_array_equal(provider.reduced_mask_at(0.0), foreground)
        np.testing.assert_array_equal(frame.person_map, person)

    def test_edge_treatment_parameters_are_bounded(self):
        mask = np.zeros((21, 21), dtype=np.uint8)
        mask[10, 10] = 255
        treated = clean_person_mask(mask, 21, 21, dilate=100, blur=100)
        self.assertEqual(MAX_DILATION_RADIUS, 4)
        self.assertEqual(MAX_FEATHER_KERNEL, 9)
        self.assertEqual(treated[0, 0], 0)
        self.assertLess(np.count_nonzero(treated), treated.size)


class DenseMaskStabilityTests(unittest.TestCase):
    class Provider:
        output_width = 3
        output_height = 2

        def __init__(self, masks):
            self.masks = iter(masks)

        def mask_at(self, _timestamp):
            value = next(self.masks)
            if isinstance(value, Exception):
                raise value
            return value

        @staticmethod
        def scene_cut_between(_start, _end):
            return False

    @staticmethod
    def _decision(duration: float):
        plan = CaptionPlan(
            Caption([Word("readable", 0.0, duration)]),
            Tone.NEUTRAL,
            (),
            STYLE,
        )
        return decide_occlusion(
            plan,
            has_mask=True,
            person_overlap=0.20,
            caption_occlusion=0.20,
            min_overlap=0.10,
            max_occlusion=0.45,
        )

    def _render(self, masks):
        fps = 10.0
        duration = len(masks) / fps
        provider = self.Provider(masks)
        stats = MaskStabilizationStats()
        _, count, generated = iter_dense_masks(
            provider,
            [self._decision(duration)],
            VideoInfo(3, 2, fps, duration),
            stats=stats,
        )
        return list(generated), count, stats

    def test_stable_mask_sequence(self):
        mask = np.full((2, 3), 255, dtype=np.uint8)
        generated, count, stats = self._render([mask, mask, mask])
        self.assertEqual(len(generated), count)
        self.assertTrue(all(np.any(item) for item in generated))
        self.assertEqual(stats.reused_frames, 0)

    def test_one_frame_dropout_reuses_previous_mask(self):
        mask = np.full((2, 3), 255, dtype=np.uint8)
        generated, _, stats = self._render([mask, None, mask])
        np.testing.assert_array_equal(generated[1], generated[0])
        self.assertEqual(stats.reused_frames, 1)
        self.assertEqual(stats.fallback_frames, 0)

    def test_multi_frame_dropout_is_bounded_then_recovers(self):
        mask = np.full((2, 3), 255, dtype=np.uint8)
        generated, _, stats = self._render(
            [mask, None, None, None, mask]
        )
        self.assertTrue(np.any(generated[MAX_DROPOUT_FRAMES]))
        self.assertFalse(np.any(generated[MAX_DROPOUT_FRAMES + 1]))
        self.assertTrue(np.any(generated[-1]))
        self.assertEqual(stats.reused_frames, MAX_DROPOUT_FRAMES)
        self.assertEqual(stats.fallback_frames, 1)

    def test_malformed_mask_falls_back_without_removing_caption(self):
        mask = np.full((2, 3), 255, dtype=np.uint8)
        generated, _, stats = self._render([
            ValueError("bad mask"),
            np.ones((1, 1), dtype=np.uint8),
            mask,
        ])
        self.assertFalse(np.any(generated[0]))
        self.assertFalse(np.any(generated[1]))
        self.assertTrue(np.any(generated[2]))
        self.assertGreaterEqual(stats.malformed_frames, 2)


class CompositionTests(unittest.TestCase):
    def test_person_pixels_are_restored_over_caption(self):
        original = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        captioned = np.array([[[200, 210, 220], [220, 210, 200]]], dtype=np.uint8)
        mask = np.array([[255, 0]], dtype=np.uint8)

        result = restore_foreground_pixels(original, captioned, mask)

        np.testing.assert_array_equal(result[0, 0], original[0, 0])

    def test_non_person_pixels_retain_caption(self):
        original = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        captioned = np.array([[[200, 210, 220], [220, 210, 200]]], dtype=np.uint8)
        mask = np.array([[255, 0]], dtype=np.uint8)

        result = restore_foreground_pixels(original, captioned, mask)

        np.testing.assert_array_equal(result[0, 1], captioned[0, 1])


if __name__ == "__main__":
    unittest.main()
