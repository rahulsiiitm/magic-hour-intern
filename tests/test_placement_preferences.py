"""Deterministic category placement-preference contracts."""

import unittest

import numpy as np

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FrameAnalysis,
    LayoutConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._3_creative.placement.placement import (
    NO_PERSON_QUALITY_TIE_BAND,
    PlacementPlanner,
    resolve_placement_preference,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import (
    CaptionStability,
    resolve_caption_behavior_policy,
)
from magic_hour_subtitles.core.contracts import ContentCategory


def _plan(text: str, start: float, end: float) -> CaptionPlan:
    return CaptionPlan(
        Caption([Word(text, start, end)]),
        Tone.NEUTRAL,
        (),
        CaptionStyle("#fff", "#ff0", "#ff0"),
    )


def _frame(timestamp: float, index: int) -> FrameAnalysis:
    empty = np.zeros((20, 20), dtype=np.uint8)
    return FrameAnalysis(
        timestamp, index, 20, 20,
        empty, empty, empty, foreground_map=empty,
    )


def _safe_metrics(*names: str) -> dict[str, dict[str, float]]:
    return {
        name: {
            "head": 0.0,
            "person": 0.0,
            "object_foreground": 0.0,
            "clutter": 0.0,
            "motion": 0.0,
        }
        for name in names
    }


class PlacementPreferenceTests(unittest.TestCase):
    def test_all_categories_resolve_and_other_is_bottom_only(self):
        preferences = {
            category: resolve_placement_preference(
                resolve_caption_behavior_policy(category)
            )
            for category in ContentCategory
        }
        self.assertEqual(len(preferences), 10)
        for preference in preferences.values():
            self.assertEqual(preference.preferred_regions[0], "bottom-center")
            self.assertEqual(
                preference.safe_fallback.value,
                "bottom-center-safe",
            )
        other = preferences[ContentCategory.OTHER]
        self.assertEqual(other.preferred_regions, ("bottom-center",))
        self.assertFalse(other.auto_smart_placement)

    def test_policy_priority_only_breaks_near_ties(self):
        preference = resolve_placement_preference(
            resolve_caption_behavior_policy(ContentCategory.PODCAST_INTERVIEW)
        )
        planner = PlacementPlanner(
            VideoInfo(1000, 700, 30, 2),
            LayoutConfig(),
            preference=preference,
        )
        metrics = _safe_metrics("bottom-center", "top-center")
        self.assertEqual(
            planner._safe_choice(
                metrics,
                {"bottom-center": 0.89, "top-center": 0.90},
            ),
            "bottom-center",
        )
        self.assertEqual(
            planner._safe_choice(
                metrics,
                {
                    "bottom-center": 0.89,
                    "top-center": 0.89 + NO_PERSON_QUALITY_TIE_BAND + 0.01,
                },
            ),
            "top-center",
        )

    def test_high_stability_retains_while_balanced_can_move(self):
        high = resolve_placement_preference(
            resolve_caption_behavior_policy(ContentCategory.TALKING_HEAD)
        )
        self.assertIs(high.stability, CaptionStability.HIGH)
        high_planner = PlacementPlanner(
            VideoInfo(1000, 700, 30, 2), LayoutConfig(), preference=high,
        )
        improvement = 0.06
        self.assertFalse(high_planner._should_change_anchor(improvement))
        for category in (
            ContentCategory.SOCIAL_ENTERTAINMENT,
            ContentCategory.GAMING_STREAM,
        ):
            balanced = resolve_placement_preference(
                resolve_caption_behavior_policy(category)
            )
            self.assertIs(balanced.stability, CaptionStability.BALANCED)
            balanced_planner = PlacementPlanner(
                VideoInfo(1000, 700, 30, 2),
                LayoutConfig(),
                preference=balanced,
            )
            self.assertTrue(balanced_planner._should_change_anchor(improvement))

    def test_preference_does_not_add_per_frame_decisions(self):
        preference = resolve_placement_preference(
            resolve_caption_behavior_policy(ContentCategory.SOCIAL_ENTERTAINMENT)
        )
        planner = PlacementPlanner(
            VideoInfo(640, 360, 30, 2),
            LayoutConfig(margin_x=20, margin_y=20),
            preference=preference,
        )
        captions = [_plan("one", 0.0, 1.0), _plan("two", 1.0, 2.0)]
        frames = [_frame(index / 10, index) for index in range(20)]
        placements = planner.plan(captions, frames, [(120, 40), (120, 40)])
        self.assertEqual(len(placements), len(captions))
        self.assertEqual(
            placements[0].preferred_regions,
            preference.preferred_regions,
        )


if __name__ == "__main__":
    unittest.main()
