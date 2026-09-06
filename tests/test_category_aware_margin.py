import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles.content_classification import GenreCandidate, VideoGenre
from magic_hour_subtitles.visual_genre import VISUAL_DESCRIPTIONS as PROD_DESCRIPTIONS
from scripts.category_aware_margin_experiment import (
    gate_genre_margin,
    gate_category_aware_margin,
)


class TestCategoryAwareMarginGate(unittest.TestCase):
    def test_sibling_genres_ignored_for_margin_calculation(self):
        # Two product-tech genres score within 0.002 of each other
        # Third candidate is educational-tutorial with a 0.030 gap
        candidates = [
            GenreCandidate(VideoGenre.PRODUCT_REVIEW, 0.640),
            GenreCandidate(VideoGenre.TECH_DEMO, 0.638),      # Same category (product-tech)
            GenreCandidate(VideoGenre.TUTORIAL, 0.610),       # Different category (educational-tutorial)
        ]

        # Genre-level gate rejects due to margin 0.002 < 0.005
        pred_genre = gate_genre_margin(candidates, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred_genre.genre, VideoGenre.UNKNOWN)

        # Category-aware gate compares against TUTORIAL (margin 0.030 >= 0.005) -> Accepted
        pred_cat = gate_category_aware_margin(candidates, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred_cat.genre, VideoGenre.PRODUCT_REVIEW)
        # Confidence must be the exact top genre score, uninflated
        self.assertEqual(pred_cat.confidence, 0.640)

    def test_different_category_genres_remain_competitors(self):
        # Sports highlight vs Challenge (social-entertainment) within 0.002
        candidates = [
            GenreCandidate(VideoGenre.SPORTS_HIGHLIGHT, 0.620),  # sports
            GenreCandidate(VideoGenre.CHALLENGE, 0.618),         # social-entertainment
            GenreCandidate(VideoGenre.SPORTS_COMMENTARY, 0.605), # sports
        ]

        # Different category competitor is at 0.618 -> margin is 0.002 < 0.005
        # Must be rejected by BOTH gates
        pred_genre = gate_genre_margin(candidates, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred_genre.genre, VideoGenre.UNKNOWN)

        pred_cat = gate_category_aware_margin(candidates, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred_cat.genre, VideoGenre.UNKNOWN)

    def test_confidence_remains_unchanged_no_score_inflation(self):
        candidates = [
            GenreCandidate(VideoGenre.SHORT_FILM, 0.634),
            GenreCandidate(VideoGenre.CINEMATIC_MONTAGE, 0.630),
            GenreCandidate(VideoGenre.GAMEPLAY, 0.610),
        ]
        pred = gate_category_aware_margin(candidates, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred.genre, VideoGenre.SHORT_FILM)
        # Score must remain 0.634, never boosted like support-rescue (which produced ~0.85)
        self.assertEqual(pred.confidence, 0.634)

    def test_min_score_threshold_preserved(self):
        # Margin is large (0.050), but score is below 0.60
        candidates = [
            GenreCandidate(VideoGenre.HOW_TO, 0.580),
            GenreCandidate(VideoGenre.GAMEPLAY, 0.530),
        ]
        pred = gate_category_aware_margin(candidates, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred.genre, VideoGenre.UNKNOWN)
        self.assertEqual(pred.confidence, 0.580)

    def test_min_margin_remains_005(self):
        # Margin across categories is exactly 0.004 (< 0.005) -> must reject
        candidates = [
            GenreCandidate(VideoGenre.HOW_TO, 0.620),
            GenreCandidate(VideoGenre.TECH_DEMO, 0.616),
        ]
        pred = gate_category_aware_margin(candidates, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred.genre, VideoGenre.UNKNOWN)

    def test_production_prompts_and_behavior_untouched(self):
        # Production descriptions dictionary is unchanged
        self.assertEqual(len(PROD_DESCRIPTIONS), 27)
        self.assertEqual(
            PROD_DESCRIPTIONS[VideoGenre.MEME],
            "internet meme images with reaction text overlays"
        )


if __name__ == "__main__":
    unittest.main()
