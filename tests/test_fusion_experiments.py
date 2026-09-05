import unittest

from magic_hour_subtitles.content_classification import GenreCandidate, GenreFusion, GenrePrediction, VideoGenre
from magic_hour_subtitles.style_profiles import ContentCategory
from scripts.classification_fusion_experiments import (
    Aggregation, FusionStrategy, aggregate_category_scores, run_strategy,
)


class FusionExperimentTests(unittest.TestCase):
    def test_category_max_top_k_and_normalized_support(self):
        candidates = (
            GenreCandidate(VideoGenre.PRODUCT_REVIEW, .64),
            GenreCandidate(VideoGenre.TECH_DEMO, .62),
            GenreCandidate(VideoGenre.GAMEPLAY, .65),
        )
        maximum = aggregate_category_scores(candidates, Aggregation.MAX)
        pooled = aggregate_category_scores(candidates, Aggregation.TOP_K_MEAN)
        support = aggregate_category_scores(candidates, Aggregation.NORMALIZED_SUM)
        self.assertEqual(maximum[ContentCategory.PRODUCT_TECH], .64)
        self.assertAlmostEqual(pooled[ContentCategory.PRODUCT_TECH], .63)
        self.assertGreater(support[ContentCategory.PRODUCT_TECH], maximum[ContentCategory.PRODUCT_TECH])

    def test_unknown_is_not_category_evidence(self):
        scores = aggregate_category_scores(
            (GenreCandidate(VideoGenre.UNKNOWN, .9),), Aggregation.MAX,
        )
        self.assertEqual(scores, {})
        unknown = GenrePrediction(VideoGenre.UNKNOWN, 0)
        for strategy in FusionStrategy:
            self.assertIs(run_strategy(strategy, unknown, unknown).genre, VideoGenre.UNKNOWN)

    def test_same_category_support_rescue_and_soft_disagreement(self):
        unknown = GenrePrediction(VideoGenre.UNKNOWN, 0)
        visual = GenrePrediction(VideoGenre.UNKNOWN, 0, candidates=(
            GenreCandidate(VideoGenre.MEME, .623),
            GenreCandidate(VideoGenre.GAMING_STREAM, .622),
            GenreCandidate(VideoGenre.GAMEPLAY, .618),
        ))
        rescued = run_strategy(FusionStrategy.SUPPORT_RESCUE, unknown, visual)
        self.assertIs(rescued.category, ContentCategory.GAMING_STREAM)

        transcript = GenrePrediction(VideoGenre.PERSONAL_STORY, .624)
        podcast = GenrePrediction(VideoGenre.PODCAST, .632)
        softened = run_strategy(FusionStrategy.SOFT_DISAGREEMENT, transcript, podcast)
        self.assertIs(softened.category, ContentCategory.PODCAST_INTERVIEW)
        self.assertAlmostEqual(softened.confidence, .602)

        same_category = GenrePrediction(VideoGenre.TECH_DEMO, .7)
        supporting = GenrePrediction(VideoGenre.PRODUCT_REVIEW, .7)
        self.assertEqual(
            run_strategy(FusionStrategy.SOFT_DISAGREEMENT, same_category, supporting),
            GenreFusion().fuse(same_category, supporting),
        )

    def test_experiments_are_deterministic_and_do_not_change_runtime_fusion(self):
        transcript = GenrePrediction(VideoGenre.TECH_DEMO, .8)
        visual = GenrePrediction(VideoGenre.GAMEPLAY, .8)
        before = GenreFusion().fuse(transcript, visual)
        first = [run_strategy(strategy, transcript, visual) for strategy in FusionStrategy]
        second = [run_strategy(strategy, transcript, visual) for strategy in FusionStrategy]
        after = GenreFusion().fuse(transcript, visual)
        self.assertEqual(first, second)
        self.assertEqual(before, after)
        self.assertIs(after.genre, VideoGenre.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
