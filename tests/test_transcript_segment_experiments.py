import inspect
import unittest
from pathlib import Path

from magic_hour_subtitles.content_classification import (
    MIN_CONTENT_CONFIDENCE,
    GenreCandidate,
    HeuristicTranscriptGenreClassifier,
    VideoGenre,
)
from magic_hour_subtitles.semantic_genre import (
    SEMANTIC_GENRES,
    SemanticTranscriptGenreClassifier,
    TransformersEmbeddingGenreModel,
)
from scripts.transcript_description_experiments import (
    MINILM_CHECKPOINT,
    TRANSCRIPT_MIN_MARGIN,
    TRANSCRIPT_MIN_SCORE,
)
from scripts.transcript_segment_experiments import (
    SEGMENT_TOP_K,
    aggregate_segment_candidates,
    usable_segments,
)


def ranking(target_score):
    return tuple(
        GenreCandidate(genre, target_score if genre is VideoGenre.INTERVIEW else 0.10)
        for genre in SEMANTIC_GENRES
    )


class TranscriptSegmentAggregationTests(unittest.TestCase):
    def test_empty_and_noise_only_segments_are_removed(self):
        self.assertEqual(usable_segments(("", "   ", "...", "hello   there")), ("hello there",))
        self.assertEqual(aggregate_segment_candidates((), "segment-max"), ())

    def test_single_segment_is_equivalent_for_every_aggregation(self):
        source = ranking(0.73)
        expected = {candidate.genre: candidate.score for candidate in source}
        for method in ("segment-max", "segment-top-k-mean", "segment-mean"):
            actual = {candidate.genre: candidate.score for candidate in aggregate_segment_candidates((source,), method)}
            self.assertEqual(actual, expected)

    def test_max_aggregation(self):
        result = aggregate_segment_candidates((ranking(0.20), ranking(0.80), ranking(0.50)), "segment-max")
        scores = {candidate.genre: candidate.score for candidate in result}
        self.assertEqual(scores[VideoGenre.INTERVIEW], 0.80)

    def test_mean_aggregation(self):
        result = aggregate_segment_candidates((ranking(0.20), ranking(0.80), ranking(0.50)), "segment-mean")
        scores = {candidate.genre: candidate.score for candidate in result}
        self.assertAlmostEqual(scores[VideoGenre.INTERVIEW], 0.50)

    def test_top_k_mean_uses_fixed_three_and_available_segments(self):
        self.assertEqual(SEGMENT_TOP_K, 3)
        values = (ranking(0.10), ranking(0.40), ranking(0.70), ranking(0.90))
        result = aggregate_segment_candidates(values, "segment-top-k-mean")
        scores = {candidate.genre: candidate.score for candidate in result}
        self.assertAlmostEqual(scores[VideoGenre.INTERVIEW], (0.90 + 0.70 + 0.40) / 3)

    def test_aggregations_never_exceed_strongest_segment(self):
        values = (ranking(0.20), ranking(0.80), ranking(0.50), ranking(0.60))
        for method in ("segment-max", "segment-top-k-mean", "segment-mean"):
            result = aggregate_segment_candidates(values, method)
            scores = {candidate.genre: candidate.score for candidate in result}
            self.assertLessEqual(scores[VideoGenre.INTERVIEW], 0.80)

    def test_production_package_does_not_import_segment_experiment(self):
        package = Path(__file__).resolve().parents[1] / "magic_hour_subtitles"
        offenders = [
            path.name for path in package.glob("*.py")
            if "transcript_segment_experiments" in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [])

    def test_threshold_margin_model_and_heuristic_are_unchanged(self):
        self.assertEqual(MIN_CONTENT_CONFIDENCE, 0.60)
        self.assertEqual(TRANSCRIPT_MIN_SCORE, 0.60)
        self.assertEqual(TRANSCRIPT_MIN_MARGIN, 0.012)
        self.assertEqual(
            inspect.signature(SemanticTranscriptGenreClassifier).parameters["min_score"].default,
            TRANSCRIPT_MIN_SCORE,
        )
        self.assertEqual(
            inspect.signature(SemanticTranscriptGenreClassifier).parameters["min_margin"].default,
            TRANSCRIPT_MIN_MARGIN,
        )
        self.assertEqual(
            inspect.signature(TransformersEmbeddingGenreModel).parameters["model_name"].default,
            MINILM_CHECKPOINT,
        )
        prediction = HeuristicTranscriptGenreClassifier().classify(
            "welcome guest to the podcast tell us what do you think"
        )
        self.assertEqual((prediction.genre, prediction.confidence), (VideoGenre.PODCAST, 0.95))


if __name__ == "__main__":
    unittest.main()
