import inspect
import json
import unittest
from pathlib import Path

from magic_hour_subtitles.content_classification import (
    MIN_CONTENT_CONFIDENCE,
    GenreCandidate,
    HeuristicTranscriptGenreClassifier,
    VideoGenre,
)
from magic_hour_subtitles.semantic_genre import (
    GENRE_DESCRIPTIONS,
    SEMANTIC_GENRES,
    SemanticTranscriptGenreClassifier,
    TransformersEmbeddingGenreModel,
)
from scripts.evaluate_transcript_descriptions import build_report, serialize_report
from scripts.transcript_description_experiments import (
    MINILM_CHECKPOINT,
    TRANSCRIPT_DESCRIPTION_V2,
    TRANSCRIPT_MIN_SCORE,
    DescriptionSetSemanticModel,
    build_experiment_classifiers,
    evaluate_transcript_sample,
)
from magic_hour_subtitles.style_profiles import ContentCategory


class FakeEngine:
    def rank(self, transcript, allowed_genres, descriptions):
        preferred = (
            VideoGenre.INTERVIEW
            if descriptions is not GENRE_DESCRIPTIONS and "question" in descriptions[VideoGenre.INTERVIEW]
            else VideoGenre.COMMENTARY
        )
        ordered = [preferred] + [genre for genre in allowed_genres if genre is not preferred]
        return tuple(
            GenreCandidate(genre, max(0.0, 0.70 - index * 0.01))
            for index, genre in enumerate(ordered)
        )


class TranscriptDescriptionIsolationTests(unittest.TestCase):
    def test_v2_covers_complete_semantic_taxonomy(self):
        self.assertEqual(set(TRANSCRIPT_DESCRIPTION_V2), set(SEMANTIC_GENRES))
        self.assertNotIn(VideoGenre.UNKNOWN, TRANSCRIPT_DESCRIPTION_V2)

    def test_production_and_experimental_mappings_are_isolated(self):
        self.assertIsNot(TRANSCRIPT_DESCRIPTION_V2, GENRE_DESCRIPTIONS)
        self.assertNotEqual(TRANSCRIPT_DESCRIPTION_V2, GENRE_DESCRIPTIONS)
        before = dict(GENRE_DESCRIPTIONS)
        original = TRANSCRIPT_DESCRIPTION_V2[VideoGenre.INTERVIEW]
        try:
            TRANSCRIPT_DESCRIPTION_V2[VideoGenre.INTERVIEW] = "temporary test value"
            self.assertEqual(GENRE_DESCRIPTIONS, before)
        finally:
            TRANSCRIPT_DESCRIPTION_V2[VideoGenre.INTERVIEW] = original

    def test_production_package_does_not_import_experiment(self):
        package = Path(__file__).resolve().parents[1] / "magic_hour_subtitles"
        offenders = [
            path.name for path in package.glob("*.py")
            if "transcript_description_experiments" in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [])

    def test_threshold_and_model_checkpoint_match_unchanged_production_defaults(self):
        self.assertEqual(MIN_CONTENT_CONFIDENCE, 0.60)
        self.assertEqual(TRANSCRIPT_MIN_SCORE, 0.60)
        semantic_default = inspect.signature(SemanticTranscriptGenreClassifier).parameters["min_score"].default
        model_default = inspect.signature(TransformersEmbeddingGenreModel).parameters["model_name"].default
        self.assertEqual(semantic_default, 0.60)
        self.assertEqual(model_default, MINILM_CHECKPOINT)

    def test_heuristic_behavior_snapshot_is_unchanged(self):
        classifier = HeuristicTranscriptGenreClassifier()
        podcast = classifier.classify("welcome guest to the podcast tell us what do you think")
        empty_signal = classifier.classify("ordinary unrelated words")
        self.assertEqual(podcast.genre, VideoGenre.PODCAST)
        self.assertEqual(podcast.confidence, 0.95)
        self.assertEqual(empty_signal.genre, VideoGenre.UNKNOWN)
        self.assertEqual(empty_signal.confidence, 0.0)

    def test_configurations_use_same_semantic_and_hybrid_policies(self):
        semantic, hybrid = build_experiment_classifiers(FakeEngine())
        self.assertEqual(semantic["production"].min_score, semantic["v2"].min_score)
        self.assertEqual(semantic["production"].min_margin, semantic["v2"].min_margin)
        self.assertEqual(hybrid["production"].semantic_weight, hybrid["v2"].semantic_weight)

    def test_deterministic_row_and_report_serialization(self):
        semantic, hybrid = build_experiment_classifiers(FakeEngine())
        sample = {
            "id": "sample",
            "video": "sample.mp4",
            "split": "dev",
            "expected_genres": (VideoGenre.INTERVIEW,),
            "expected_category_value": ContentCategory.PODCAST_INTERVIEW,
            "speech_availability": "normal",
        }
        row = evaluate_transcript_sample(sample, "A question and answer exchange", semantic, hybrid)
        report = build_report(
            [row], [], [], "manifest.json", evaluated_at="2026-01-01T00:00:00+00:00",
            fusion_report_path=Path("missing-fusion-report.json"),
        )
        first = serialize_report(report)
        second = serialize_report(report)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["run"]["final_holdout_inference"], False)


if __name__ == "__main__":
    unittest.main()
