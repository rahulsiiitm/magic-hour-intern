"""Semantic transcript preparation, provider boundary, and hybrid behavior."""

import unittest

from magic_hour_subtitles._1_understanding.content_classification import (
    GenreCandidate,
    GenrePrediction,
    HeuristicTranscriptGenreClassifier,
    VideoGenre,
)
from magic_hour_subtitles.core.models import Word
from magic_hour_subtitles._1_understanding.semantic_genre import (
    HybridTranscriptGenreClassifier,
    SemanticTranscriptGenreClassifier,
    prepare_semantic_transcript,
)


class FakeSemanticModel:
    def __init__(self, candidates=None, error=None):
        self.candidates = candidates
        self.error = error

    def classify(self, transcript, allowed_genres):
        if self.error:
            raise self.error
        return self.candidates


class StubClassifier:
    def __init__(self, prediction=None, error=None):
        self.prediction = prediction
        self.error = error

    def classify(self, _words):
        if self.error:
            raise self.error
        return self.prediction


class SemanticPreparationTests(unittest.TestCase):
    def test_words_are_joined_without_retranscription(self):
        words = [Word("Open", 0, .2), Word("settings,", .2, .4), Word("then", .4, .6)]
        self.assertEqual(prepare_semantic_transcript(words), "Open settings, then")
        self.assertEqual(prepare_semantic_transcript("  already   normalized "), "already normalized")
        self.assertEqual(prepare_semantic_transcript([]), "")

    def test_long_sampling_preserves_beginning_middle_and_end(self):
        text = " ".join(f"word{index}" for index in range(30))
        first = prepare_semantic_transcript(text, max_words=9)
        self.assertEqual(first, prepare_semantic_transcript(text, max_words=9))
        self.assertTrue(first.startswith("word0 word1 word2 [middle]"))
        self.assertIn("word13 word14 word15", first)
        self.assertTrue(first.endswith("word27 word28 word29"))


class SemanticClassifierTests(unittest.TestCase):
    def test_valid_candidates_are_sorted_and_exposed(self):
        model = FakeSemanticModel((
            GenreCandidate(VideoGenre.TECH_DEMO, .66),
            GenreCandidate(VideoGenre.PRODUCT_REVIEW, .82),
            GenreCandidate(VideoGenre.COMPARISON, .63),
        ))
        result = SemanticTranscriptGenreClassifier(model).classify("A meaningful transcript")
        self.assertIs(result.genre, VideoGenre.PRODUCT_REVIEW)
        self.assertEqual([item.genre for item in result.candidates], [
            VideoGenre.PRODUCT_REVIEW, VideoGenre.TECH_DEMO, VideoGenre.COMPARISON,
        ])

    def test_weak_or_ambiguous_response_returns_unknown(self):
        model = FakeSemanticModel((
            GenreCandidate(VideoGenre.COMEDY, .62),
            GenreCandidate(VideoGenre.SOCIAL_SKIT, .615),
        ))
        result = SemanticTranscriptGenreClassifier(model).classify("This is crazy")
        self.assertIs(result.genre, VideoGenre.UNKNOWN)
        self.assertLess(result.confidence, .60)

    def test_invalid_provider_response_is_safe(self):
        fallback = HeuristicTranscriptGenreClassifier()
        classifier = SemanticTranscriptGenreClassifier(
            FakeSemanticModel(({"genre": "tutorial"},)), fallback=fallback,
        )
        result = classifier.classify("laptop OLED review")
        self.assertIs(result.genre, VideoGenre.PRODUCT_REVIEW)
        self.assertIn("fallback:heuristic", result.evidence)

    def test_provider_exception_falls_back(self):
        classifier = SemanticTranscriptGenreClassifier(
            FakeSemanticModel(error=RuntimeError("offline")),
            fallback=HeuristicTranscriptGenreClassifier(),
        )
        result = classifier.classify("game match boss ranked")
        self.assertIs(result.genre, VideoGenre.GAMEPLAY)
        self.assertIn("fallback:heuristic", result.evidence)


class HybridClassifierTests(unittest.TestCase):
    def test_agreement_increases_score(self):
        semantic_prediction = GenrePrediction(VideoGenre.TECH_DEMO, .70)
        heuristic_prediction = GenrePrediction(VideoGenre.TECH_DEMO, .80)
        result = HybridTranscriptGenreClassifier(
            StubClassifier(semantic_prediction), StubClassifier(heuristic_prediction),
        ).classify("text")
        self.assertIs(result.genre, VideoGenre.TECH_DEMO)
        self.assertGreater(result.confidence, .725)

    def test_semantic_overrides_weak_heuristic(self):
        semantic_prediction = GenrePrediction(VideoGenre.COMMENTARY, .78)
        heuristic_prediction = GenrePrediction(VideoGenre.UNKNOWN, .18)
        result = HybridTranscriptGenreClassifier(
            StubClassifier(semantic_prediction), StubClassifier(heuristic_prediction),
        ).classify("text")
        self.assertIs(result.genre, VideoGenre.COMMENTARY)
        self.assertEqual(result.confidence, .78)

    def test_cross_category_disagreement_reduces_score(self):
        semantic_prediction = GenrePrediction(VideoGenre.PRODUCT_REVIEW, .80)
        heuristic_prediction = GenrePrediction(VideoGenre.GAMEPLAY, .80)
        result = HybridTranscriptGenreClassifier(
            StubClassifier(semantic_prediction), StubClassifier(heuristic_prediction),
        ).classify("text")
        self.assertIs(result.genre, VideoGenre.PRODUCT_REVIEW)
        self.assertAlmostEqual(result.confidence, .65)

    def test_semantic_exception_uses_heuristic(self):
        heuristic_prediction = GenrePrediction(VideoGenre.GAMEPLAY, .76)
        result = HybridTranscriptGenreClassifier(
            StubClassifier(error=RuntimeError("missing")),
            StubClassifier(heuristic_prediction),
        ).classify("text")
        self.assertIs(result.genre, VideoGenre.GAMEPLAY)
        self.assertEqual(result.confidence, .76)
        self.assertIn("fallback:heuristic", result.evidence)


if __name__ == "__main__":
    unittest.main()
