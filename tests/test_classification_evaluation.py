"""Classification manifest parsing and metric calculation."""

import json
import tempfile
import unittest
from pathlib import Path

from magic_hour_subtitles._1_understanding.classification_evaluation import (
    evaluate_classifier,
    load_classification_manifest,
)
from magic_hour_subtitles._1_understanding.content_classification import GenrePrediction, VideoGenre


class LookupClassifier:
    def classify(self, transcript):
        return GenrePrediction(VideoGenre(transcript), .8)


class ClassificationEvaluationTests(unittest.TestCase):
    def _manifest(self, directory, samples):
        path = Path(directory) / "manifest.json"
        path.write_text(json.dumps({"samples": samples}), encoding="utf-8")
        return path

    def test_manifest_parsing_and_expected_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._manifest(temp, [{
                "id": "one",
                "transcript": "product-review",
                "expected_genre": "product-review",
                "expected_category": "product-tech",
            }])
            samples = load_classification_manifest(path)
            self.assertEqual(len(samples), 1)
            self.assertIs(samples[0].expected_genre, VideoGenre.PRODUCT_REVIEW)

    def test_invalid_genre_category_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._manifest(temp, [{
                "id": "bad",
                "transcript": "product-review",
                "expected_genre": "product-review",
                "expected_category": "sports",
            }])
            with self.assertRaises(ValueError):
                load_classification_manifest(path)

    def test_accuracy_and_unknown_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._manifest(temp, [
                {"id":"one", "transcript":"product-review", "expected_genre":"product-review", "expected_category":"product-tech"},
                {"id":"two", "transcript":"tech-demo", "expected_genre":"product-review", "expected_category":"product-tech"},
                {"id":"three", "transcript":"unknown", "expected_genre":"commentary", "expected_category":"talking-head"},
                {"id":"four", "transcript":"unknown", "expected_genre":"unknown", "expected_category":"other"},
            ])
            metrics = evaluate_classifier(LookupClassifier(), load_classification_manifest(path))
            self.assertEqual(metrics.total, 4)
            self.assertEqual(metrics.genre_accuracy, .5)
            self.assertEqual(metrics.category_accuracy, .75)
            self.assertEqual(metrics.unknown_rate, .5)
            self.assertTrue(metrics.confusions)


if __name__ == "__main__":
    unittest.main()
