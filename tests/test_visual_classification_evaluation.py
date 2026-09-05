import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_visual_classification import analyze_results, load_manifest


def prediction(genre, category, score=.7, evidence=()):
    return {"genre": genre, "category": category, "score": score, "evidence": evidence}


class VisualClassificationEvaluationTests(unittest.TestCase):
    def test_manifest_accepts_multiple_same_category_genres_and_notes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"samples": [{
                "id": "product", "video": "missing.mp4",
                "expected_category": "product-tech",
                "expected_genres": ["product-review", "tech-demo"],
                "notes": "overlapping product intent",
            }]}), encoding="utf-8")
            samples = load_manifest(path)
        self.assertEqual([genre.value for genre in samples[0]["expected_genres"]],
                         ["product-review", "tech-demo"])
        self.assertEqual(samples[0]["notes"], "overlapping product intent")

    def test_manifest_rejects_duplicate_ids_and_cross_category_genres(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"samples": [{
                "id": "mixed", "video": "missing.mp4",
                "expected_category": "product-tech",
                "expected_genres": ["product-review", "podcast"],
            }]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_analysis_separates_disagreements_unknowns_and_scores(self):
        rows = [
            {
                "id": "same-category", "expected_genres": ["product-review", "tech-demo"],
                "expected_category": "product-tech",
                "transcript": prediction("tech-demo", "product-tech", .8),
                "visual": prediction("product-review", "product-tech", .7),
                "fused": prediction("tech-demo", "product-tech", .85),
            },
            {
                "id": "visual-wins", "expected_genres": ["podcast"],
                "expected_category": "podcast-interview",
                "transcript": prediction("commentary", "talking-head", .65),
                "visual": prediction("podcast", "podcast-interview", .7),
                "fused": prediction("unknown", "other", .25, ("fusion:signals disagree",)),
            },
        ]
        summary = analyze_results(rows)
        self.assertEqual(summary["same_category_genre_disagreements"], ["same-category"])
        self.assertEqual(summary["disagreement_counts"]["total"], 1)
        self.assertEqual(summary["disagreement_counts"]["visual_wins"], 1)
        self.assertEqual(summary["disagreement_counts"]["fusion_made_worse"], 1)
        self.assertEqual(len(summary["unknown_cases"]), 1)
        self.assertEqual(summary["modes"]["visual"]["category_accuracy"], 1.0)
        self.assertEqual(summary["modes"]["transcript"]["scores"]["correct"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
