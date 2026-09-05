import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from magic_hour_subtitles.content_classification import VideoGenre
from magic_hour_subtitles.style_profiles import ContentCategory
from scripts.evaluate_visual_classification import (
    analyze_by_split, analyze_results, coverage_statistics, evaluate, load_manifest, transcribe_video,
)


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
                "split": "dev", "label_confidence": "moderate",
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
                "split": "dev", "label_confidence": "clear",
            }]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_manifest_rejects_duplicate_paths_and_file_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "first.mp4"
            second = root / "second.mp4"
            first.write_bytes(b"same-video")
            second.write_bytes(b"same-video")
            base = {
                "expected_category": "other", "expected_genres": ["unknown"],
                "split": "dev", "label_confidence": "clear",
            }
            path = root / "manifest.json"
            path.write_text(json.dumps({"samples": [
                {**base, "id": "first", "video": first.name},
                {**base, "id": "second", "video": second.name},
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate video content"):
                load_manifest(path)

    def test_manifest_requires_valid_split_and_label_confidence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"samples": [{
                "id": "bad", "video": "missing.mp4", "expected_category": "other",
                "expected_genres": ["unknown"], "split": "training",
                "label_confidence": "certain",
            }]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "split"):
                load_manifest(path)

    def test_coverage_statistics_separates_dev_and_holdout(self):
        samples = (
            {"split": "dev", "expected_category_value": ContentCategory.PRODUCT_TECH,
             "expected_genres": (VideoGenre.TECH_DEMO,), "label_confidence": "clear"},
            {"split": "holdout", "expected_category_value": ContentCategory.SPORTS,
             "expected_genres": (VideoGenre.SPORTS_HIGHLIGHT,), "label_confidence": "moderate"},
        )
        coverage = coverage_statistics(samples)
        self.assertEqual(coverage["dev"]["total"], 1)
        self.assertEqual(coverage["holdout"]["categories"], {"sports": 1})
        self.assertEqual(coverage["all"]["total"], 2)

    def test_split_specific_metrics_use_only_their_partition(self):
        rows = [
            {"id": "dev", "split": "dev", "expected_genres": ["tech-demo"],
             "expected_category": "product-tech",
             "transcript": prediction("tech-demo", "product-tech"),
             "visual": prediction("tech-demo", "product-tech"),
             "fused": prediction("tech-demo", "product-tech")},
            {"id": "holdout", "split": "holdout", "expected_genres": ["gameplay"],
             "expected_category": "gaming-stream",
             "transcript": prediction("unknown", "other", 0),
             "visual": prediction("unknown", "other", 0),
             "fused": prediction("unknown", "other", 0)},
        ]
        summaries = analyze_by_split(rows)
        self.assertEqual(summaries["dev"]["modes"]["fused"]["category_accuracy"], 1.0)
        self.assertEqual(summaries["holdout"]["modes"]["fused"]["category_accuracy"], 0.0)

    def test_silent_video_transcription_failure_becomes_empty_transcript(self):
        class SilentVideoModel:
            def transcribe(self, *_args, **_kwargs):
                raise IndexError("no audio stream")

        text, error = transcribe_video(SilentVideoModel(), Path("silent.mp4"))
        self.assertEqual(text, "")
        self.assertEqual(error, "IndexError: no audio stream")

    def test_missing_video_is_reported_and_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"samples": [{
                "id": "missing", "video": "missing.mp4", "expected_category": "other",
                "expected_genres": ["unknown"], "split": "holdout",
                "label_confidence": "clear",
            }]}), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                rows = evaluate(path)
        self.assertEqual(rows, [])
        self.assertIn("SKIP missing: missing video", output.getvalue())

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
