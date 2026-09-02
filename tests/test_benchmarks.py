from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_utils import (
    awkward_caption_ending,
    build_diagnostics,
    calculate_metrics,
    load_manifest,
    render_summary,
    render_video_report,
)


def _metadata() -> dict:
    return {
        "width": 1080,
        "height": 1920,
        "words": [
            {"text": "Look", "start": 0.0, "end": 0.05},
            {"text": "at", "start": 0.05, "end": 0.20},
            {"text": "the", "start": 0.20, "end": 0.40},
            {"text": "result", "start": 1.30, "end": 1.80},
        ],
        "captions": [
            {
                "text": "Look at the",
                "start": 0.0,
                "end": 0.40,
                "duration": 0.40,
                "word_count": 3,
                "words": ["Look", "at", "the"],
                "placement": "bottom-center",
                "placement_moved": False,
                "placement_changed_from_previous": False,
                "behind_subject": False,
            },
            {
                "text": "result",
                "start": 1.30,
                "end": 1.80,
                "duration": 0.50,
                "word_count": 1,
                "words": ["result"],
                "placement": "top-center",
                "placement_moved": True,
                "placement_changed_from_previous": True,
                "behind_subject": True,
            },
        ],
    }


class ManifestTests(unittest.TestCase):
    def test_manifest_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark_manifest.json"
            path.write_text(json.dumps({"videos": [{
                "id": "talking_head_01",
                "input": "benchmarks/inputs/talking_head_01.mp4",
                "category": "talking_head",
            }]}), encoding="utf-8")
            videos = load_manifest(path)

        self.assertEqual(videos[0]["id"], "talking_head_01")
        self.assertEqual(videos[0]["notes"], "")

    def test_manifest_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark_manifest.json"
            item = {"id": "same", "input": "one.mp4", "category": "talking_head"}
            path.write_text(json.dumps({"videos": [item, item]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_manifest(path)


class MetricTests(unittest.TestCase):
    def test_metric_calculations(self):
        metrics = calculate_metrics(_metadata())
        self.assertEqual(metrics["word_count"], 4)
        self.assertEqual(metrics["caption_count"], 2)
        self.assertEqual(metrics["average_words_per_caption"], 2.0)
        self.assertEqual(metrics["micro_caption_count"], 2)
        self.assertEqual(metrics["one_word_caption_count"], 1)
        self.assertEqual(metrics["placement_change_count"], 1)
        self.assertEqual(metrics["behind_subject_count"], 1)
        self.assertAlmostEqual(metrics["average_boundary_pause"], 0.9)

    def test_awkward_caption_ending_detection(self):
        self.assertTrue(awkward_caption_ending({"words": ["Look", "the,"]}))
        self.assertFalse(awkward_caption_ending({"words": ["Look", "there."]}))

    def test_one_word_and_micro_caption_diagnostics(self):
        findings = build_diagnostics(_metadata())
        self.assertTrue(any("one-word caption" in item for item in findings["chunking"]))
        self.assertTrue(any("flash too quickly" in item for item in findings["timing"]))
        self.assertTrue(any("unusually long" in item for item in findings["timing"]))


class ReportTests(unittest.TestCase):
    def test_report_generation(self):
        video = {"id": "sample", "category": "talking_head", "notes": "test"}
        report = render_video_report(video, _metadata(), veed_available=False)
        summary = render_summary([{
            "id": "sample",
            "category": "talking_head",
            "metrics": calculate_metrics(_metadata()),
            "veed_available": False,
        }])

        self.assertIn("## Human review against Veed", report)
        self.assertIn("| Timing | /10 | /10 | |", report)
        self.assertIn("## Overall Veed Gap Analysis", summary)
        self.assertIn("| sample | talking_head | 4 | 2 |", summary)


if __name__ == "__main__":
    unittest.main()
