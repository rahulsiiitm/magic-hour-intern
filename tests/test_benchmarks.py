from __future__ import annotations

import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.diagnostics.check_benchmark_environment import check_import, is_virtual_environment
from scripts.benchmark.evaluate_benchmarks import evaluate
from scripts.benchmark.evaluate_production_speech import score_word_timings
from scripts.benchmark.generate_reference_outputs import generate
from scripts.benchmark.utils import (
    awkward_caption_ending,
    build_diagnostics,
    calculate_metrics,
    load_manifest,
    render_summary,
    render_video_report,
    select_videos,
)


def test_word_timing_benchmark_resolves_repeated_occurrences_and_reports_coverage():
    ref = [dict(word=w, start=s) for w, s in [('Watch', 21.86), ('Me', 22.78), ('Watch', 23.88), ('Me', 25.18)]]
    hyp = [dict(word=w, start=s) for w, s in [('Watch.', 23.9), ('Me!', 25.2), ('noise', 26.)]]
    report = score_word_timings(ref, hyp)
    assert report['matched_words'] == 2
    assert report['within_100ms'] == 2
    assert report['percent_reference_within_100ms'] == 50.
    assert report['hallucinated_words'] == 1
    assert report['missed_words'] == 2
    assert report['matches'][0]['reference_start'] == 23.88
    assert abs(report['median_absolute_error_ms'] - 20.) < 1e-6


def test_word_timing_benchmark_counts_substitutions_and_absolute_error():
    report = score_word_timings([dict(word='voice', start=1.), dict(word='real', start=2.)],
                               [dict(word='voice', start=1.3), dict(word='fake', start=2.)])
    assert report['hallucinated_words'] == report['missed_words'] == 1
    assert report['within_100ms'] == 0
    assert abs(report['median_absolute_error_ms'] - 300.) < 1e-6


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

    def test_video_id_filtering_rejects_unknown_id_before_work(self):
        videos = [
            {"id": "one", "input": "one.mp4", "category": "talking_head", "notes": ""},
            {"id": "two", "input": "two.mp4", "category": "fast_speech", "notes": ""},
        ]
        self.assertEqual(select_videos(videos, {"two"}), [videos[1]])
        with self.assertRaisesRegex(ValueError, "Available ids: one, two"):
            select_videos(videos, {"missing"})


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


class EnvironmentHelperTests(unittest.TestCase):
    def test_virtual_environment_detection(self):
        self.assertTrue(is_virtual_environment(
            prefix="/venv", base_prefix="/python", environ={}
        ))
        self.assertTrue(is_virtual_environment(
            prefix="/python", base_prefix="/python", environ={"CONDA_PREFIX": "/conda"}
        ))
        self.assertFalse(is_virtual_environment(
            prefix="/python", base_prefix="/python", environ={}
        ))

    def test_import_check_reports_success_and_failure(self):
        result, module = check_import(
            "example", "Example", importer=lambda _name: SimpleNamespace(__version__="1.2")
        )
        self.assertEqual(result.level, "OK")
        self.assertIn("1.2", result.message)
        self.assertIsNotNone(module)

        def fail(_name):
            raise ImportError("not installed")

        result, module = check_import("missing", "Missing", importer=fail)
        self.assertEqual(result.level, "ERROR")
        self.assertIsNone(module)


class ScriptBehaviorTests(unittest.TestCase):
    @staticmethod
    def _write_manifest(root: Path, video_ids: tuple[str, ...]) -> Path:
        benchmark_dir = root / "benchmarks"
        (benchmark_dir / "inputs").mkdir(parents=True)
        videos = []
        for video_id in video_ids:
            videos.append({
                "id": video_id,
                "input": f"benchmarks/inputs/{video_id}.mp4",
                "category": "talking_head",
                "notes": "",
            })
        path = benchmark_dir / "benchmark_manifest.json"
        path.write_text(json.dumps({"videos": videos}), encoding="utf-8")
        return path

    @patch("scripts.benchmark.generate_reference_outputs.run_pipeline")
    @patch("scripts.benchmark.generate_reference_outputs.build_config")
    def test_dry_run_does_not_load_pipeline_and_honors_video_filter(
        self, build_config, run_pipeline
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self._write_manifest(root, ("one", "two"))
            for video_id in ("one", "two"):
                (root / "benchmarks" / "inputs" / f"{video_id}.mp4").write_bytes(b"video")
            output = io.StringIO()
            with redirect_stdout(output):
                result = generate(manifest, {"two"}, dry_run=True)

        self.assertEqual(result, 0)
        self.assertIn("[DRY RUN] two", output.getvalue())
        self.assertNotIn("[DRY RUN] one", output.getvalue())
        build_config.assert_not_called()
        run_pipeline.assert_not_called()

    @patch("scripts.benchmark.generate_reference_outputs.run_pipeline", side_effect=RuntimeError("boom"))
    @patch("scripts.benchmark.generate_reference_outputs.build_config")
    def test_failed_baseline_preserves_existing_output(self, build_config, _run_pipeline):
        build_config.return_value = (SimpleNamespace(), SimpleNamespace())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self._write_manifest(root, ("one",))
            (root / "benchmarks" / "inputs" / "one.mp4").write_bytes(b"input")
            output_path = root / "benchmarks" / "baseline_outputs" / "one.mp4"
            output_path.parent.mkdir()
            output_path.write_bytes(b"successful-output")

            with self.assertRaisesRegex(RuntimeError, "Existing successful outputs were preserved"):
                generate(manifest)

            self.assertEqual(output_path.read_bytes(), b"successful-output")

    @patch("scripts.benchmark.evaluate_benchmarks.create_comparison_video")
    def test_missing_veed_output_warns_without_failing(self, create_comparison):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self._write_manifest(root, ("one",))
            metadata_dir = root / "benchmarks" / "metadata"
            metadata_dir.mkdir()
            (metadata_dir / "one_baseline.json").write_text(
                json.dumps(_metadata()), encoding="utf-8"
            )
            baseline_dir = root / "benchmarks" / "baseline_outputs"
            baseline_dir.mkdir()
            (baseline_dir / "one.mp4").write_bytes(b"baseline")
            output = io.StringIO()
            with redirect_stdout(output):
                result = evaluate(
                    manifest, comparison_videos=True, selected_ids={"one"}
                )

            self.assertTrue((root / "benchmarks" / "reports" / "one.md").is_file())

        self.assertEqual(result, 0)
        self.assertIn("Veed output not found", output.getvalue())
        self.assertIn("comparison skipped; Veed MP4 missing", output.getvalue())
        create_comparison.assert_not_called()


if __name__ == "__main__":
    unittest.main()


def test_template_window_manifest_is_reproducible_and_self_consistent():
    """Template evaluation windows reference approved inputs with recorded identities."""
    from scripts.benchmark.evaluate_template_windows import MANIFEST, windows
    data, selected = windows(MANIFEST, None)
    ids = [w["id"] for w in selected]
    assert len(ids) == len(set(ids))
    assert data["cut"]["video"][data["cut"]["video"].index("-pix_fmt") + 1] == "yuv420p"
    for w in selected:
        assert w["source"].startswith("assets/inputs/")
        assert len(w["source_sha256"]) == 64 and len(w["window_sha256"]) == 64
        assert w["orientation"] in ("portrait", "landscape")
        for export in w.get("competitor_exports", ()):
            assert {"vendor", "path", "sha256", "offset_seconds"} <= export.keys()
    record = json.loads((MANIFEST.parents[2] / "evaluations/captions/redline_kinetic_rev8.json").read_text(encoding="utf-8"))
    assert record["template_id"] == "redline_kinetic" and record["revision"] == 8
    assert set(record["inputs"]["windows"]) == set(ids)


def test_stress_agreement_uses_exported_highlight_not_selector(tmp_path):
    from scripts.benchmark.evaluate_template_windows import accents
    from magic_hour_subtitles._2_speech.prominence import WordProminence
    from magic_hour_subtitles.core.models import SemanticFontRole
    folder = tmp_path / 'after'
    folder.mkdir()
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'windows': [{'id': 'clip', 'expected_stress': [
        {'phrase': 'Here brain.', 'words': ['brain'], 'annotation': 'frozen human label'}]}]}))
    args = SimpleNamespace(manifest=manifest,window=None,output=tmp_path,inputs=tmp_path/'inputs',labels=['after'])
    for highlighted, measured_winner, agreement in [(0, 1, False), (1, 0, True)]:
        (folder / 'clip.creative-plan.json').write_text(json.dumps({'captions': [{
            'words': ['Here', 'brain.'], 'word_starts': [0., .2],
            'word_ends': [.2, .4], 'primary_span': [highlighted]}]}))
        scores = tuple(WordProminence(i,t,.5,.5,.5,0.,SemanticFontRole.BASE,
            selected=i==measured_winner) for i,t in enumerate(['Here','brain.']))
        with patch('scripts.benchmark.evaluate_template_windows.media_sha256',return_value='source'), \
             patch('magic_hour_subtitles._2_speech.prominence.analyze_word_prominence',return_value=(scores,)):
            accents(args)
        report = json.loads((folder / 'accents_after.json').read_text())
        assert report['clip']['phrases'][0]['agreement']['after'] is agreement
        assert report['clip']['agreement']['after'] == int(agreement)


def test_stress_labels_reject_changed_phrase_identity(tmp_path):
    import pytest
    from scripts.benchmark.evaluate_template_windows import accents
    from magic_hour_subtitles._2_speech.prominence import WordProminence
    from magic_hour_subtitles.core.models import SemanticFontRole
    folder = tmp_path / 'after'
    folder.mkdir()
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'windows': [{'id': 'clip', 'expected_stress': [
        {'phrase': 'Different phrase.', 'words': ['phrase'], 'annotation': 'human label'}]}]}))
    (folder / 'clip.creative-plan.json').write_text(json.dumps({'captions': [{
        'words': ['brain.'], 'word_starts': [0.], 'word_ends': [.2], 'primary_span': [0]}]}))
    args = SimpleNamespace(manifest=manifest,window=None,output=tmp_path,inputs=tmp_path/'inputs',labels=['after'])
    scores = (WordProminence(0,'brain.',.5,.5,.5,0.,SemanticFontRole.BASE,selected=True),)
    with patch('scripts.benchmark.evaluate_template_windows.media_sha256',return_value='source'), \
         patch('magic_hour_subtitles._2_speech.prominence.analyze_word_prominence',return_value=(scores,)), \
         pytest.raises(ValueError,match='differs from its hand label'):
        accents(args)


def test_chunker_readability_scores_production_boundary_rules():
    from magic_hour_subtitles.core.models import Caption, Word
    from scripts.diagnostics.audit_chunkers import readability

    captions = [
        Caption([Word("Walk", 0., .3), Word("into", .3, .5), Word("the", .5, .6)]),   # weak end, brief
        Caption([Word("Of", 1., 1.4), Word("course.", 1.4, 2.2)]),                    # weak start
        Caption([Word("Absolutely-extraordinary-sentence-length", 3., 3.5)]),        # single, too fast
        Caption([Word("slow", 4., 10.)]),                                             # single, too long
    ]
    scores = readability(captions)
    assert scores["captions"] == 4
    assert (scores["weak_end"], scores["weak_start"], scores["single_word"]) == (1, 1, 2)
    assert (scores["too_brief"], scores["too_long"], scores["too_fast"]) == (2, 1, 2)
