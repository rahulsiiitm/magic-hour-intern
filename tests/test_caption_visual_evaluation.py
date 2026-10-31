from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    LayoutConfig,
    PipelineConfig,
    PipelineDiagnostics,
    Placement,
    PlacementPlan,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from scripts.benchmark.evaluate_caption_visuals import (
    RenderSpec,
    VisualSample,
    build_evaluation_config,
    discover_directory,
    discover_manifest,
    discover_single,
    failed_render_record,
    plan_renders,
    render_category_policy_summary,
    run_evaluation,
    serialize_diagnostics,
    write_review_sheet,
)


def _sample(path: Path, *, sample_id: str = "sample") -> VisualSample:
    return VisualSample(
        sample_id,
        path,
        expected_category=ContentCategory.TALKING_HEAD,
        split="dev",
    )


def _diagnostics(category: ContentCategory = ContentCategory.TALKING_HEAD) -> PipelineDiagnostics:
    from magic_hour_subtitles._3_creative.placement.placement import resolve_placement_preference
    from magic_hour_subtitles._3_creative.style.content_style_policies import resolve_caption_behavior_policy

    word = Word("hello", 0.0, 1.0)
    caption = Caption([word])
    caption_plan = CaptionPlan(
        caption,
        Tone.NEUTRAL,
        (),
        CaptionStyle("#fff", "#ff0", "#ff0"),
    )
    placement = Placement("bottom-center", 220, 280, 200, 40)
    placement_plan = PlacementPlan(
        caption_plan,
        placement,
        preferred_regions=("bottom-center", "lower-left"),
        anchor_retained=True,
    )
    policy = resolve_caption_behavior_policy(category)
    preference = resolve_placement_preference(policy)
    return PipelineDiagnostics(
        video_info=VideoInfo(640, 360, 30.0, 1.0),
        words=(word,),
        caption_plans=(caption_plan,),
        placement_plans=(placement_plan,),
        occlusion_decisions=(),
        resolved_style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=42),
        resolved_layout=LayoutConfig(margin_x=20, margin_y=20),
        processing_seconds=0.01,
        caption_behavior_policy=policy,
        content_category_source="manual",
        behavior_policy_source="category-policy",
        placement_source="category-policy",
        preferred_placement_regions=preference.preferred_regions,
        smart_placement_auto_enabled=preference.auto_smart_placement,
    )


class DiscoveryAndPlanningTests(unittest.TestCase):
    def test_single_video_and_deterministic_output_planning(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "My Clip.mp4"
            video.write_bytes(b"video")
            samples = discover_single(video)
            specs = plan_renders(samples, Path(directory) / "out")

        self.assertEqual(samples[0].id, "my-clip")
        self.assertEqual(
            [item.output_path.name for item in specs],
            ["control.mp4", "category-policy.mp4"],
        )

    def test_directory_discovery_is_sorted_and_ignores_non_video_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.webm").write_bytes(b"video")
            (root / "A.mp4").write_bytes(b"video")
            (root / "notes.txt").write_text("ignore", encoding="utf-8")
            samples = discover_directory(root)

        self.assertEqual([sample.id for sample in samples], ["a", "b"])

    def test_manifest_discovery_excludes_final_holdout_even_when_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"samples": [
                {"id": "dev", "video": "dev.mp4", "split": "dev"},
                {"id": "viewed", "video": "viewed.mp4", "split": "holdout"},
                {"id": "sealed", "video": "sealed.mp4", "split": "final-holdout"},
            ]}), encoding="utf-8")
            samples = discover_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "final-holdout visual rendering is sealed"):
                discover_manifest(manifest, selected_ids={"sealed"})

        self.assertEqual([sample.id for sample in samples], ["dev", "viewed"])

    def test_manifest_supports_legacy_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"videos": [{
                "id": "legacy",
                "input": "legacy.mp4",
                "category": "talking-head",
            }]}), encoding="utf-8")
            samples = discover_manifest(manifest)

        self.assertEqual(samples[0].expected_category, ContentCategory.TALKING_HEAD)

    def test_preview_categories_are_explicit_style_previews(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "input.mp4"
            specs = plan_renders(
                (_sample(video),),
                Path(directory) / "out",
                configurations=(),
                preview_categories=(
                    ContentCategory.PODCAST_INTERVIEW,
                    ContentCategory.SOCIAL_ENTERTAINMENT,
                ),
            )

        self.assertTrue(all(spec.style_preview for spec in specs))
        self.assertEqual(
            [spec.output_path.name for spec in specs],
            ["preview-podcast-interview.mp4", "preview-social-entertainment.mp4"],
        )


class ConfigurationTests(unittest.TestCase):
    @patch("scripts.benchmark.evaluate_caption_visuals.build_baseline_config")
    def test_forced_category_uses_existing_pipeline_override(self, build_baseline):
        config = PipelineConfig("in.mp4", "out.mp4", StyleConfig(), LayoutConfig(), ai_creative=False)
        build_baseline.return_value = (config, VideoInfo(640, 360, 30, 1))
        spec = RenderSpec(
            _sample(Path("in.mp4")),
            "category-policy",
            Path("out.mp4"),
            ContentCategory.CINEMATIC_STORY,
        )
        resolved, _ = build_evaluation_config(spec, CaptionStyleMode.DYNAMIC)

        self.assertEqual(resolved.content_category, ContentCategory.CINEMATIC_STORY)
        self.assertFalse(resolved.auto_classify_content)

    @patch("scripts.benchmark.evaluate_caption_visuals.build_baseline_config")
    def test_automatic_mode_preserves_normal_classification_routing(self, build_baseline):
        config = PipelineConfig("in.mp4", "out.mp4", StyleConfig(), LayoutConfig(), ai_creative=False)
        build_baseline.return_value = (config, VideoInfo(640, 360, 30, 1))
        spec = RenderSpec(_sample(Path("in.mp4")), "category-policy", Path("out.mp4"))
        resolved, _ = build_evaluation_config(spec, CaptionStyleMode.DYNAMIC)

        self.assertIsNone(resolved.content_category)
        self.assertTrue(resolved.auto_classify_content)

    @patch("scripts.benchmark.evaluate_caption_visuals.build_baseline_config")
    def test_control_disables_category_automation(self, build_baseline):
        config = PipelineConfig("in.mp4", "out.mp4", StyleConfig(), LayoutConfig(), ai_creative=False)
        build_baseline.return_value = (config, VideoInfo(640, 360, 30, 1))
        spec = RenderSpec(_sample(Path("in.mp4")), "control", Path("out.mp4"))
        resolved, _ = build_evaluation_config(spec, CaptionStyleMode.DYNAMIC)

        self.assertIsNone(resolved.content_category)
        self.assertFalse(resolved.auto_classify_content)
        self.assertFalse(resolved.smart_placement)
        self.assertFalse(resolved.behind_subject)


class ArtifactTests(unittest.TestCase):
    def test_diagnostics_serialization_and_blank_subjective_review_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = RenderSpec(
                _sample(root / "input.mp4"),
                "category-policy",
                root / "output.mp4",
                ContentCategory.TALKING_HEAD,
            )
            config = PipelineConfig(
                spec.sample.input_path,
                spec.output_path,
                StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=42),
                LayoutConfig(margin_x=20, margin_y=20),
                ai_creative=False, content_category=ContentCategory.TALKING_HEAD,
                caption_diagnostics=True,
            )
            record = serialize_diagnostics(spec, config, _diagnostics(), "")
            review_path = root / "review.csv"
            write_review_sheet(review_path, [record])
            with review_path.open(encoding="utf-8", newline="") as review_file:
                row = next(csv.DictReader(review_file))

        self.assertEqual(record["final_render_status"], "success")
        self.assertEqual(record["objective_statistics"]["placement_decision_count"], 1)
        self.assertEqual(record["objective_statistics"]["previous_anchor_retention_count"], 1)
        self.assertEqual(row["reviewer_readability_1_5"], "")
        self.assertEqual(row["reviewer_style_fit_1_5"], "")
        self.assertEqual(row["reviewer_notes"], "")

    def test_category_policy_summary_is_generated_for_every_category(self):
        summary = render_category_policy_summary()
        for category in ContentCategory:
            self.assertIn(f"| {category.value} |", summary)
        self.assertIn("Generated from the current CaptionBehaviorPolicy", summary)
        self.assertIn("Style-preview rows are artificial assignments", summary)

    def test_failed_render_is_recorded_cleanly(self):
        spec = RenderSpec(_sample(Path("missing.mp4")), "control", Path("out.mp4"))
        record = failed_render_record(spec, RuntimeError("render broke"))
        self.assertEqual(record["final_render_status"], "failed")
        self.assertIn("render broke", record["error"])

    @patch("scripts.benchmark.evaluate_caption_visuals.create_comparison_video", side_effect=OSError("ffmpeg absent"))
    @patch("scripts.benchmark.evaluate_caption_visuals.build_evaluation_config")
    @patch("scripts.benchmark.evaluate_caption_visuals.run_pipeline")
    def test_render_artifacts_survive_comparison_unavailability(
        self, run_pipeline_mock, build_config_mock, _comparison_mock
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "input.mp4"
            video.write_bytes(b"video")
            sample = _sample(video)
            config = PipelineConfig(
                video,
                root / "placeholder.mp4",
                StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=42),
                LayoutConfig(margin_x=20, margin_y=20),
            ai_creative=False)
            build_config_mock.return_value = (config, VideoInfo(640, 360, 30, 1))

            def fake_run(pipeline_config, **kwargs):
                Path(pipeline_config.output_video).write_bytes(b"render")
                kwargs["diagnostics_callback"](_diagnostics())

            run_pipeline_mock.side_effect = fake_run
            records = run_evaluation((sample,), root / "artifacts")
            diagnostics = json.loads(
                (root / "artifacts" / "sample" / "diagnostics.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(len(records), 2)
        self.assertTrue(all(record["final_render_status"] == "success" for record in records))
        self.assertEqual(diagnostics["comparisons"][0]["status"], "skipped")
        self.assertIn("ffmpeg absent", diagnostics["comparisons"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
