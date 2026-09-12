from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import magic_hour_subtitles.pipeline as pipeline_module
from magic_hour_subtitles.layout import BOTTOM_CENTER_SAFE
from magic_hour_subtitles.models import LayoutConfig, PipelineConfig, StyleConfig, VideoInfo
from magic_hour_subtitles.styles import resolve_style_v3_config
from scripts.evaluate_caption_visuals import VisualSample
from scripts.evaluate_glow_readability import (
    GLOW_VARIANTS,
    apply_glow_variant,
    build_evaluation_config,
    make_variant_compositor,
    parse_args,
    render_variants,
    resolve_glow_variant,
)


class GlowVariantTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(1080, 1920, 30.0, 5.0)
        self.production_style = resolve_style_v3_config(
            self.video,
            StyleConfig(style_v3=True),
        )

    def test_production_baseline_is_unchanged(self):
        baseline = apply_glow_variant(self.production_style, "baseline")
        self.assertIs(baseline, self.production_style)
        self.assertEqual(baseline.white_glow_alpha, 55)
        self.assertEqual(baseline.white_glow_highlight_alpha, 75)
        self.assertEqual(baseline.white_glow_blur_ratio, .08)

    def test_variants_are_selectable_deterministic_and_narrow(self):
        self.assertEqual(tuple(GLOW_VARIANTS), ("baseline", "glow-a", "glow-b"))
        first = apply_glow_variant(self.production_style, "glow-a")
        second = apply_glow_variant(self.production_style, "glow-a")
        self.assertEqual(first, second)
        self.assertEqual(
            (first.white_glow_alpha, first.white_glow_highlight_alpha,
             first.white_glow_blur_ratio),
            (65, 85, .06),
        )
        for field in (
            "font_path", "font_size", "font_color", "outline_color",
            "outline_width", "shadow_color", "shadow_offset", "shadow_blur",
            "shadow_alpha", "word_reveal_delay_ms", "caption_enter_duration_ms",
        ):
            self.assertEqual(getattr(first, field), getattr(self.production_style, field))

    def test_moderate_variant_parameters_are_explicit(self):
        variant = resolve_glow_variant("glow-b")
        self.assertEqual(
            (variant.white_glow_alpha, variant.white_glow_highlight_alpha,
             variant.white_glow_blur_ratio),
            (75, 95, .08),
        )

    def test_invalid_variant_fails_before_rendering(self):
        with self.assertRaisesRegex(ValueError, "unknown glow variant"):
            resolve_glow_variant("neon")
        with self.assertRaises(SystemExit):
            parse_args(["--variant", "neon"])

    @patch("scripts.evaluate_glow_readability.build_baseline_config")
    def test_evaluation_config_keeps_bottom_center_and_disables_classification(
        self,
        build_baseline,
    ):
        config = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(style_v3=True),
            LayoutConfig(position="lower"),
            ai_creative=False, auto_classify_content=True,
            smart_placement=True,
        )
        build_baseline.return_value = (config, self.video)
        sample = VisualSample("sample", Path("input.mp4"))
        resolved, _ = build_evaluation_config(sample, Path("glow.mp4"))
        self.assertEqual(resolved.layout.position, BOTTOM_CENTER_SAFE)
        self.assertTrue(resolved.layout_position_is_manual)
        self.assertFalse(resolved.smart_placement)
        self.assertFalse(resolved.behind_subject)
        self.assertFalse(resolved.auto_classify_content)
        self.assertIsNone(resolved.content_category)

    def test_compositor_wrapper_changes_only_candidate_style(self):
        observed = []
        applied = []

        def original(*args, **kwargs):
            observed.append(kwargs["style"])
            return Path("output.mp4")

        wrapper = make_variant_compositor(original, "glow-b", applied)
        result = wrapper(style=self.production_style)
        self.assertEqual(result, Path("output.mp4"))
        self.assertEqual(observed, applied)
        self.assertEqual(observed[0].white_glow_alpha, 75)
        self.assertEqual(self.production_style.white_glow_alpha, 55)

    @patch("scripts.evaluate_glow_readability.build_evaluation_config")
    def test_one_pipeline_pass_composes_all_variants_from_shared_states(
        self,
        build_config,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            source.write_bytes(b"video")
            sample = VisualSample("sample", source)
            config = PipelineConfig(
                source,
                root / "baseline.mp4",
                StyleConfig(style_v3=True),
                LayoutConfig(position=BOTTOM_CENTER_SAFE),
            ai_creative=False)
            build_config.return_value = (config, self.video)
            composed = []

            def fake_compose(*args, **kwargs):
                output = Path(kwargs["output_path"])
                output.write_bytes(b"render")
                composed.append((output.name, kwargs["style"].white_glow_alpha))
                return output

            def fake_pipeline(*args, **kwargs):
                return pipeline_module.compose(
                    source_video=source,
                    output_path=config.output_video,
                    states=[],
                    video_info=self.video,
                    style=self.production_style,
                )

            with patch.object(pipeline_module, "compose", new=fake_compose), \
                 patch.object(pipeline_module, "run_pipeline", side_effect=fake_pipeline) as run:
                records = render_variants(
                    sample,
                    root,
                    ("baseline", "glow-a", "glow-b"),
                )
                self.assertIs(pipeline_module.compose, fake_compose)

        run.assert_called_once()
        self.assertEqual(
            composed,
            [("baseline.mp4", 55), ("glow-a.mp4", 65), ("glow-b.mp4", 75)],
        )
        self.assertTrue(all(record["status"] == "success" for record in records))


if __name__ == "__main__":
    unittest.main()
