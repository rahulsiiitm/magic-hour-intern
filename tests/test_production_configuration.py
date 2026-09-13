"""Release integrity and canonical production configuration regression tests.

Verifies that the canonical production profile:
  deterministic V3 baseline -> optional Creative Planning V2 overlay -> strict validation/fallback -> V3 renderer
is consistently configured across PipelineConfig, CLI, and benchmark/evaluation entry points.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from magic_hour_subtitles.cli import main
from magic_hour_subtitles.creative_planning.planner import plan_creative
from magic_hour_subtitles.creative_planning.provider import PlanningUnavailable
from magic_hour_subtitles.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.style_resolver import (
    StyleVersion,
    resolve_pipeline_style,
)
from scripts.generate_baselines import build_config as build_benchmark_config


class ProductionConfigurationTests(unittest.TestCase):
    """Configuration integrity regression suite."""

    def test_default_pipeline_config_resolves_to_valid_production_path(self):
        """Default PipelineConfig must resolve to canonical V3 production configuration."""
        config = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(),
            LayoutConfig(position="bottom-center-safe"),
        )
        resolved, behavior = resolve_pipeline_style(config)

        self.assertIs(behavior.version, StyleVersion.V3)
        self.assertTrue(behavior.is_v3)
        self.assertTrue(resolved.style_v3)
        self.assertTrue(resolved.dynamic_captions)
        self.assertTrue(resolved.ai_creative)
        self.assertTrue(resolved.ai_vision)
        self.assertEqual(resolved.layout.position, "bottom-center-safe")

    def test_bare_cli_invocation_resolves_to_v3_with_ai_creative(self):
        """Bare CLI invocation without --style must resolve to canonical V3 with AI creative enabled."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                mock_run.assert_called_once()
                passed_config = mock_run.call_args[0][0]
                self.assertTrue(passed_config.style_v3)
                self.assertTrue(passed_config.dynamic_captions)
                self.assertTrue(passed_config.ai_creative)

    def test_canonical_production_cli_invocation_executes_v3_production_path(self):
        """Canonical CLI execution (--style v3) passes canonical V3 configuration to run_pipeline."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file), "--style", "v3"])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                mock_run.assert_called_once()
                passed_config = mock_run.call_args[0][0]
                self.assertTrue(passed_config.style_v3)
                self.assertTrue(passed_config.dynamic_captions)
                self.assertTrue(passed_config.ai_creative)

    def test_auto_classify_content_cli_invocation_promotes_to_v3(self):
        """Passing --auto-classify-content promotes effective style to v3 with ai_creative."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file), "--auto-classify-content"])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                mock_run.assert_called_once()
                passed_config = mock_run.call_args[0][0]
                self.assertTrue(passed_config.style_v3)
                self.assertTrue(passed_config.dynamic_captions)
                self.assertTrue(passed_config.ai_creative)

    def test_explicit_legacy_styles_run_deterministic_requested_style(self):
        """Specifying --style baseline/v1/v2 without explicit --ai-creative disables AI creative."""
        runner = CliRunner()
        cases = [
            ("baseline", lambda c: not c.style_v3 and not c.style_v1 and not c.style_v2),
            ("v1", lambda c: c.style_v1 and not c.style_v3),
            ("v2", lambda c: c.style_v2 and not c.style_v3),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            for style_arg, check_fn in cases:
                with self.subTest(style=style_arg):
                    with patch("magic_hour_subtitles.ffmpeg.get_video_info") as mock_info, \
                         patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                         patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                        mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                        result = runner.invoke(
                            main,
                            [str(input_file), "-o", str(output_file), "--style", style_arg],
                        )

                        self.assertEqual(result.exit_code, 0, msg=result.output)
                        mock_run.assert_called_once()
                        passed_config = mock_run.call_args[0][0]
                        self.assertTrue(check_fn(passed_config))
                        self.assertFalse(passed_config.ai_creative)
                        self.assertFalse(passed_config.ai_vision)

    def test_explicit_legacy_styles_with_explicit_ai_creative_rejected(self):
        """Explicitly combining --ai-creative with --style baseline/v1/v2 must be rejected early."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            for style_arg in ("baseline", "v1", "v2"):
                with self.subTest(style=style_arg):
                    result = runner.invoke(
                        main,
                        [str(input_file), "-o", str(output_file), "--style", style_arg, "--ai-creative"],
                    )
                    self.assertNotEqual(result.exit_code, 0)
                    self.assertIn(f"--ai-creative requires --style v3 (got --style {style_arg})", result.output)

    def test_baseline_benchmark_configs_do_not_enable_creative_planning(self):
        """Benchmark baseline generation config must explicitly disable AI creative."""
        config, video_info = build_benchmark_config(
            Path("benchmarks/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
        )
        self.assertFalse(config.ai_creative)
        self.assertFalse(config.ai_vision)

        resolved, behavior = resolve_pipeline_style(config)
        self.assertIs(behavior.version, StyleVersion.BASELINE)
        self.assertFalse(resolved.ai_creative)

    def test_v1_and_v2_benchmark_configs_remain_valid(self):
        """Benchmark V1 and V2 configs must disable AI creative and resolve to V1/V2."""
        config_v1, _ = build_benchmark_config(
            Path("benchmarks/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
            style_v1=True,
        )
        self.assertFalse(config_v1.ai_creative)
        resolved_v1, behavior_v1 = resolve_pipeline_style(config_v1)
        self.assertIs(behavior_v1.version, StyleVersion.V1)

        config_v2, _ = build_benchmark_config(
            Path("benchmarks/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
            style_v2=True,
        )
        self.assertFalse(config_v2.ai_creative)
        resolved_v2, behavior_v2 = resolve_pipeline_style(config_v2)
        self.assertIs(behavior_v2.version, StyleVersion.V2)

    def test_v3_with_creative_planning_remains_valid(self):
        """V3 style with AI creative must be accepted as valid."""
        config = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(style_v3=True),
            LayoutConfig(),
            style_v3=True,
            ai_creative=True,
        )
        resolved, behavior = resolve_pipeline_style(config)
        self.assertIs(behavior.version, StyleVersion.V3)
        self.assertTrue(resolved.ai_creative)

    def test_ai_creative_with_incompatible_style_rejected_by_pipeline(self):
        """Explicitly combining AI Creative with V1 or V2 must raise ValueError before processing."""
        with patch("magic_hour_subtitles.pipeline.get_video_info", return_value=VideoInfo(320, 240, 30.0, 1.0)):
            config_v1 = PipelineConfig(
                "input.mp4",
                "output.mp4",
                StyleConfig(),
                LayoutConfig(),
                style_v1=True,
                ai_creative=True,
            )
            with self.assertRaises(ValueError) as ctx:
                run_pipeline(config_v1)
            self.assertIn("Contextual creative planning requires V3", str(ctx.exception))

            config_v2 = PipelineConfig(
                "input.mp4",
                "output.mp4",
                StyleConfig(),
                LayoutConfig(),
                style_v2=True,
                ai_creative=True,
            )
            with self.assertRaises(ValueError) as ctx2:
                run_pipeline(config_v2)
            self.assertIn("Contextual creative planning requires V3", str(ctx2.exception))

    def test_ollama_unavailable_falls_back_to_deterministic_production(self):
        """When local AI model provider is unavailable, fallback must cleanly engage."""
        mock_provider = MagicMock()
        mock_provider.vision_model = None
        mock_provider.request.side_effect = PlanningUnavailable("Ollama server not reachable")

        caption = Caption(words=[Word("test", 0.0, 1.0)])
        plan = CaptionPlan(
            caption=caption,
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=CaptionStyle(font_color="#FFFFFF", active_color="#FFD700", keyword_color="#FFD700"),
        )
        video = VideoInfo(1280, 720, 30.0, 1.0)

        treatments, report = plan_creative(
            mock_provider,
            [plan],
            video,
            allowed_anchors=["bottom-center-safe"],
        )
        self.assertEqual(treatments, {})
        self.assertEqual(report["status"], "fallback")
        self.assertIn("not reachable", report["error"])

    def test_bare_cli_with_ollama_unavailable_falls_back_to_deterministic_v3(self):
        """Bare CLI with Ollama unavailable falls back cleanly to deterministic V3."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            words = [Word("Hello", 0.1, 0.5), Word("world", 0.6, 1.0)]

            font_path = Path(__file__).resolve().parent.parent / "magic_hour_subtitles/fonts/Montserrat/static/Montserrat-Bold.ttf"

            with patch("magic_hour_subtitles.ffmpeg.get_video_info", return_value=VideoInfo(640, 360, 30.0, 1.0)), \
                 patch("magic_hour_subtitles.pipeline.extract_audio"), \
                 patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
                 patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
                 patch("magic_hour_subtitles.pipeline.compose", return_value=output_file), \
                 patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider") as mock_provider_cls, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value=str(font_path)):
                mock_provider = MagicMock()
                mock_provider.vision_model = None
                mock_provider.events = []
                mock_provider.request.side_effect = PlanningUnavailable("Ollama server not reachable")
                mock_provider_cls.return_value = mock_provider

                result = runner.invoke(main, [str(input_file), "-o", str(output_file)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                self.assertIn("Contextual planning retained the existing captions", result.output)


    def test_default_production_config_resolves_text_model_to_llama32(self):
        """Default PipelineConfig must resolve creative text model to llama3.2."""
        config = PipelineConfig("input.mp4", "output.mp4", StyleConfig(), LayoutConfig())
        self.assertEqual(config.creative_local_model, "llama3.2")

    def test_default_production_config_resolves_vision_model_to_moondream(self):
        """Default PipelineConfig must resolve creative vision model to moondream."""
        config = PipelineConfig("input.mp4", "output.mp4", StyleConfig(), LayoutConfig())
        self.assertEqual(config.creative_local_vision_model, "moondream")

    def test_default_local_provider_selects_ollama_path_for_both(self):
        """LocalJsonProvider defaults to llama3.2 and moondream and routes both to Ollama."""
        with tempfile.TemporaryDirectory() as tmpdir:
            from magic_hour_subtitles.creative_planning.provider import LocalJsonProvider
            provider = LocalJsonProvider(tmpdir)
            self.assertEqual(provider.model, "llama3.2")
            self.assertEqual(provider.vision_model, "moondream")
            self.assertTrue(provider._is_ollama(provider.model))
            self.assertTrue(provider._is_ollama(provider.vision_model))

    def test_bare_cli_uses_same_defaults(self):
        """Bare CLI invocation resolves to canonical llama3.2 and moondream defaults."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                passed_config = mock_run.call_args[0][0]
                self.assertEqual(passed_config.creative_local_model, "llama3.2")
                self.assertEqual(passed_config.creative_local_vision_model, "moondream")

    def test_python_api_uses_same_defaults(self):
        """Python API PipelineConfig has identical model defaults as CLI."""
        config = PipelineConfig("input.mp4", "output.mp4", StyleConfig(), LayoutConfig())
        self.assertEqual(config.creative_local_model, "llama3.2")
        self.assertEqual(config.creative_local_vision_model, "moondream")

    def test_explicit_transformers_model_still_uses_transformers_path(self):
        """Explicitly configured Transformers models do not route to Ollama."""
        with tempfile.TemporaryDirectory() as tmpdir:
            from magic_hour_subtitles.creative_planning.provider import LocalJsonProvider
            config = PipelineConfig(
                "input.mp4",
                "output.mp4",
                StyleConfig(),
                LayoutConfig(),
                creative_local_model="Qwen/Qwen2.5-1.5B-Instruct",
                creative_local_vision_model="HuggingFaceTB/SmolVLM-256M-Instruct",
            )
            self.assertEqual(config.creative_local_model, "Qwen/Qwen2.5-1.5B-Instruct")
            self.assertEqual(config.creative_local_vision_model, "HuggingFaceTB/SmolVLM-256M-Instruct")

            provider = LocalJsonProvider(
                tmpdir,
                model=config.creative_local_model,
                vision_model=config.creative_local_vision_model,
            )
            self.assertFalse(provider._is_ollama(provider.model))
            self.assertFalse(provider._is_ollama(provider.vision_model))

    def test_ollama_unavailable_raises_planning_unavailable(self):
        """Unreachable Ollama server causes check_availability to raise PlanningUnavailable."""
        import urllib.error
        with tempfile.TemporaryDirectory() as tmpdir:
            from magic_hour_subtitles.creative_planning.provider import LocalJsonProvider
            provider = LocalJsonProvider(tmpdir)
            with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
                with self.assertRaises(PlanningUnavailable) as ctx:
                    provider.check_availability()
                self.assertIn("Ollama service is not reachable", str(ctx.exception))
                self.assertIn("Using deterministic V3 fallback", str(ctx.exception))

    def test_ollama_unavailable_does_not_trigger_transformers_loading(self):
        """Ollama failure must never fall back to Transformers loading."""
        import urllib.error
        with tempfile.TemporaryDirectory() as tmpdir:
            from magic_hour_subtitles.creative_planning.provider import LocalJsonProvider
            provider = LocalJsonProvider(tmpdir)
            with patch.object(provider, "_load_text") as mock_load_text, \
                 patch.object(provider, "_load_vision") as mock_load_vision, \
                 patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
                with self.assertRaises(PlanningUnavailable):
                    provider.request("direction", "sample instruction", {"title": "test"})
                mock_load_text.assert_not_called()
                mock_load_vision.assert_not_called()

    def test_explicit_model_and_env_overrides_are_preserved(self):
        """Resolution order: explicit override -> environment override -> canonical default."""
        import os
        from magic_hour_subtitles.creative_planning.provider import (
            resolve_local_model,
            resolve_local_vision_model,
        )

        # 1. Canonical defaults when nothing is set
        self.assertEqual(resolve_local_model(None), "llama3.2")
        self.assertEqual(resolve_local_vision_model(None), "moondream")

        # 2. Environment override
        with patch.dict(os.environ, {"CREATIVE_LOCAL_MODEL": "custom-env-model", "CREATIVE_LOCAL_VISION_MODEL": "custom-vision-env"}):
            self.assertEqual(resolve_local_model(None), "custom-env-model")
            self.assertEqual(resolve_local_vision_model(None), "custom-vision-env")

            # 3. Explicit config overrides environment
            self.assertEqual(resolve_local_model("explicit-model"), "explicit-model")
            self.assertEqual(resolve_local_vision_model("explicit-vision"), "explicit-vision")

        # 4. Explicit disabled vision ("") is preserved
        self.assertEqual(resolve_local_vision_model(""), "")

        config_no_vision = PipelineConfig("in.mp4", "out.mp4", StyleConfig(), LayoutConfig(), creative_local_vision_model="")
        self.assertEqual(config_no_vision.creative_local_vision_model, "")


if __name__ == "__main__":
    unittest.main()

