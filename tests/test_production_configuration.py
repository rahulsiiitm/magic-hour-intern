"""CLI, Python and benchmark configuration contracts and provider fallbacks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from magic_hour_subtitles.cli import main
from magic_hour_subtitles._3_creative.planning.creative_planning.planner import plan_creative
from magic_hour_subtitles._3_creative.planning.creative_planning.provider import PlanningUnavailable
from magic_hour_subtitles.core.models import (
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
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._3_creative.style.style_behavior import (
    resolve_pipeline_style,
)
from scripts.benchmark.generate_reference_outputs import build_config as build_benchmark_config


class ProductionConfigurationTests(unittest.TestCase):
    """Configuration integrity regression suite."""

    def test_default_pipeline_config_resolves_to_valid_production_path(self):
        """Default PipelineConfig must resolve to canonical V3 production configuration."""
        config = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(position="bottom-center-safe"),
        )
        resolved, behavior = resolve_pipeline_style(config)

        self.assertIs(behavior.mode, CaptionStyleMode.DYNAMIC)
        self.assertTrue(behavior.is_dynamic)
        self.assertTrue(resolved.style.caption_style_mode is CaptionStyleMode.DYNAMIC)
        self.assertTrue(resolved.dynamic_captions)
        self.assertFalse(resolved.ai_creative)
        self.assertFalse(resolved.ai_vision)
        self.assertEqual(resolved.layout.position, "bottom-center-safe")

    def test_bare_cli_invocation_resolves_to_dynamic_with_ai_creative(self):
        """Bare CLI invocation enables dynamic captions and contextual planning."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                mock_run.assert_called_once()
                passed_config = mock_run.call_args[0][0]
                self.assertTrue(passed_config.style.caption_style_mode is CaptionStyleMode.DYNAMIC)
                self.assertTrue(passed_config.dynamic_captions)
                self.assertTrue(passed_config.ai_creative)

    def test_timed_words_cli_option_reaches_the_pipeline_config(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            words = Path(tmpdir) / "words.json"
            words.write_text('{"schema_version": "timed-words.v1", "words": []}', encoding="utf-8")

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(1920, 1080, 30.0, 10.0)), \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                result = runner.invoke(main, [str(input_file), "-o", str(Path(tmpdir) / "out.mp4"),
                                              "--timed-words", str(words)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                self.assertEqual(str(mock_run.call_args[0][0].timed_words_path), str(words))


    def test_auto_classify_content_cli_invocation_promotes_to_dynamic(self):
        """Passing --auto-classify-content promotes effective style to v3 with ai_creative."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file), "--auto-classify-content"])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                mock_run.assert_called_once()
                passed_config = mock_run.call_args[0][0]
                self.assertTrue(passed_config.style.caption_style_mode is CaptionStyleMode.DYNAMIC)
                self.assertTrue(passed_config.dynamic_captions)
                self.assertTrue(passed_config.ai_creative)


    # Configuration only: stub the probe so no private benchmark clip is needed.
    @patch("scripts.benchmark.generate_reference_outputs.get_video_info",
           lambda path: VideoInfo(1920, 1080, 30.0, 10.0))
    def test_baseline_benchmark_configs_do_not_enable_creative_planning(self):
        """Benchmark baseline generation config must explicitly disable AI creative."""
        config, video_info = build_benchmark_config(
            Path("assets/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
        )
        self.assertFalse(config.ai_creative)
        self.assertFalse(config.ai_vision)

        resolved, behavior = resolve_pipeline_style(config)
        self.assertIs(behavior.mode, CaptionStyleMode.CLASSIC)
        self.assertFalse(resolved.ai_creative)

    # Configuration only: stub the probe so no private benchmark clip is needed.
    @patch("scripts.benchmark.generate_reference_outputs.get_video_info",
           lambda path: VideoInfo(1920, 1080, 30.0, 10.0))
    def test_classic_and_polished_benchmark_configs_remain_valid(self):
        """Benchmark V1 and V2 configs must disable AI creative and resolve to V1/V2."""
        config_v1, _ = build_benchmark_config(
            Path("assets/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
            caption_style_mode=CaptionStyleMode.EDITORIAL,
        )
        self.assertFalse(config_v1.ai_creative)
        resolved_v1, behavior_v1 = resolve_pipeline_style(config_v1)
        self.assertIs(behavior_v1.mode, CaptionStyleMode.EDITORIAL)

        config_v2, _ = build_benchmark_config(
            Path("assets/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
            caption_style_mode=CaptionStyleMode.POLISHED,
        )
        self.assertFalse(config_v2.ai_creative)
        resolved_v2, behavior_v2 = resolve_pipeline_style(config_v2)
        self.assertIs(behavior_v2.mode, CaptionStyleMode.POLISHED)

    def test_dynamic_with_creative_planning_remains_valid(self):
        """V3 style with AI creative must be accepted as valid."""
        config = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(),
            ai_creative=True,
        )
        resolved, behavior = resolve_pipeline_style(config)
        self.assertIs(behavior.mode, CaptionStyleMode.DYNAMIC)
        self.assertTrue(resolved.ai_creative)

    def test_ai_creative_with_incompatible_style_rejected_by_pipeline(self):
        """Explicitly combining AI Creative with V1 or V2 must raise ValueError before processing."""
        with patch("magic_hour_subtitles.pipeline.get_video_info", return_value=VideoInfo(320, 240, 30.0, 1.0)):
            config_v1 = PipelineConfig(
                "input.mp4",
                "output.mp4",
                StyleConfig(caption_style_mode=CaptionStyleMode.EDITORIAL),
                LayoutConfig(),
                ai_creative=True,
            )
            with self.assertRaises(ValueError) as ctx:
                run_pipeline(config_v1)
            self.assertIn("Contextual creative planning requires the dynamic caption style", str(ctx.exception))

            config_v2 = PipelineConfig(
                "input.mp4",
                "output.mp4",
                StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED),
                LayoutConfig(),
                ai_creative=True,
            )
            with self.assertRaises(ValueError) as ctx2:
                run_pipeline(config_v2)
            self.assertIn("Contextual creative planning requires the dynamic caption style", str(ctx2.exception))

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

    def test_bare_cli_with_ollama_unavailable_falls_back_to_deterministic_dynamic(self):
        """Bare CLI with Ollama unavailable falls back cleanly to deterministic V3."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            words = [Word("Hello", 0.1, 0.5), Word("world", 0.6, 1.0)]

            font_path = Path(__file__).resolve().parent.parent / "assets/fonts/Montserrat/static/Montserrat-Bold.ttf"

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(640, 360, 30.0, 1.0)), \
                 patch("magic_hour_subtitles.pipeline.extract_audio"), \
                 patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
                 patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
                 patch("magic_hour_subtitles.pipeline.compose", return_value=output_file), \
                 patch("magic_hour_subtitles.pipeline.build_analysis_bundle", side_effect=RuntimeError("Vision disabled in configuration test")), \
                 patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider") as mock_provider_cls, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value=str(font_path)):
                mock_provider = MagicMock()
                mock_provider.vision_model = None
                mock_provider.events = []
                mock_provider.request.side_effect = PlanningUnavailable("Ollama server not reachable")
                mock_provider_cls.return_value = mock_provider

                result = runner.invoke(main, [str(input_file), "-o", str(output_file)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                self.assertIn("Contextual planning retained the existing captions", result.output)


    def test_default_local_provider_selects_ollama_path_for_both(self):
        """LocalJsonProvider defaults to llama3.2 and moondream and routes both to Ollama."""
        with tempfile.TemporaryDirectory() as tmpdir:
            from magic_hour_subtitles._3_creative.planning.creative_planning.provider import LocalJsonProvider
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

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.cli._default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file),
                                              "--vision-cache-dir", str(Path(tmpdir) / "vision-cache")])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                passed_config = mock_run.call_args[0][0]
                self.assertEqual(passed_config.creative_local_model, "llama3.2")
                self.assertEqual(passed_config.creative_local_vision_model, "moondream")
                self.assertEqual(passed_config.vision.cache_dir, Path(tmpdir) / "vision-cache")

    def test_python_api_uses_same_defaults(self):
        """Python API PipelineConfig has identical model defaults as CLI."""
        config = PipelineConfig("input.mp4", "output.mp4", StyleConfig(), LayoutConfig())
        self.assertEqual(config.creative_local_model, "llama3.2")
        self.assertEqual(config.creative_local_vision_model, "moondream")

    def test_explicit_transformers_model_still_uses_transformers_path(self):
        """Explicitly configured Transformers models do not route to Ollama."""
        with tempfile.TemporaryDirectory() as tmpdir:
            from magic_hour_subtitles._3_creative.planning.creative_planning.provider import LocalJsonProvider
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
            from magic_hour_subtitles._3_creative.planning.creative_planning.provider import LocalJsonProvider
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
            from magic_hour_subtitles._3_creative.planning.creative_planning.provider import LocalJsonProvider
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
        from magic_hour_subtitles._3_creative.planning.creative_planning.provider import (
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


def test_engine_logs_silently_unless_the_host_configures_logging():
    import logging

    import magic_hour_subtitles
    from magic_hour_subtitles.cli import _ConsoleStreamHandler, _show_run_diagnostics

    package = logging.getLogger(magic_hour_subtitles.__name__)
    original = list(package.handlers), package.level
    try:
        package.handlers = [h for h in package.handlers if not isinstance(h, _ConsoleStreamHandler)]
        assert any(isinstance(h, logging.NullHandler) for h in package.handlers)
        _show_run_diagnostics()
        _show_run_diagnostics()
        console = [h for h in package.handlers if isinstance(h, _ConsoleStreamHandler)]
        assert len(console) == 2  # stdout report + stderr warnings, installed once
    finally:
        package.handlers, package.level = original[0], original[1]


def test_cli_logging_uses_current_streams_and_restores_host_settings():
    import io
    import logging
    from contextlib import redirect_stdout, redirect_stderr

    import click
    from magic_hour_subtitles.cli import _show_run_diagnostics

    package = logging.getLogger("magic_hour_subtitles")
    original = list(package.handlers), package.level, package.propagate
    stdout, stderr = io.StringIO(), io.StringIO()
    with click.Context(main):
        _show_run_diagnostics()
        # Redirection happens after the handler was installed.
        with redirect_stdout(stdout), redirect_stderr(stderr):
            package.info("stage report")
            package.warning("degraded route")
    assert stdout.getvalue() == "stage report\n"
    assert stderr.getvalue() == "degraded route\n"
    assert (package.handlers, package.level, package.propagate) == original
