"""CLI, Python and benchmark configuration contracts and provider fallbacks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from magic_hour_subtitles.cli import main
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
        self.assertEqual(resolved.layout.position, "bottom-center-safe")

    def test_bare_cli_invocation_resolves_to_dynamic(self):
        """Bare CLI invocation enables dynamic captions."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.api.default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                mock_run.assert_called_once()
                passed_config = mock_run.call_args[0][0]
                self.assertTrue(passed_config.style.caption_style_mode is CaptionStyleMode.DYNAMIC)
                self.assertTrue(passed_config.dynamic_captions)

    def test_timed_words_cli_option_reaches_the_pipeline_config(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            words = Path(tmpdir) / "words.json"
            words.write_text('{"schema_version": "timed-words.v1", "words": []}', encoding="utf-8")

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(1920, 1080, 30.0, 10.0)), \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.api.default_font_path", return_value="font.ttf"):
                result = runner.invoke(main, [str(input_file), "-o", str(Path(tmpdir) / "out.mp4"),
                                              "--timed-words", str(words)])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                self.assertEqual(str(mock_run.call_args[0][0].timed_words_path), str(words))


    def test_auto_classify_content_cli_invocation_promotes_to_dynamic(self):
        """Passing --auto-classify-content keeps the dynamic style."""
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "test.mp4"
            input_file.write_bytes(b"dummy")
            output_file = Path(tmpdir) / "out.mp4"

            with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info") as mock_info, \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as mock_run, \
                 patch("magic_hour_subtitles.api.default_font_path", return_value="font.ttf"):
                mock_info.return_value = VideoInfo(1920, 1080, 30.0, 10.0)
                result = runner.invoke(main, [str(input_file), "-o", str(output_file), "--auto-classify-content"])

                self.assertEqual(result.exit_code, 0, msg=result.output)
                mock_run.assert_called_once()
                passed_config = mock_run.call_args[0][0]
                self.assertTrue(passed_config.style.caption_style_mode is CaptionStyleMode.DYNAMIC)
                self.assertTrue(passed_config.dynamic_captions)


    # Configuration only: stub the probe so no private benchmark clip is needed.
    @patch("scripts.benchmark.generate_reference_outputs.get_video_info",
           lambda path: VideoInfo(1920, 1080, 30.0, 10.0))
    def test_baseline_benchmark_configs_resolve_to_classic(self):
        """Benchmark baseline generation config resolves to the classic style."""
        config, video_info = build_benchmark_config(
            Path("assets/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
        )

        resolved, behavior = resolve_pipeline_style(config)
        self.assertIs(behavior.mode, CaptionStyleMode.CLASSIC)

    # Configuration only: stub the probe so no private benchmark clip is needed.
    @patch("scripts.benchmark.generate_reference_outputs.get_video_info",
           lambda path: VideoInfo(1920, 1080, 30.0, 10.0))
    def test_classic_and_polished_benchmark_configs_remain_valid(self):
        """Benchmark editorial and polished configs resolve to their styles."""
        config_v1, _ = build_benchmark_config(
            Path("assets/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
            caption_style_mode=CaptionStyleMode.EDITORIAL,
        )
        resolved_v1, behavior_v1 = resolve_pipeline_style(config_v1)
        self.assertIs(behavior_v1.mode, CaptionStyleMode.EDITORIAL)

        config_v2, _ = build_benchmark_config(
            Path("assets/inputs/asus_product_tech.mp4"),
            Path("output.mp4"),
            caption_style_mode=CaptionStyleMode.POLISHED,
        )
        resolved_v2, behavior_v2 = resolve_pipeline_style(config_v2)
        self.assertIs(behavior_v2.mode, CaptionStyleMode.POLISHED)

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
