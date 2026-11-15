"""Podcast short-clip/long-form routing regressions."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._3_creative.style.content_style_policies import (
    resolve_caption_behavior_policy,
    resolve_podcast_format,
)
from magic_hour_subtitles.core.contracts import ContentCategory, PodcastFormat


class PodcastFormatTests(unittest.TestCase):
    def test_duration_boundary_is_inclusive_for_short_clips(self):
        self.assertEqual(
            resolve_podcast_format(ContentCategory.PODCAST_INTERVIEW, 60.0),
            (PodcastFormat.SHORT_CLIP, "duration"),
        )
        self.assertEqual(
            resolve_podcast_format(ContentCategory.PODCAST_INTERVIEW, 60.01),
            (PodcastFormat.LONG_FORM, "duration"),
        )

    def test_talking_head_uses_the_same_duration_routing(self):
        self.assertEqual(
            resolve_podcast_format(ContentCategory.TALKING_HEAD, 61.0),
            (PodcastFormat.LONG_FORM, "duration"),
        )

    def test_non_podcast_category_bypasses_format_routing(self):
        self.assertEqual(
            resolve_podcast_format(ContentCategory.PRODUCT_TECH, 15.0),
            (None, "not-podcast"),
        )

    def test_manual_override_wins_for_podcast_content(self):
        self.assertEqual(
            resolve_podcast_format(
                ContentCategory.PODCAST_INTERVIEW,
                120.0,
                manual_override=PodcastFormat.SHORT_CLIP,
            ),
            (PodcastFormat.SHORT_CLIP, "manual"),
        )

    def test_pipeline_reports_resolved_format_without_changing_long_form_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "input.mp4").touch()
            config = PipelineConfig(
                input_video=root / "input.mp4",
                output_video=root / "output.mp4",
                style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
                layout=LayoutConfig(),
                content_category=ContentCategory.PODCAST_INTERVIEW,
            )
            diagnostics = []
            with patch("magic_hour_subtitles.pipeline.extract_audio"), \
                 patch("magic_hour_subtitles.pipeline.transcribe", return_value=[Word("Hello", 0, 0.5)]), \
                 patch("magic_hour_subtitles.pipeline.align_words", return_value=[Word("Hello", 0, 0.5)]), \
                 patch("magic_hour_subtitles.pipeline.smart_placement_dependencies_available", return_value=False), \
                 patch("magic_hour_subtitles.pipeline.compose"):
                run_pipeline(
                    config,
                    video_info=VideoInfo(1280, 720, 30, 60.01),
                    diagnostics_callback=diagnostics.append,
                )

        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0].podcast_format, PodcastFormat.LONG_FORM)
        self.assertEqual(diagnostics[0].podcast_format_source, "duration")
        self.assertEqual(
            diagnostics[0].caption_behavior_policy,
            resolve_caption_behavior_policy(ContentCategory.PODCAST_INTERVIEW),
        )
