"""Content understanding contracts, heuristics, fusion, and opt-in routing."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from click.testing import CliRunner

from magic_hour_subtitles.cli import main
from magic_hour_subtitles.content_classification import (
    CROSS_CATEGORY_DISAGREEMENT_PENALTY,
    MIN_CONTENT_CONFIDENCE,
    ContentClassification,
    GenreFusion,
    GenrePrediction,
    HeuristicTranscriptGenreClassifier,
    VideoGenre,
    genre_to_content_category,
    sample_frame_timestamps,
)
from magic_hour_subtitles.models import LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.style_profiles import ContentCategory, StyleFamily
from magic_hour_subtitles.style_selector import STYLE_SELECTOR
from magic_hour_subtitles.typography import FONT_REGISTRY


class GenreContractTests(unittest.TestCase):
    def test_enum_values_are_unique_and_every_genre_maps(self):
        self.assertEqual(len(VideoGenre), 28)
        self.assertEqual(len({genre.value for genre in VideoGenre}), len(VideoGenre))
        for genre in VideoGenre:
            self.assertIsInstance(genre_to_content_category(genre), ContentCategory)
        self.assertIs(genre_to_content_category(VideoGenre.UNKNOWN), ContentCategory.OTHER)

    def test_representative_genre_mappings(self):
        expected = {
            VideoGenre.PODCAST: ContentCategory.PODCAST_INTERVIEW,
            VideoGenre.INTERVIEW: ContentCategory.PODCAST_INTERVIEW,
            VideoGenre.COMMENTARY: ContentCategory.TALKING_HEAD,
            VideoGenre.HOW_TO: ContentCategory.EDUCATIONAL_TUTORIAL,
            VideoGenre.PRODUCT_REVIEW: ContentCategory.PRODUCT_TECH,
            VideoGenre.MEME: ContentCategory.SOCIAL_ENTERTAINMENT,
            VideoGenre.GAMEPLAY: ContentCategory.GAMING_STREAM,
            VideoGenre.SPORTS_HIGHLIGHT: ContentCategory.SPORTS,
            VideoGenre.DOCUMENTARY: ContentCategory.CINEMATIC_STORY,
        }
        for genre, category in expected.items():
            self.assertIs(genre_to_content_category(genre), category)

    def test_confidence_is_validated(self):
        for value in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                GenrePrediction(VideoGenre.UNKNOWN, value)
            with self.assertRaises(ValueError):
                ContentClassification(VideoGenre.UNKNOWN, ContentCategory.OTHER, value)


class TranscriptClassifierTests(unittest.TestCase):
    def setUp(self):
        self.classifier = HeuristicTranscriptGenreClassifier()

    def test_product_tech(self):
        result = self.classifier.classify(
            "This ASUS laptop has an OLED display, RTX GPU, and improved gaming performance."
        )
        self.assertIs(result.genre, VideoGenre.TECH_DEMO)
        self.assertGreaterEqual(result.confidence, 0.60)

    def test_tutorial(self):
        result = self.classifier.classify(
            "Today I'll show you how to build a REST API. First install the dependencies, then create the server."
        )
        self.assertIs(result.genre, VideoGenre.HOW_TO)
        self.assertGreaterEqual(result.confidence, 0.60)

    def test_podcast(self):
        result = self.classifier.classify(
            "Welcome to the podcast. Today our guest is going to tell us how he built his company."
        )
        self.assertIs(result.genre, VideoGenre.PODCAST)
        self.assertGreaterEqual(result.confidence, 0.60)

    def test_gaming(self):
        result = self.classifier.classify(
            "We entered the final round, defeated the boss, and ranked up after the match."
        )
        self.assertIs(result.genre, VideoGenre.GAMEPLAY)
        self.assertGreaterEqual(result.confidence, 0.60)

    def test_educational_video_essay(self):
        result = self.classifier.classify(
            "The brain reinforces a habit through neural behavior, which is the reason discipline feels difficult."
        )
        self.assertIs(result.genre, VideoGenre.EDUCATIONAL_EXPLAINER)
        self.assertGreaterEqual(result.confidence, 0.60)

    def test_personal_story(self):
        result = self.classifier.classify(
            "I remember when my father passed away and what my mum told me years ago."
        )
        self.assertIs(result.genre, VideoGenre.PERSONAL_STORY)
        self.assertGreaterEqual(result.confidence, 0.60)

    def test_empty_and_unrelated_are_unknown(self):
        self.assertIs(self.classifier.classify("").genre, VideoGenre.UNKNOWN)
        result = self.classifier.classify("A quiet morning beside the old oak tree.")
        self.assertIs(result.genre, VideoGenre.UNKNOWN)
        self.assertLess(result.confidence, 0.60)

    def test_accepts_existing_word_objects(self):
        result = self.classifier.classify([
            Word("laptop", 0, .2), Word("OLED", .2, .4), Word("review", .4, .6),
        ])
        self.assertIs(result.genre, VideoGenre.PRODUCT_REVIEW)


class FrameSamplingTests(unittest.TestCase):
    def test_regular_sampling_is_deterministic_and_valid(self):
        first = sample_frame_timestamps(100.0)
        self.assertEqual(first, sample_frame_timestamps(100.0))
        self.assertEqual(len(first), 5)
        self.assertEqual(len(first), len(set(first)))
        self.assertEqual(first[0], 0.0)
        self.assertTrue(all(0 <= timestamp < 100.0 for timestamp in first))

    def test_short_and_invalid_durations_are_safe(self):
        self.assertEqual(sample_frame_timestamps(0.2), (0.0,))
        self.assertEqual(sample_frame_timestamps(0), ())
        self.assertEqual(sample_frame_timestamps(-1), ())


class FusionTests(unittest.TestCase):
    def test_agreement_increases_confidence(self):
        transcript = GenrePrediction(VideoGenre.TECH_DEMO, .70)
        visual = GenrePrediction(VideoGenre.TECH_DEMO, .80)
        result = GenreFusion().fuse(transcript, visual)
        self.assertIs(result.genre, VideoGenre.TECH_DEMO)
        self.assertGreater(result.confidence, .70)

    def test_cross_category_disagreement_selects_stronger_signal_with_penalty(self):
        transcript = GenrePrediction(VideoGenre.TECH_DEMO, .70)
        visual = GenrePrediction(VideoGenre.GAMEPLAY, .80)
        result = GenreFusion().fuse(transcript, visual)
        self.assertIs(result.genre, VideoGenre.GAMEPLAY)
        self.assertIs(result.category, ContentCategory.GAMING_STREAM)
        self.assertAlmostEqual(result.confidence, .77)
        self.assertIn("fusion:signals disagree", result.evidence)

    def test_transcript_only_strong_evidence_works(self):
        transcript = GenrePrediction(VideoGenre.HOW_TO, .75)
        result = GenreFusion().fuse(transcript, None)
        self.assertIs(result.genre, VideoGenre.HOW_TO)
        self.assertAlmostEqual(result.confidence, .75)

    def test_visual_only_strong_evidence_works(self):
        visual = GenrePrediction(VideoGenre.GAMEPLAY, .75)
        result = GenreFusion().fuse(None, visual)
        self.assertIs(result.genre, VideoGenre.GAMEPLAY)
        self.assertAlmostEqual(result.confidence, .75)

    def test_missing_signals_are_safe(self):
        empty = GenreFusion().fuse(None, None)
        self.assertIs(empty.genre, VideoGenre.UNKNOWN)
        self.assertEqual(empty.confidence, 0.0)

    def test_low_confidence_single_signal_falls_back(self):
        result = GenreFusion().fuse(GenrePrediction(VideoGenre.PODCAST, .59), None)
        self.assertIs(result.genre, VideoGenre.UNKNOWN)
        self.assertIs(result.category, ContentCategory.OTHER)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)

    def test_low_confidence_disagreement_still_falls_back(self):
        transcript = GenrePrediction(VideoGenre.PERSONAL_STORY, .61)
        visual = GenrePrediction(VideoGenre.PODCAST, .62)
        result = GenreFusion().fuse(transcript, visual)
        self.assertIs(result.genre, VideoGenre.UNKNOWN)
        self.assertIs(result.category, ContentCategory.OTHER)
        self.assertAlmostEqual(result.confidence, .59)

    def test_soft_disagreement_benchmark_regression(self):
        transcript = GenrePrediction(VideoGenre.PERSONAL_STORY, .624)
        visual = GenrePrediction(VideoGenre.PODCAST, .632)
        result = GenreFusion().fuse(transcript, visual)
        self.assertIs(result.genre, VideoGenre.PODCAST)
        self.assertIs(result.category, ContentCategory.PODCAST_INTERVIEW)
        self.assertAlmostEqual(result.confidence, .602)


class PipelineClassificationTests(unittest.TestCase):
    def _config(self, directory: str, **overrides) -> PipelineConfig:
        values = dict(
            input_video=Path(directory) / "in.mp4",
            output_video=Path(directory) / "out.mp4",
            style=StyleConfig(
                font_size=22,
                font_path=str(
                    Path(__file__).resolve().parents[1]
                    / "magic_hour_subtitles/fonts/Montserrat/static/Montserrat-Bold.ttf"
                ),
            ),
            layout=LayoutConfig(position="top"),
        )
        values.update(overrides)
        Path(values["input_video"]).touch()
        return PipelineConfig(ai_creative=False, **values)

    def _run(self, config, diagnostics=None, compose_callback=None):
        words = [Word("laptop", .1, .3), Word("OLED", .3, .5), Word("review", .5, .8)]
        with patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
             patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
             patch("magic_hour_subtitles.pipeline.extract_audio"), \
             patch("magic_hour_subtitles.pipeline.compose", side_effect=compose_callback):
            return run_pipeline(
                config,
                video_info=VideoInfo(640, 360, 30, 1),
                diagnostics_callback=diagnostics,
            )

    def test_manual_category_prevents_automatic_classification(self):
        with tempfile.TemporaryDirectory() as temp:
            diagnostics = Mock()
            config = self._config(
                temp,
                content_category=ContentCategory.TALKING_HEAD,
                auto_classify_content=True,
            )
            with patch("magic_hour_subtitles.pipeline.build_transcript_classifier") as classifier, patch("magic_hour_subtitles.pipeline.classify_video_visual") as visual:
                self._run(config, diagnostics)
                classifier.assert_not_called()
                visual.assert_not_called()
            observed = diagnostics.call_args.args[0]
            self.assertIs(observed.style_profile.style_family, StyleFamily.CLEAN_EDITORIAL)
            self.assertIsNone(observed.content_classification)

    def test_automatic_classification_is_opt_in_and_routes_style(self):
        with tempfile.TemporaryDirectory() as temp:
            diagnostics = Mock()
            config = self._config(temp, auto_classify_content=True)
            with patch("magic_hour_subtitles.pipeline.classify_video_visual", return_value=GenrePrediction(VideoGenre.TECH_DEMO, .80)) as visual:
                self._run(config, diagnostics)
                visual.assert_called_once()
            observed = diagnostics.call_args.args[0]
            self.assertIs(observed.content_classification.genre, VideoGenre.PRODUCT_REVIEW)
            self.assertIs(observed.content_classification.category, ContentCategory.PRODUCT_TECH)
            self.assertEqual(observed.content_style_profile.primary_format.value, "product-demo")
            self.assertEqual(observed.content_style_profile.category, ContentCategory.PRODUCT_TECH)
            self.assertIs(observed.style_profile.style_family, StyleFamily.POLISHED_PROMO)
            self.assertEqual(observed.resolved_layout.position, "bottom-center-safe")

    def test_automatic_category_flows_through_selector_into_render_config(self):
        with tempfile.TemporaryDirectory() as temp:
            diagnostics = Mock()
            rendered = []
            config = self._config(
                temp,
                style=StyleConfig(style_v3=True),
                style_v3=True,
                auto_classify_content=True,
                creative_style=False,  # Regression coverage for category styling before creative refinement.
            )
            with patch(
                "magic_hour_subtitles.pipeline.classify_video_visual",
                return_value=GenrePrediction(VideoGenre.TECH_DEMO, .80),
            ), patch.object(
                STYLE_SELECTOR,
                "select",
                wraps=STYLE_SELECTOR.select,
            ) as select:
                self._run(
                    config,
                    diagnostics,
                    compose_callback=lambda **kwargs: rendered.append(kwargs),
                )
            select.assert_called_once_with(ContentCategory.PRODUCT_TECH)
            observed = diagnostics.call_args.args[0]
            self.assertEqual(observed.caption_style_preset, "tech-premium")
            self.assertEqual(observed.caption_style_preset_source, "automatic")
            self.assertEqual(observed.composition_policy, "inline")
            self.assertEqual(observed.animation_policy, "restrained")
            self.assertEqual(observed.renderer_style_version, "v3")
            self.assertEqual(len(rendered), 1)
            rendered_style = rendered[0]["style"]
            self.assertIs(rendered_style, observed.resolved_style)
            self.assertEqual(
                rendered_style.font_path,
                str(FONT_REGISTRY["space_grotesk_medium"].path),
            )
            self.assertEqual(
                rendered_style.editorial_font_path,
                str(FONT_REGISTRY["rajdhani_bold"].path),
            )

    def test_low_confidence_auto_classification_uses_safe_other_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            diagnostics = Mock()
            config = self._config(
                temp,
                style=StyleConfig(style_v3=True),
                style_v3=True,
                auto_classify_content=True,
            )
            classifier = Mock()
            classifier.classify.return_value = GenrePrediction(
                VideoGenre.UNKNOWN, .20,
            )
            with patch(
                "magic_hour_subtitles.pipeline.build_transcript_classifier",
                return_value=classifier,
            ), patch(
                "magic_hour_subtitles.pipeline.classify_video_visual",
                return_value=GenrePrediction(VideoGenre.UNKNOWN, .10),
            ):
                self._run(config, diagnostics)
            observed = diagnostics.call_args.args[0]
            self.assertIs(observed.content_classification.category, ContentCategory.OTHER)
            self.assertEqual(observed.caption_style_preset, "clean-editorial")
            self.assertEqual(observed.resolved_layout.position, "bottom-center-safe")

    def test_automatic_categories_produce_distinct_resolved_visual_styles(self):
        observed = []
        cases = (
            (VideoGenre.PRODUCT_REVIEW, VideoGenre.TECH_DEMO),
            (VideoGenre.PODCAST, VideoGenre.INTERVIEW),
        )
        for transcript_genre, visual_genre in cases:
            with tempfile.TemporaryDirectory() as temp:
                config = self._config(
                    temp,
                    style=StyleConfig(style_v3=True),
                    style_v3=True,
                    auto_classify_content=True,
                    creative_style=False,
                )
                classifier = Mock()
                classifier.classify.return_value = GenrePrediction(
                    transcript_genre, .90,
                )
                with patch(
                    "magic_hour_subtitles.pipeline.build_transcript_classifier",
                    return_value=classifier,
                ), patch(
                    "magic_hour_subtitles.pipeline.classify_video_visual",
                    return_value=GenrePrediction(visual_genre, .80),
                ):
                    self._run(config, observed.append)

        product, podcast = observed
        self.assertIs(product.content_classification.category, ContentCategory.PRODUCT_TECH)
        self.assertIs(podcast.content_classification.category, ContentCategory.PODCAST_INTERVIEW)
        self.assertNotEqual(product.caption_style_preset, podcast.caption_style_preset)
        self.assertNotEqual(product.resolved_style.font_path, podcast.resolved_style.font_path)
        self.assertNotEqual(
            product.resolved_style.editorial_font_path,
            podcast.resolved_style.editorial_font_path,
        )
        self.assertNotEqual(
            product.resolved_style.highlight_color,
            podcast.resolved_style.highlight_color,
        )
        self.assertNotEqual(
            product.resolved_style.caption_enter_duration_ms,
            podcast.resolved_style.caption_enter_duration_ms,
        )

    def test_production_classification_constants_are_unchanged(self):
        fusion = GenreFusion()
        self.assertEqual(MIN_CONTENT_CONFIDENCE, .60)
        self.assertEqual(CROSS_CATEGORY_DISAGREEMENT_PENALTY, .03)
        self.assertEqual(fusion.transcript_weight, .60)
        self.assertEqual(fusion.visual_weight, .30)
        self.assertEqual(fusion.min_confidence, .60)

    def test_pipeline_passes_selected_classifier_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            diagnostics = Mock()
            config = self._config(
                temp,
                auto_classify_content=True,
                content_classifier_mode="hybrid",
            )
            classifier = Mock()
            classifier.classify.return_value = GenrePrediction(
                VideoGenre.TECH_DEMO, .80,
            )
            with patch(
                "magic_hour_subtitles.pipeline.build_transcript_classifier",
                return_value=classifier,
            ) as build:
                self._run(config, diagnostics)
            build.assert_called_once_with("hybrid")
            classifier.classify.assert_called_once()
            self.assertIs(
                diagnostics.call_args.args[0].content_classification.category,
                ContentCategory.PRODUCT_TECH,
            )

    def test_default_pipeline_does_not_classify_or_enable_category_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            diagnostics = Mock()
            config = self._config(temp)
            with patch("magic_hour_subtitles.pipeline.build_transcript_classifier") as classifier:
                self._run(config, diagnostics)
                classifier.assert_not_called()
            observed = diagnostics.call_args.args[0]
            self.assertIsNone(observed.content_classification)
            self.assertIsNone(observed.style_profile)
            self.assertEqual(observed.resolved_layout.position, "bottom-center-safe")

    def test_cli_exposes_opt_in_flag_and_manual_priority(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "in.mp4"
            source.touch()
            with patch("magic_hour_subtitles.ffmpeg.get_ffmpeg_exe", return_value="ffmpeg"), \
                 patch("magic_hour_subtitles.ffmpeg.get_ffmpeg_version", return_value="test"), \
                 patch("magic_hour_subtitles.ffmpeg.get_video_info", return_value=VideoInfo(640, 360, 30, 1)), \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as pipeline:
                result = CliRunner().invoke(main, [
                    str(source), "--auto-classify-content",
                    "--content-category", "talking-head",
                ])
            self.assertEqual(result.exit_code, 0, result.output)
            config = pipeline.call_args.args[0]
            self.assertTrue(config.auto_classify_content)
            self.assertIs(config.content_category, ContentCategory.TALKING_HEAD)
            self.assertTrue(config.style_v3)
            self.assertTrue(config.dynamic_captions)

    def test_cli_explicit_style_overrides_automatic_v3_default(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "in.mp4"
            source.touch()
            with patch("magic_hour_subtitles.ffmpeg.get_ffmpeg_exe", return_value="ffmpeg"), \
                 patch("magic_hour_subtitles.ffmpeg.get_ffmpeg_version", return_value="test"), \
                 patch("magic_hour_subtitles.ffmpeg.get_video_info", return_value=VideoInfo(640, 360, 30, 1)), \
                 patch("magic_hour_subtitles.pipeline.run_pipeline") as pipeline:
                result = CliRunner().invoke(main, [
                    str(source), "--auto-classify-content", "--style", "baseline",
                ])
            self.assertEqual(result.exit_code, 0, result.output)
            config = pipeline.call_args.args[0]
            self.assertFalse(config.style_v3)
            self.assertFalse(config.dynamic_captions)

    def test_classifier_mode_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                self._config(temp, content_classifier_mode="invalid")


if __name__ == "__main__":
    unittest.main()
