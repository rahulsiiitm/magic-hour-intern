"""Validation of manual content format overrides, precedence, and evaluation."""

import json
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from magic_hour_subtitles._3_creative.style.caption_style_presets import CaptionStylePresetName
from magic_hour_subtitles._1_understanding.classification_evaluation import (
    ClassificationMetrics,
    ClassificationSample,
    evaluate_classifier,
)
from magic_hour_subtitles.cli import main
from magic_hour_subtitles._1_understanding.content_classification import (
    ContentClassification,
    GenreCandidate,
    GenrePrediction,
    VideoGenre,
    genre_to_content_category,
)
from magic_hour_subtitles._1_understanding.content_profile import (
    ContentFormat,
    PresentationFormat,
    category_to_content_format,
    format_to_content_category,
    genre_to_content_format,
)
from magic_hour_subtitles._3_creative.semantics.creative_profile import VisualCharacter, VisualDensity
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._2_speech.prominence import WordProminence
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from web.server import build_pipeline_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def test_format_mapping_helpers():
    assert genre_to_content_format(VideoGenre.PODCAST) is ContentFormat.PODCAST_INTERVIEW
    assert genre_to_content_format(VideoGenre.PRODUCT_REVIEW) is ContentFormat.PRODUCT_DEMO
    assert genre_to_content_format(VideoGenre.UNKNOWN) is ContentFormat.UNKNOWN
    assert category_to_content_format(ContentCategory.TALKING_HEAD) is ContentFormat.TALKING_HEAD
    assert format_to_content_category(ContentFormat.PRODUCT_DEMO) is ContentCategory.PRODUCT_TECH
    assert format_to_content_category(ContentFormat.UNKNOWN) is ContentCategory.OTHER


def test_content_classification_format_property():
    classification = ContentClassification(VideoGenre.PODCAST, ContentCategory.PODCAST_INTERVIEW, 0.9)
    assert classification.format is ContentFormat.PODCAST_INTERVIEW


def test_classification_evaluation_computes_format_accuracy():
    class DummyClassifier:
        def classify(self, text):
            return GenrePrediction(VideoGenre.PODCAST, 0.9)

    samples = (
        ClassificationSample("1", "hello", VideoGenre.PODCAST, ContentCategory.PODCAST_INTERVIEW),
        ClassificationSample("2", "world", VideoGenre.INTERVIEW, ContentCategory.PODCAST_INTERVIEW),
        ClassificationSample("3", "code", VideoGenre.TUTORIAL, ContentCategory.EDUCATIONAL_TUTORIAL),
    )
    metrics = evaluate_classifier(DummyClassifier(), samples)
    assert isinstance(metrics, ClassificationMetrics)
    # Samples 1 and 2 both have format PODCAST_INTERVIEW which DummyClassifier predicted!
    assert metrics.format_accuracy == pytest.approx(2.0 / 3.0)


def test_cli_accepts_content_format_option():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "--content-format" in result.output
    assert "podcast-interview" in result.output
    assert "product-demo" in result.output


def test_pipeline_with_manual_content_format(tmp_path):
    in_video = tmp_path / "in.mp4"
    in_video.touch()
    out_video = tmp_path / "out.mp4"
    words = [
        Word("this", 0.0, 0.5),
        Word("is", 0.5, 1.0),
        Word("a", 1.0, 1.4),
        Word("product", 1.4, 2.0),
        Word("demo", 2.0, 2.8),
    ]

    config = PipelineConfig(
        input_video=in_video,
        output_video=out_video,
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(position="bottom-center-safe"),
        content_format=ContentFormat.PRODUCT_DEMO,
    )

    def prominence_scores(_audio, plans, *, acoustic_primary=False):
        assert acoustic_primary is False  # Auto (non-kinetic) keeps generic scoring
        return tuple((WordProminence(
            0,
            plan.caption.words[0].text,
            .8,
            .75,
            .8,
            .3,
            plan.semantic_font_roles[0],
            selected=True,
            reasons=("semantic", "acoustic"),
        ),) for plan in plans)

    with (
        patch("magic_hour_subtitles.pipeline.get_video_info", return_value=VideoInfo(1080, 1920, 3.0, 30.0)),
        patch("magic_hour_subtitles.pipeline.sample_visual_intent", return_value=(VisualDensity.MEDIUM, VisualCharacter.NEUTRAL)),
        patch("magic_hour_subtitles.pipeline.transcribe", return_value=words),
        patch("magic_hour_subtitles.pipeline.align_words", return_value=words),
        patch("magic_hour_subtitles.pipeline.extract_audio"),
        patch("magic_hour_subtitles.pipeline.analyze_word_prominence", side_effect=prominence_scores) as prominence,
        patch("magic_hour_subtitles.pipeline.compose", return_value=str(out_video)),
    ):
        diagnostics = Mock()
        run_pipeline(config, video_info=VideoInfo(1080, 1920, 3.0, 30.0), diagnostics_callback=diagnostics)

        diag = diagnostics.call_args.args[0]
        assert diag.content_format_source == "manual"
        assert diag.content_category_source == "manual_format"
        assert diag.content_style_profile is not None
        assert diag.content_style_profile.primary_format is ContentFormat.PRODUCT_DEMO
        assert diag.content_style_profile.category is ContentCategory.PRODUCT_TECH
        assert diag.caption_style_preset is None  # Auto has no manual template identity
        assert diag.caption_style_preset_source == "none"
        assert prominence.called
        # Acoustic stress on "this" must not outrank the technical subject.
        assert diag.caption_plans[0].dynamic_hero_index == 3
        assert diag.creative_diagnostics["prominent_words"]


def test_manual_format_overrides_automatic_classification(tmp_path):
    in_video = tmp_path / "in.mp4"
    in_video.touch()
    out_video = tmp_path / "out.mp4"
    words = [
        Word("welcome", 0.0, 0.5),
        Word("to", 0.5, 0.8),
        Word("our", 0.8, 1.2),
        Word("podcast", 1.2, 2.0),
    ]

    config = PipelineConfig(
        input_video=in_video,
        output_video=out_video,
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(position="bottom-center-safe"),
        auto_classify_content=True,
        content_format=ContentFormat.EDUCATIONAL_TUTORIAL,
    )

    with (
        patch("magic_hour_subtitles.pipeline.get_video_info", return_value=VideoInfo(1080, 1920, 2.5, 30.0)),
        patch("magic_hour_subtitles.pipeline.sample_visual_intent", return_value=(VisualDensity.MEDIUM, VisualCharacter.NEUTRAL)),
        patch("magic_hour_subtitles.pipeline.transcribe", return_value=words),
        patch("magic_hour_subtitles.pipeline.align_words", return_value=words),
        patch("magic_hour_subtitles.pipeline.extract_audio"),
        patch("magic_hour_subtitles.pipeline.compose", return_value=str(out_video)),
    ):
        diagnostics = Mock()
        run_pipeline(config, video_info=VideoInfo(1080, 1920, 2.5, 30.0), diagnostics_callback=diagnostics)

        diag = diagnostics.call_args.args[0]
        assert diag.content_format_source == "manual"
        assert diag.content_style_profile.primary_format is ContentFormat.EDUCATIONAL_TUTORIAL
        assert diag.caption_style_preset is None  # Format evidence does not select a design
        assert diag.caption_style_preset_source == "none"


def test_pipeline_routes_semantics_and_presentation_independently(tmp_path):
    in_video = tmp_path / "in.mp4"
    in_video.touch()
    out_video = tmp_path / "out.mp4"
    words = [
        Word("brain", 0.0, 0.5),
        Word("discipline", 0.5, 1.0),
        Word("changes", 1.0, 1.5),
        Word("habits", 1.5, 2.0),
    ]
    transcript = GenrePrediction(VideoGenre.EDUCATIONAL_EXPLAINER, .82)
    visual = GenrePrediction(VideoGenre.PODCAST, .76)
    classifier = Mock()
    classifier.classify.return_value = transcript
    config = PipelineConfig(
        input_video=in_video,
        output_video=out_video,
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(position="bottom-center-safe"),
        auto_classify_content=True,
    )

    with (
        patch("magic_hour_subtitles.pipeline.get_video_info", return_value=VideoInfo(1080, 1920, 3.0, 30.0)),
        patch("magic_hour_subtitles.pipeline.build_transcript_classifier", return_value=classifier),
        patch("magic_hour_subtitles.pipeline.classify_video_visual", return_value=visual),
        patch("magic_hour_subtitles.pipeline.sample_visual_intent", return_value=(VisualDensity.MEDIUM, VisualCharacter.SOFT)),
        patch("magic_hour_subtitles.pipeline.smart_placement_dependencies_available", return_value=False),
        patch("magic_hour_subtitles.pipeline.transcribe", return_value=words),
        patch("magic_hour_subtitles.pipeline.align_words", return_value=words),
        patch("magic_hour_subtitles.pipeline.extract_audio"),
        patch("magic_hour_subtitles.pipeline.compose", return_value=str(out_video)),
    ):
        diagnostics = Mock()
        run_pipeline(config, video_info=VideoInfo(1080, 1920, 3.0, 30.0), diagnostics_callback=diagnostics)

    diag = diagnostics.call_args.args[0]
    assert diag.content_style_profile.primary_format is ContentFormat.EDUCATIONAL_TUTORIAL
    assert diag.content_style_profile.presentation_format is PresentationFormat.INTERVIEW
    assert diag.semantic_category is ContentCategory.EDUCATIONAL_TUTORIAL
    assert diag.layout_category is ContentCategory.PODCAST_INTERVIEW
    assert diag.caption_style_preset is None  # Format evidence does not select a design
    assert diag.podcast_format is None
    # The existing Auto route scores a bounded palette; it does not inherit
    # the old profile-selected manual template's palette.
    provenance = diag.creative_diagnostics["visual_style_plan"]["provenance"]
    assert provenance["source"] == "palette_registry"
    assert provenance["candidate_scores"]


def test_web_server_build_pipeline_config_content_format():
    params = {
        "engine": "creative",
        "content_format": "educational-tutorial",
    }
    cfg = build_pipeline_config("in.mp4", "out.mp4", params, device="cpu", compute_type="int8")
    assert cfg.content_format is ContentFormat.EDUCATIONAL_TUTORIAL
    assert cfg.style.caption_style_mode is CaptionStyleMode.DYNAMIC
    assert cfg.auto_classify_content is True

    # "auto" or empty normalizes to None
    params_auto = {
        "engine": "creative",
        "content_format": "auto",
    }
    cfg_auto = build_pipeline_config("in.mp4", "out.mp4", params_auto, device="cpu", compute_type="int8")
    assert cfg_auto.content_format is None


def test_pipeline_config_rejects_unknown_content_format(tmp_path):
    with pytest.raises(ValueError, match="not a valid ContentFormat"):
        PipelineConfig(
            input_video="in.mp4",
            output_video=tmp_path / "out.mp4",
            style=StyleConfig(),
            layout=LayoutConfig(),
            ai_creative=False,
            content_format="made-up-format",
        )
