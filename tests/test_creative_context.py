from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from unittest.mock import patch

import pytest

from magic_hour_subtitles._2_speech.canonical_speech import (
    SPEECH_PLAN_SCHEMA_VERSION,
    CanonicalSpeechPlan,
    SpeechProvenance,
)
from magic_hour_subtitles._3_creative.creative_context import (
    CREATIVE_CONTEXT_SCHEMA_VERSION,
    CreativeContext,
)
from magic_hour_subtitles._3_creative.semantics.creative_profile import VisualCharacter, VisualDensity
from magic_hour_subtitles._3_creative.style.content_style_policies import SubtitleMode
from magic_hour_subtitles.core.models import (
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    SubtitleState,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _speech_plan() -> CanonicalSpeechPlan:
    provenance = SpeechProvenance(
        asr_engine="test",
        asr_package_version="1",
        requested_model="test",
        requested_device="cpu",
        requested_compute_type="int8",
        fallback_model="test",
        effective_model="test",
        effective_device="cpu",
        effective_compute_type="int8",
        language="en",
        speech_timing=False,
        prompt_fingerprint=None,
        script_correction_applied=False,
        script_content_hash=None,
        alignment_applied=False,
        alignment_model="test",
        alignment_revision="1",
        alignment_language="en",
        alignment_state="disabled",
        normalization_stages=(),
    )
    return CanonicalSpeechPlan(SPEECH_PLAN_SCHEMA_VERSION, "en", (), provenance)


def test_context_is_frozen_and_preserves_exact_references():
    video = VideoInfo(640, 360, 30.0, 1.0)
    speech = _speech_plan()
    analysis = object()
    classification = object()
    profile = object()
    context = CreativeContext(
        CREATIVE_CONTEXT_SCHEMA_VERSION,
        video,
        speech,
        analysis,
        classification,
        profile,
    )

    assert context.video_info is video
    assert context.speech is speech
    assert context.analysis is analysis
    assert context.classification is classification
    assert context.content_profile is profile
    with pytest.raises(FrozenInstanceError):
        context.analysis = None


def test_context_accepts_optional_evidence_and_has_only_v1_fields():
    context = CreativeContext(
        CREATIVE_CONTEXT_SCHEMA_VERSION,
        VideoInfo(640, 360, 30.0, 1.0),
        _speech_plan(),
        None,
        None,
        None,
    )

    assert context.analysis is context.classification is context.content_profile is None
    assert {field.name for field in fields(context)} == {
        "schema_version",
        "video_info",
        "speech",
        "analysis",
        "classification",
        "content_profile",
    }
    for forbidden in (
        "words", "frames", "occupancy", "creative_profile", "caption_plans",
        "prosody", "fonts", "colors", "allowed_anchors", "placement",
        "layout", "animation", "cache_diagnostics",
    ):
        assert not hasattr(context, forbidden)


@pytest.mark.parametrize(
    ("mode", "expects_context"),
    ((SubtitleMode.CREATIVE, True), (SubtitleMode.NORMAL, False)),
)
def test_pipeline_exposes_context_only_for_creative_without_extra_work(
    tmp_path: Path, mode: SubtitleMode, expects_context: bool
):
    source = tmp_path / "input.mp4"
    source.write_bytes(b"video")
    diagnostics = []
    words = [Word("hello", 0.0, 0.5)]
    config = PipelineConfig(
        input_video=source,
        output_video=tmp_path / "output.mp4",
        style=StyleConfig(font_path="font.ttf", font_size=40, caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(),
        subtitle_mode=mode,
        ai_creative=expects_context,
        smart_placement=False,
    )

    with patch("magic_hour_subtitles.pipeline.extract_audio") as extract, patch(
        "magic_hour_subtitles.pipeline.transcribe", return_value=words
    ) as transcribe, patch("magic_hour_subtitles.pipeline.LayoutEngine") as layout_engine, patch(
        "magic_hour_subtitles.pipeline.align_words", side_effect=lambda _path, incoming, **_kwargs: incoming
    ), patch("magic_hour_subtitles.pipeline.compose") as compose, patch(
        "magic_hour_subtitles.pipeline.build_analysis_bundle"
    ) as build_analysis, patch("magic_hour_subtitles.pipeline.sample_visual_intent") as sample_visual, patch(
        "magic_hour_subtitles.pipeline.build_transcript_classifier"
    ) as build_classifier, patch(
        "magic_hour_subtitles.pipeline.classify_video_visual"
    ) as classify_visual, patch(
        "magic_hour_subtitles._3_creative.planning.creative_planning.runtime.run_contextual_planning"
    ) as contextual_planning:
        build_analysis.side_effect = RuntimeError("analysis unavailable")
        sample_visual.return_value = (VisualDensity.MEDIUM, VisualCharacter.NEUTRAL)
        layout_engine.return_value.build_dynamic_states.return_value = [
            SubtitleState(start=0.0, end=0.5)
        ]
        contextual_planning.return_value = (
            [SubtitleState(start=0.0, end=0.5)],
            [],
            {"status": "applied"},
        )
        run_pipeline(
            config,
            video_info=VideoInfo(640, 360, 30.0, 1.0),
            diagnostics_callback=diagnostics.append,
        )

    assert extract.call_count <= 1
    assert transcribe.call_count == 1
    assert sample_visual.call_count == 1
    build_classifier.assert_not_called()
    classify_visual.assert_not_called()
    assert compose.call_args.kwargs["states"] == [SubtitleState(start=0.0, end=0.5)]
    diagnostic = diagnostics[0]
    if expects_context:
        assert diagnostic.creative_context is not None
        assert diagnostic.creative_context.video_info is diagnostic.video_info
        assert diagnostic.creative_context.speech is diagnostic.speech_plan
        assert diagnostic.creative_context.analysis is diagnostic.analysis_bundle
        assert diagnostic.creative_context.classification is diagnostic.content_classification
        assert diagnostic.creative_context.content_profile is diagnostic.content_style_profile
        assert contextual_planning.call_args.kwargs["creative_context"] is diagnostic.creative_context
        assert build_analysis.call_count == 1
    else:
        assert diagnostic.creative_context is None
        contextual_planning.assert_not_called()
        # NORMAL retains its existing visual-analysis path; context adds no pass.
        assert build_analysis.call_count == 1
