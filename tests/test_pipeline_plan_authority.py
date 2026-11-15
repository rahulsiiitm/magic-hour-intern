"""Canonical compiler authority, validation, determinism and speech projection."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest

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
from magic_hour_subtitles.core.contracts import ContentCategory
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (
    compile_creative_plan,
    creative_plan_to_layout_input,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _make_test_words() -> list[Word]:
    return [
        Word("Welcome", 0.100, 0.450),
        Word("to", 0.450, 0.600),
        Word("the", 0.600, 0.750),
        Word("show", 0.750, 1.200),
        Word("today", 1.250, 1.800),
        Word("we", 1.850, 2.000),
        Word("discuss", 2.000, 2.500),
        Word("100", 2.500, 3.100),
    ]


@pytest.fixture
def mock_pipeline_environment():
    """Set up mocks for audio, transcription, and vision to run end-to-end pipeline in memory."""
    words = _make_test_words()
    video_info = VideoInfo(720, 1280, 30.0, 3.5)

    with (
        patch("magic_hour_subtitles.pipeline.transcribe", return_value=words),
        patch("magic_hour_subtitles.pipeline.align_words", return_value=words),
        patch("magic_hour_subtitles.pipeline.extract_audio", return_value="dummy_audio.wav"),
        patch("magic_hour_subtitles.pipeline.compose", return_value="out.mp4"),
        patch("magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze", return_value=[]),
    ):
        yield words, video_info


def test_production_compiler_authority_invoked_once(mock_pipeline_environment):
    """Creative V3 production path invokes compile_creative_plan exactly once."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(),
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        from magic_hour_subtitles._3_creative.planning.caption_treatment_director import CaptionTreatmentDirector
        resolve_treatments = CaptionTreatmentDirector.plan_captions
        with patch("magic_hour_subtitles._3_creative.planning.creative_plan_compiler.compile_creative_plan",
                   wraps=compile_creative_plan) as mock_compiler, \
             patch.object(CaptionTreatmentDirector, "plan_captions", autospec=True,
                          side_effect=resolve_treatments) as mock_treatments:
            run_pipeline(config, video_info=video_info)
            assert mock_compiler.call_count == 1
            assert mock_treatments.call_count == 1


def test_no_duplicate_motion_modulation(mock_pipeline_environment):
    """Stage 3/4 sequence modulation occurs exactly once; Layer 4 consumes canonical plan without fallback."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(),
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import resolve_motion_sequence_plan
        with patch("magic_hour_subtitles._3_creative.planning.creative_plan_compiler.resolve_motion_sequence_plan", wraps=resolve_motion_sequence_plan) as mock_seq:
            with patch("magic_hour_subtitles._3_creative.motion.motion_style_plan.resolve_motion_style_plan") as mock_fallback:
                run_pipeline(config, video_info=video_info)
                # Sequence resolution must be called inside compiler
                assert mock_seq.call_count == 1
                # Fallback in LayoutEngine must NOT be invoked because motion_style_plan is canonical
                assert mock_fallback.call_count == 0


def test_creative_plan_validation_gate_fails_on_invalid_plan(mock_pipeline_environment):
    """Invalid CreativePlan cannot enter Layer 4 layout; compilation failure is observable."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(),
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        # Mock validate_creative_plan to simulate an invalid plan reaching the gate
        with patch("magic_hour_subtitles._3_creative.creative_plan.validate_creative_plan", return_value=["Simulated fatal schema violation"]):
            with pytest.raises(ValueError, match="failed validation"):
                run_pipeline(config, video_info=video_info)


def test_deterministic_creative_plan_repeatability():
    """Repeated compilation on same inputs produces identical CreativePlans."""
    words = _make_test_words()
    caption = Caption(words=words)
    plan = CaptionPlan(
        caption=caption,
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle(font_color="#fff", active_color="#fff", keyword_color="#fff"),
    )
    video_info = VideoInfo(720, 1280, 30.0, 3.5)
    style = StyleConfig()
    layout = LayoutConfig()

    plan1 = compile_creative_plan([plan], video_info, style=style, layout=layout, video_name="test.mp4")
    plan2 = compile_creative_plan([plan], video_info, style=style, layout=layout, video_name="test.mp4")

    assert plan1.plan_id == plan2.plan_id
    assert len(plan1.captions) == len(plan2.captions)
    assert plan1.to_dict() == plan2.to_dict()


def test_creative_plan_to_layout_input_preserves_speech_truth():
    """creative_plan_to_layout_input preserves all word tokens, starts, ends, and boundaries."""
    words = _make_test_words()
    caption = Caption(words=words)
    orig_plan = CaptionPlan(
        caption=caption,
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle(font_color="#fff", active_color="#fff", keyword_color="#fff"),
    )
    video_info = VideoInfo(720, 1280, 30.0, 3.5)
    style = StyleConfig()
    layout = LayoutConfig()

    compiled = compile_creative_plan([orig_plan], video_info, style=style, layout=layout, video_name="test.mp4")
    projected_plans, projected_placements, projected_style = creative_plan_to_layout_input(compiled, [orig_plan], style)

    assert len(projected_plans) == 1
    p = projected_plans[0]
    assert [w.text for w in p.caption.words] == [w.text for w in orig_plan.caption.words]
    assert [w.start for w in p.caption.words] == [w.start for w in orig_plan.caption.words]
    assert [w.end for w in p.caption.words] == [w.end for w in orig_plan.caption.words]
    assert p.treatment_plan is not None
    assert p.motion_style_plan is not None
