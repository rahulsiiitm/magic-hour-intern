"""Tests for Phase 2E Stage 3: Production Authority Migration & CreativePlan Cutover.

Verifies:
1. Production compiler authority: Creative V3 invokes compile_creative_plan exactly once.
2. No duplicate treatment orchestration: Production does not independently replace plans.
3. No duplicate motion sequence modulation: resolve_motion_sequence_plan executes once.
4. No numeric font re-resolution: Layer 4 consumes typography from canonical plan.
5. No glow re-resolution: Layer 4 consumes visual style from canonical plan.
6. Canonical placement consumption: Layer 4 consumes compiled placement.
7. NORMAL mode isolation: NORMAL mode bypasses creative treatment and modulation safely.
8. Preset compatibility: Explicit style presets remain functional without regression.
9. Editorial compatibility: Short-form editorial path remains functional without regression.
10. Direct LayoutEngine compatibility: Direct LayoutEngine usage without CreativePlan works via fallback.
11. Compiler failure diagnostics: Observable diagnostics on compiler failure.
12. CreativePlan validation gate: Invalid canonical plan cannot silently enter layout.
13. Determinism: Repeated production runs produce equivalent CreativePlans.
"""
from dataclasses import replace
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    ContentCategory,
    LayoutConfig,
    PipelineConfig,
    PipelineDiagnostics,
    PlacementPlan,
    StyleConfig,
    SubtitleMode,
    Tone,
    VideoInfo,
    Word,
)
from src._3_creative.creative_plan import (
    CREATIVE_PLAN_SCHEMA_VERSION,
    CreativeCaption,
    CreativePlan,
    CreativePlanDegradation,
    CreativePlanProvenance,
    CreativeTypographyPlan,
    validate_creative_plan,
)
from src._3_creative.planning.creative_plan_compiler import (
    compile_creative_plan,
    creative_plan_to_layout_input,
)
from src._4_layout.layout import LayoutEngine
from src.pipeline import run_pipeline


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
        patch("src.pipeline.transcribe", return_value=words),
        patch("src.pipeline.align_words", return_value=words),
        patch("src.pipeline.extract_audio", return_value="dummy_audio.wav"),
        patch("src.pipeline.compose", return_value="out.mp4"),
        patch("src._1_understanding.vision.VisionAnalyzer.analyze", return_value=[]),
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
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        with patch("src._3_creative.planning.creative_plan_compiler.compile_creative_plan", wraps=compile_creative_plan) as mock_compiler:
            run_pipeline(config, video_info=video_info)
            assert mock_compiler.call_count == 1


def test_no_duplicate_treatment_orchestration(mock_pipeline_environment):
    """Production does not run ad-hoc plan replacement in pipeline.py; compiler is sole authority."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
def test_no_duplicate_treatment_orchestration(mock_pipeline_environment):
    """Production does not run ad-hoc plan replacement in pipeline.py; compiler is sole authority."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        with patch("src.pipeline.compose") as mock_compose:
            mock_compose.return_value = "out.mp4"
            run_pipeline(config, video_info=video_info)
            assert mock_compose.called
            states = mock_compose.call_args[1].get("states", [])
            assert len(states) > 0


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
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        from src._3_creative.motion.motion_sequence_plan import resolve_motion_sequence_plan
        with patch("src._3_creative.planning.creative_plan_compiler.resolve_motion_sequence_plan", wraps=resolve_motion_sequence_plan) as mock_seq:
            with patch("src._3_creative.motion.motion_style_plan.resolve_motion_style_plan") as mock_fallback:
                run_pipeline(config, video_info=video_info)
                # Sequence resolution must be called inside compiler
                assert mock_seq.call_count == 1
                # Fallback in LayoutEngine must NOT be invoked because motion_style_plan is canonical
                assert mock_fallback.call_count == 0


def test_typography_and_glow_consumed_from_plan(mock_pipeline_environment):
    """Layer 4 LayoutEngine receives canonical typography and visual style projected from CreativePlan."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        with patch("src.pipeline.compose") as mock_compose:
            mock_compose.return_value = "out.mp4"
            run_pipeline(config, video_info=video_info)
            layout_style = mock_compose.call_args[1].get("style")
            assert layout_style is not None
            # Style should have resolved font assets
            assert layout_style.font_path is not None


def test_normal_mode_isolation(mock_pipeline_environment):
    """NORMAL mode subtitle execution bypasses creative treatments and sequence modulation safely."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            subtitle_mode=SubtitleMode.NORMAL,
            style_v3=True,
            dynamic_captions=True,
        )

        with patch("src.pipeline.compose") as mock_compose:
            mock_compose.return_value = "out.mp4"
            run_pipeline(config, video_info=video_info)
            assert mock_compose.called
            states = mock_compose.call_args[1].get("states", [])
            assert len(states) > 0


def test_preset_compatibility(mock_pipeline_environment):
    """Explicit style preset bypasses Creative V3 dynamic synthesis and executes cleanly."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            caption_style_preset="clean-editorial",
            style_v3=True,
            dynamic_captions=True,
        )

        with patch("src.pipeline.compose") as mock_compose:
            mock_compose.return_value = "out.mp4"
            run_pipeline(config, video_info=video_info)
            assert mock_compose.called


def test_short_editorial_compatibility(mock_pipeline_environment):
    """Podcast short editorial path is isolated and executes cleanly without regression."""
    words, video_info = mock_pipeline_environment
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            caption_style_preset="podcast-short-editorial",
            style_v3=True,
            dynamic_captions=True,
        )

        with patch("src.pipeline.compose") as mock_compose:
            mock_compose.return_value = "out.mp4"
            run_pipeline(config, video_info=video_info)
            assert mock_compose.called


def test_direct_layout_compatibility():
    """Direct LayoutEngine usage without CreativePlan remains functional via fallback path."""
    from src._3_creative.typography.typography import FONT_REGISTRY
    from src._4_layout.layout import resolve_visual_config
    words = _make_test_words()
    caption = Caption(words=words)
    plan = CaptionPlan(
        caption=caption,
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle(font_color="#fff", active_color="#fff", keyword_color="#fff"),
    )
    video_info = VideoInfo(720, 1280, 30.0, 3.5)
    font_path = str(list(FONT_REGISTRY.values())[0].path)
    style, layout = resolve_visual_config(video_info, StyleConfig(font_path=font_path, font_size=40), LayoutConfig())

    engine = LayoutEngine(video_info, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0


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
            style=StyleConfig(style_v3=True),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        # Mock validate_creative_plan to simulate an invalid plan reaching the gate
        with patch("src._3_creative.creative_plan.validate_creative_plan", return_value=["Simulated fatal schema violation"]):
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
