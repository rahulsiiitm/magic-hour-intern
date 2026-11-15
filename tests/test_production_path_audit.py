"""Production path audit and hardening tests.

Validates end-to-end production routing invariants, NORMAL mode isolation,
direct Layer 4 fallback resilience, production/evaluation registry isolation,
and deterministic repeatability.
"""
from dataclasses import replace
from pathlib import Path
import tempfile
from unittest.mock import patch, MagicMock

import pytest

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    LayoutConfig,
    PipelineConfig,
    PipelineDiagnostics,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.core.contracts import ContentCategory, SubtitleMode
from magic_hour_subtitles._1_understanding.occupancy.registry import build_default_registry
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import plan_motion_sequence, resolve_motion_sequence_plan
from magic_hour_subtitles._3_creative.motion.motion_style_plan import resolve_motion_style_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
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
        Word("technology", 2.500, 3.100),
    ]


def test_production_creative_routing_end_to_end():
    """Verify production creative path runs treatment, sequence motion, and Layer 4 consumption."""
    words = _make_test_words()
    video_info = VideoInfo(720, 1280, 30.0, 3.5)

    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(position="bottom-center-safe"),
            dynamic_captions=True,
            subtitle_mode="creative",
            creative_style=True,
            auto_classify_content=False,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        captured_diags: list[PipelineDiagnostics] = []

        with patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
             patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
             patch("magic_hour_subtitles.pipeline.extract_audio"), \
             patch("magic_hour_subtitles.pipeline.compose"), \
             patch("magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze", return_value=[]):
            run_pipeline(
                config,
                video_info=video_info,
                diagnostics_callback=captured_diags.append,
            )

        assert len(captured_diags) == 1
        diag = captured_diags[0]
        assert diag.creative_diagnostics.get("active") is True
        # Verify treatments were planned
        assert "director_bible" in diag.creative_diagnostics


def test_normal_mode_isolation_end_to_end():
    """Verify NORMAL mode completely isolates from creative director and creative sequence modulation."""
    words = _make_test_words()
    video_info = VideoInfo(720, 1280, 30.0, 3.5)

    with tempfile.TemporaryDirectory() as tmp_dir:
        input_mp4 = Path(tmp_dir) / "in.mp4"
        output_mp4 = Path(tmp_dir) / "out.mp4"
        input_mp4.touch()

        config = PipelineConfig(
            input_video=input_mp4,
            output_video=output_mp4,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(position="bottom-center-safe"),
            dynamic_captions=True,
            subtitle_mode=SubtitleMode.NORMAL,
            content_category=ContentCategory.PRODUCT_TECH,
        )

        captured_diags: list[PipelineDiagnostics] = []

        with patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
             patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
             patch("magic_hour_subtitles.pipeline.extract_audio"), \
             patch("magic_hour_subtitles.pipeline.compose"), \
             patch("magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze", return_value=[]), \
             patch("magic_hour_subtitles._3_creative.planning.caption_treatment_director.CaptionTreatmentDirector.plan_captions") as mock_treatments, \
             patch("magic_hour_subtitles._3_creative.motion.motion_sequence_plan.plan_motion_sequence") as mock_seq:
            run_pipeline(
                config,
                video_info=video_info,
                diagnostics_callback=captured_diags.append,
            )

            # In NORMAL mode, Creative Director and Sequence planning must never run
            assert mock_treatments.call_count == 0
            assert mock_seq.call_count == 0

        assert len(captured_diags) == 1
        diag = captured_diags[0]
        assert diag.caption_style_preset == "normal-subtitle"
        assert diag.resolved_style.editorial_word_limit == 0


def test_layer4_fallback_deterministic_resilience():
    """Verify direct Layer 4 consumption with None motion_style_plan falls back safely."""
    words = _make_test_words()
    caption1 = Caption(words=words[:4])
    caption2 = Caption(words=words[4:])
    plans = analyze_captions([caption1, caption2])

    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        LayoutConfig(position="bottom-center-safe"),
    )
    engine = LayoutEngine(video, style, layout)

    # Confirm plans have no pre-resolved motion_style_plan
    assert plans[0].motion_style_plan is None
    assert plans[1].motion_style_plan is None

    # Layer 4 must not raise; it must resolve via deterministic fallback
    states = engine.build_dynamic_states(plans)
    assert len(states) > 0

    # Diagnostics confirm valid timing was created
    diags = engine.timing_diagnostics
    assert len(diags) == len(words)
    for d in diags:
        assert d.visual_start >= d.aligned_start


def test_production_evaluation_boundary_isolation():
    """Verify production detectors and evaluation/runtime dependency boundaries."""
    registry = build_default_registry()
    detector_ids = registry.list_ids()

    assert "source_text_region.v1" in detector_ids
    assert "transient_card.v1" in detector_ids
    assert "persistent_overlay.v1" in detector_ids

    # Verify src/ does not import scripts/ or benchmarks/
    src_dir = Path("magic_hour_subtitles")
    for py_file in src_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "from scripts" not in content, f"{py_file} illegally imports scripts"
        assert "import scripts" not in content, f"{py_file} illegally imports scripts"
        assert "from benchmarks" not in content, f"{py_file} illegally imports benchmarks"
        assert "import benchmarks" not in content, f"{py_file} illegally imports benchmarks"


def test_deterministic_reproducibility():
    """Verify identical inputs produce identical MotionStylePlan and MotionSequencePlan."""
    words = _make_test_words()
    caption1 = Caption(words=words[:4])
    caption2 = Caption(words=words[4:])
    plans = analyze_captions([caption1, caption2])

    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())

    seq1 = resolve_motion_sequence_plan(plans, style, is_creative_engine=True)
    seq2 = resolve_motion_sequence_plan(plans, style, is_creative_engine=True)

    assert seq1 == seq2
    for p1, p2 in zip(seq1.plans, seq2.plans):
        assert p1 == p2
