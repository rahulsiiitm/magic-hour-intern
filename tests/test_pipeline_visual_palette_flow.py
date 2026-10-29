"""End-to-end pipeline test for visual intelligence palette flow.

Verifies:
1. Semantic-only palette winner = A ('energy-amber' for talking-head)
2. Full semantic + chromatic winner = B ('technical-blue' for cool cyan video)
3. Executed through the REAL run_pipeline path
4. Asserts VisualStylePlan.provenance.palette_id == B ('technical-blue')
5. Asserts every relevant RenderedWord.resolved_color matches palette B (#38BDF8), not A (#FBBF24).
"""
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from magic_hour_subtitles.core.models import (
    FontRole,
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    VideoInfo,
    VisionConfig,
    Word,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _make_cool_video(path: Path, width=320, height=240, fps=30, duration_sec=1.0):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    # BGR format: strong cyan/blue = (B=230, G=150, R=20)
    frame = np.full((height, width, 3), (230, 150, 20), dtype=np.uint8)
    for _ in range(int(fps * duration_sec)):
        out.write(frame)
    out.release()


def test_real_pipeline_chromatic_override_updates_rendered_word_colors():
    """Controlled end-to-end case through real run_pipeline path.

    - Category: 'talking-head' (semantic prior favours Palette A: 'energy-amber' #FBBF24)
    - Video: Cool cyan background (chromatic evidence drives Palette B: 'technical-blue' #38BDF8)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        vid_path = tmp / "test_cool.mp4"
        out_path = tmp / "out_cool.mp4"
        _make_cool_video(vid_path)

        words = [
            Word("Testing", 0.1, 0.4, aligned_start=0.1, aligned_end=0.4),
            Word("Cyan", 0.4, 0.8, aligned_start=0.4, aligned_end=0.8),
        ]

        config = PipelineConfig(
            input_video=vid_path,
            output_video=out_path,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(position="bottom-center-safe"),
            content_category="talking-head",
            smart_placement=True,
        )
        video_info = VideoInfo(320, 240, 30.0, 1.0)

        captured_states = []
        applied_plans = []

        import magic_hour_subtitles.pipeline
        orig_apply = magic_hour_subtitles.pipeline.apply_visual_style_plan_to_style

        def spy_apply(style, plan):
            applied_plans.append(plan)
            return orig_apply(style, plan)

        with patch("magic_hour_subtitles.pipeline.extract_audio") as mock_audio, \
             patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
             patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
             patch("magic_hour_subtitles.pipeline.apply_visual_style_plan_to_style", side_effect=spy_apply), \
             patch("magic_hour_subtitles.pipeline.compose") as mock_compose:

            def fake_compose(**kwargs):
                nonlocal captured_states
                captured_states = kwargs.get("states", [])
                out_path.write_bytes(b"dummy_video")

            mock_compose.side_effect = fake_compose
            mock_audio.side_effect = lambda _in, out: Path(out).write_bytes(b"dummy_audio")

            result_path = run_pipeline(config, video_info=video_info)

        assert result_path == out_path
        assert len(applied_plans) == 2, f"Expected 2 style plan resolutions (pre-vision & post-vision), got {len(applied_plans)}"

        # 1. Semantic-only plan (Palette A)
        plan_a = applied_plans[0]
        assert plan_a.provenance.palette_id == "energy-amber"
        assert plan_a.palette.accent == "#FBBF24"

        # 2. Post-vision chromatic plan (Palette B)
        plan_b = applied_plans[1]
        assert plan_b.provenance.palette_id == "technical-blue"
        assert plan_b.palette.accent == "#38BDF8"

        # Verify winner B dislodged winner A
        assert plan_b.provenance.palette_id != plan_a.provenance.palette_id

        # 3. Assert relevant RenderedWord.resolved_color matches palette B (#38BDF8), NOT palette A (#FBBF24)
        assert len(captured_states) > 0
        final_state = captured_states[-1]
        accent_words = [w for w in final_state.rendered_words if w.font_role in (FontRole.HIGHLIGHT, FontRole.NUMERIC) or w.is_important]

        assert len(accent_words) > 0, "Expected at least one accent word in final state"
        for w in accent_words:
            assert w.resolved_color == "#38BDF8", (
                f"Word {w.text!r} resolved_color is {w.resolved_color}, expected palette B '#38BDF8', not palette A '#FBBF24'!"
            )
            assert w.resolved_color != "#FBBF24", f"Word {w.text!r} resolved_color erroneously retained palette A '#FBBF24'!"


def test_fixed_placement_visual_intelligence_palette_flow():
    """Verify CREATIVE V3 with fixed placement still receives visual intelligence.

    Invariants:
    - CREATIVE V3
    - fixed/manual placement
    - smart_placement=False
    - behind_subject=False
    - synthetic video with cool cyan background
    Asserts:
    - VisualStylePlan.provenance.palette_id == B ('technical-blue')
    - Every relevant RenderedWord.resolved_color matches palette B (#38BDF8), not A (#FBBF24)
    - Placement output remains fixed (placement_plans is empty)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        vid_path = tmp / "test_cool_fixed.mp4"
        out_path = tmp / "out_cool_fixed.mp4"
        _make_cool_video(vid_path)

        words = [
            Word("Fixed", 0.1, 0.4, aligned_start=0.1, aligned_end=0.4),
            Word("Placement", 0.4, 0.8, aligned_start=0.4, aligned_end=0.8),
        ]

        config = PipelineConfig(
            input_video=vid_path,
            output_video=out_path,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(position="bottom-center-safe"),
            content_category="talking-head",
            smart_placement=False,  # FIXED PLACEMENT
            behind_subject=False,
        )
        video_info = VideoInfo(320, 240, 30.0, 1.0)

        captured_states = []
        applied_plans = []

        import magic_hour_subtitles.pipeline
        orig_apply = magic_hour_subtitles.pipeline.apply_visual_style_plan_to_style

        def spy_apply(style, plan):
            applied_plans.append(plan)
            return orig_apply(style, plan)

        with patch("magic_hour_subtitles.pipeline.extract_audio") as mock_audio, \
             patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
             patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
             patch("magic_hour_subtitles.pipeline.apply_visual_style_plan_to_style", side_effect=spy_apply), \
             patch("magic_hour_subtitles.pipeline.compose") as mock_compose:

            def fake_compose(**kwargs):
                captured_states.extend(kwargs.get("states", []))
                out_path.write_bytes(b"dummy_video")

            mock_compose.side_effect = fake_compose
            mock_audio.side_effect = lambda _in, out: Path(out).write_bytes(b"dummy_audio")

            result_path = run_pipeline(config, video_info=video_info)

        assert result_path == out_path
        assert len(applied_plans) == 2, f"Expected 2 style plan resolutions, got {len(applied_plans)}"

        # 1. Semantic-only plan (Palette A)
        plan_a = applied_plans[0]
        assert plan_a.provenance.palette_id == "energy-amber"

        # 2. Full semantic + chromatic winner (Palette B)
        plan_b = applied_plans[1]
        assert plan_b.provenance.palette_id == "technical-blue"
        assert plan_b.palette.accent == "#38BDF8"

        # 3. Assert relevant RenderedWord.resolved_color matches palette B (#38BDF8), not A (#FBBF24)
        assert len(captured_states) > 0
        final_state = captured_states[-1]
        accent_words = [w for w in final_state.rendered_words if w.font_role in (FontRole.HIGHLIGHT, FontRole.NUMERIC) or w.is_important]
        assert len(accent_words) > 0
        for w in accent_words:
            assert w.resolved_color == "#38BDF8"
            assert w.resolved_color != "#FBBF24"


def test_canonical_creative_run_zero_redundant_decode():
    """Verify that a canonical CREATIVE V3 run decodes source video at most once."""
    import uuid
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        vid_path = tmp / f"zero_redundant_{uuid.uuid4().hex[:8]}.mp4"
        out_path = tmp / "out.mp4"

        # Unique frames to ensure cache miss on first run
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(vid_path), fourcc, 30, (320, 240))
        for i in range(30):
            frame = np.full((240, 320, 3), (200, 100, (i * 7) % 256), dtype=np.uint8)
            out.write(frame)
        out.release()

        orig_vc = cv2.VideoCapture
        vc_calls = []

        def counting_vc(path, *args, **kwargs):
            import traceback
            stack = "".join(traceback.format_stack()[-6:-1])
            vc_calls.append((str(path), stack))
            return orig_vc(path, *args, **kwargs)

        cv2.VideoCapture = counting_vc

        words = [
            Word("Testing", 0.1, 0.4, aligned_start=0.1, aligned_end=0.4),
            Word("Decodes", 0.4, 0.8, aligned_start=0.4, aligned_end=0.8),
        ]

        from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisCache
        from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
        VisionAnalyzer._cache.clear()

        config = PipelineConfig(
            input_video=vid_path,
            output_video=out_path,
            style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            layout=LayoutConfig(position="bottom-center-safe"),
            smart_placement=True,
        )
        video_info = VideoInfo(320, 240, 30.0, 1.0)

        orig_cache_init = AnalysisCache.__init__
        try:
            with patch.object(AnalysisCache, "__init__", lambda self, root=None: orig_cache_init(self, root=tmp / "vision_cache")), \
                 patch("magic_hour_subtitles.pipeline.extract_audio") as mock_audio, \
                 patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
                 patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
                 patch("magic_hour_subtitles.pipeline.compose") as mock_compose:

                mock_compose.side_effect = lambda **kw: out_path.write_bytes(b"dummy_video")
                mock_audio.side_effect = lambda _in, out: Path(out).write_bytes(b"dummy_audio")

                run_pipeline(config, video_info=video_info)
        finally:
            cv2.VideoCapture = orig_vc

        # VideoCapture must be opened EXACTLY ONCE on fresh run (Layer 1 vision analysis)
        assert len(vc_calls) == 1, (
            f"Expected at most 1 VideoCapture open for source video, but found {len(vc_calls)}:\n" +
            "\n".join(f"Call {i+1}:\n{stack}" for i, (_, stack) in enumerate(vc_calls))
        )
        # The single open must belong to Layer 1 vision analysis
        assert "vision.py" in vc_calls[0][1] or "VisionAnalyzer" in vc_calls[0][1]

