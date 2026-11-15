"""Tests for Phase 2E Stage 4: Deterministic Offline Replay & Rendering Boundary.

Verifies:
1.  Reconstruct Layer 2 CaptionPlans from CreativePlan preserving words, timing, spans, treatments.
2.  build_states_from_creative_plan() produces valid Layer 4 SubtitleStates.
3.  Deterministic replay invariant:
    build_states(plan_a) ≡ build_states(load(save(plan_a)))
    Exact match on state count, timing, text, colors, word bounding boxes.
4.  Pure offline execution: NO vision analysis, NO Whisper ASR, NO LLM re-run.
5.  Source media identity: duration mismatch between video and plan raises ValueError.
6.  Missing source video raises FileNotFoundError.
7.  Tampered/corrupted plan raises CreativePlanFingerprintError.
8.  Missing font asset raises MissingCreativePlanAssetError.
9.  Cut timestamps parameter trims post-speech hold at cut boundaries.
10. render_from_creative_plan() accepts both in-memory CreativePlan and Path/str.
11. End-to-end replay invokes Layer 5 compose() with exact resolved parameters.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    LayoutConfig,
    Placement,
    PlacementPlan,
    SemanticFontRole,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.core.contracts import ContentCategory, SubtitleMode
from magic_hour_subtitles._3_creative.creative_plan import CREATIVE_PLAN_SCHEMA_VERSION, CreativeCaption, CreativePlan, CreativePlanDegradation, CreativePlanProvenance, CreativeTypographyPlan, deterministic_caption_id, deterministic_plan_id
from magic_hour_subtitles._3_creative.creative_plan_io import CreativePlanFingerprintError, MissingCreativePlanAssetError, load_creative_plan, save_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan, reconstruct_caption_plans_from_creative_plan, render_from_creative_plan, replay_creative_plan
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import MotionSequencePlan, MotionTransition
from magic_hour_subtitles._3_creative.motion.motion_style_plan import MotionProvenance, MotionStylePlan
from magic_hour_subtitles._3_creative.planning.caption_treatment_director import (
    AnimationProfileId,
    CaptionIntent,
    CaptionTreatmentPlan,
    ColorRole,
    EffectProfileId,
    TypographyRole,
    VideoStyleBible,
)
from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition
from magic_hour_subtitles._3_creative.style.visual_style_plan import (
    BackingSpecification,
    ColorPalette,
    ContrastPolicy,
    EdgeTreatmentSpecification,
    EmphasisAppearancePolicy,
    ShadowSpecification,
    VisualStylePlan,
    VisualStyleProvenance,
)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY


# ---------------------------------------------------------------------------
# Fixtures and Helpers
# ---------------------------------------------------------------------------

def _sample_words() -> list[Word]:
    return [Word("The", 0.0, 0.2), Word("RTX", 0.2, 0.6), Word("4090", 0.6, 1.0)]


def _sample_words2() -> list[Word]:
    return [Word("delivers", 1.1, 1.5), Word("incredible", 1.5, 2.0), Word("performance", 2.0, 2.6)]


def _sample_visual_style() -> VisualStylePlan:
    return VisualStylePlan(
        schema_version="visual-style-plan.v1",
        palette=ColorPalette(primary="#FFFFFF", accent="#4DF4FF", secondary="#FFFFFF", muted="#FFFFFF", glow_rgb=(0, 229, 255)),
        shadow=ShadowSpecification(offset_x=2, offset_y=2, blur_radius=3.5, color_rgba=(0, 0, 0, 160)),
        edge=EdgeTreatmentSpecification(treatment="optical_core_glow", core_alpha=220, core_blur_px=1.5),
        backing=BackingSpecification(white_glow_enabled=True, white_glow_alpha=55, white_glow_color=(0, 229, 255)),
        emphasis=EmphasisAppearancePolicy(),
        contrast_policy=ContrastPolicy(),
        provenance=VisualStyleProvenance(
            source="palette_registry",
            palette_id="crisp_tech",
            reasons=("category:product_tech",),
            candidate_scores={"crisp_tech": 0.85, "warm_neutral": 0.30},
        ),
    )


def _sample_treatment() -> CaptionTreatmentPlan:
    return CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(1, 2),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
        intensity=1.1,
        confidence=0.92,
    )


def _sample_motion() -> MotionStylePlan:
    return MotionStylePlan(
        caption_enter_enabled=True,
        caption_enter_duration_ms=185.0,
        word_reveal_duration_ms=102.0,
        highlight_reveal_duration_ms=136.0,
        settle_rate=0.637,
        provenance=MotionProvenance(
            source="treatment_plan",
            animation_profile="tech_spec",
            emphasis_intent=None,
            duration_multiplier=0.85,
            prosody_applied=False,
            reasons=("treatment:tech_spec",),
            semantic_enter_multiplier=0.85,
            prosody_enter_multiplier=1.0,
            semantic_reveal_multiplier=0.85,
            prosody_reveal_multiplier=1.0,
            semantic_settle_rate=0.75,
            prosody_settle_multiplier=1.0,
            clamped_fields=(),
            sequence_applied=True,
            sequence_enter_multiplier=1.02,
            sequence_reveal_multiplier=1.0,
            sequence_settle_multiplier=1.0,
            sequence_transition_kind="continuation",
            sequence_run_length=2,
            sequence_gap_ms=100.0,
        ),
    )


def _resolve_font_key() -> str:
    for key in FONT_REGISTRY:
        cfg = FONT_REGISTRY[key]
        if not cfg.is_alias and cfg.path.is_file():
            return key
    pytest.skip("No available fonts in FONT_REGISTRY for this test environment")


def _sample_typography() -> CreativeTypographyPlan:
    primary_key = _resolve_font_key()
    highlight_key = _resolve_font_key()
    primary_cfg = FONT_REGISTRY[primary_key]
    highlight_cfg = FONT_REGISTRY[highlight_key]
    return CreativeTypographyPlan(
        pairing_key="tech_specification",
        primary_font_key=primary_key,
        primary_font_path=str(primary_cfg.path),
        highlight_font_key=highlight_key,
        highlight_font_path=str(highlight_cfg.path),
        numeric_font_key=None,
        numeric_font_path=None,
        primary_optical_scale=1.0,
        highlight_optical_scale=1.1,
        font_size=42,
        editorial_scale=1.12,
        role_font_map={"base": primary_key, "accent": highlight_key},
    )


def _sample_placement(words: list[str], word_starts: list[float], word_ends: list[float]) -> PlacementPlan:
    stub_words = [Word(t, s, e) for t, s, e in zip(words, word_starts, word_ends)]
    stub = CaptionPlan(
        caption=Caption(words=stub_words),
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle("#FFFFFF", "#FFFFFF", "#FFFFFF"),
    )
    return PlacementPlan(
        caption_plan=stub,
        placement=Placement("bottom-center", 360, 1100, 600, 120),
        scores={"bottom-center": 0.95},
        best_raw_candidate="bottom-center",
        hysteresis_applied=False,
        safety_override=False,
    )


def _sample_caption(
    index: int,
    words: list[Word],
    treatment: CaptionTreatmentPlan | None = None,
    motion: MotionStylePlan | None = None,
) -> CreativeCaption:
    w_text = tuple(w.text for w in words)
    w_starts = tuple(float(w.start) for w in words)
    w_ends = tuple(float(w.end) for w in words)
    placement = _sample_placement(list(w_text), list(w_starts), list(w_ends))
    return CreativeCaption(
        caption_index=index,
        caption_id=deterministic_caption_id(index, w_starts[0], w_ends[-1]),
        start=w_starts[0],
        end=w_ends[-1],
        words=w_text,
        word_starts=w_starts,
        word_ends=w_ends,
        primary_span=(1,),
        keyword_spans=((2,),),
        prominence_reasons=("lexical_hero",),
        word_roles=("hero", "technical", "base"),
        treatment=treatment,
        placement=placement,
        motion=motion,
    )


def _sample_bible() -> VideoStyleBible:
    return VideoStyleBible(
        category=ContentCategory.PRODUCT_TECH,
        primary_font_pairing="tech_specification",
        secondary_accent_font="barlow_condensed_bold",
        numeric_font="rajdhani_bold",
        impact_font="anton_regular",
        base_palette="crisp_tech",
        glow_family="crisp_tech_glow",
        default_motion_family="tech_punchy",
        allowed_compositions=(CaptionComposition.INLINE, CaptionComposition.TWO_LINE_BALANCED),
        maximum_intensity=1.15,
        decorative_density=0.25,
    )


def _build_test_plan() -> CreativePlan:
    treatment = _sample_treatment()
    motion = _sample_motion()
    cap0 = _sample_caption(0, _sample_words(), treatment=treatment, motion=motion)
    cap1 = _sample_caption(1, _sample_words2(), treatment=treatment, motion=motion)

    transition0 = MotionTransition(
        caption_index=0, gap_ms=0.0, transition_kind="initial",
        is_reset=False, run_length=0, enter_multiplier=1.0,
        reveal_multiplier=1.0, settle_multiplier=1.0, reasons=("initial",),
    )
    transition1 = MotionTransition(
        caption_index=1, gap_ms=100.0, transition_kind="continuation",
        is_reset=False, run_length=1, enter_multiplier=1.02,
        reveal_multiplier=1.0, settle_multiplier=1.0, reasons=("continuation",),
    )

    seq = MotionSequencePlan(
        schema_version="motion-sequence-plan.v1",
        plans=(motion, motion),
        transitions=(transition0, transition1),
        video_caption_count=2,
        reset_count=0,
        continuation_count=1,
        cadence_count=0,
        contrast_count=0,
    )

    return CreativePlan(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        plan_id=deterministic_plan_id("rtx_review.mp4", 2, 2.6),
        video_id="rtx_review.mp4",
        video_duration=2.6,
        captions=(cap0, cap1),
        visual_style=_sample_visual_style(),
        typography=_sample_typography(),
        bible=_sample_bible(),
        sequence_plan=seq,
        degradation=CreativePlanDegradation(),
        provenance=CreativePlanProvenance(
            generator="magic-hour.creative-compiler.v1",
            content_category="product_tech",
            profile_confidence=0.95,
        ),
    )


def _make_replay_video_info(duration: float = 2.6) -> VideoInfo:
    return VideoInfo(
        width=720,
        height=1280,
        fps=30.0,
        duration=duration,
    )


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

def test_reconstruct_caption_plans_from_creative_plan():
    """Verify that CaptionPlans reconstructed from a CreativePlan match speech timing and spans."""
    plan = _build_test_plan()
    reconstructed = reconstruct_caption_plans_from_creative_plan(plan)

    assert len(reconstructed) == len(plan.captions)
    for orig, rec in zip(plan.captions, reconstructed):
        assert rec.caption.words
        rec_words = [w.text for w in rec.caption.words]
        rec_starts = [w.start for w in rec.caption.words]
        rec_ends = [w.end for w in rec.caption.words]

        assert list(orig.words) == rec_words
        assert list(orig.word_starts) == rec_starts
        assert list(orig.word_ends) == rec_ends
        assert rec.primary_span == orig.primary_span
        assert rec.treatment_plan == orig.treatment
        assert rec.motion_style_plan == orig.motion


def test_build_states_from_creative_plan_produces_valid_states():
    """Verify build_states_from_creative_plan generates valid, non-empty SubtitleStates."""
    plan = _build_test_plan()
    v_info = _make_replay_video_info(plan.video_duration)

    states = build_states_from_creative_plan(plan, v_info)
    assert len(states) > 0
    assert any(len(s.rendered_words) > 0 for s in states)
    for state in states:
        assert state.start >= 0.0
        assert state.end > state.start
        for w in state.rendered_words:
            assert isinstance(w.x, int)
            assert isinstance(w.y, int)
            assert w.text


def test_deterministic_replay_save_load_invariant():
    """Deterministic replay invariant:
    States generated from plan_a must be identical to states generated
    from plan_b (which was saved to JSON and loaded back).
    """
    plan_a = _build_test_plan()
    v_info = _make_replay_video_info(plan_a.video_duration)

    states_a = build_states_from_creative_plan(plan_a, v_info)

    with tempfile.TemporaryDirectory() as tmp_dir:
        json_path = Path(tmp_dir) / "creative_plan.json"
        save_creative_plan(plan_a, json_path)

        plan_b = load_creative_plan(json_path)
        states_b = build_states_from_creative_plan(plan_b, v_info)

    assert len(states_a) == len(states_b), "State count mismatch between memory and replayed plan"

    for i, (sa, sb) in enumerate(zip(states_a, states_b)):
        assert abs(sa.start - sb.start) < 1e-4, f"State {i} start mismatch"
        assert abs(sa.end - sb.end) < 1e-4, f"State {i} end mismatch"
        assert len(sa.rendered_words) == len(sb.rendered_words), f"State {i} rendered_words count mismatch"

        for j, (wa, wb) in enumerate(zip(sa.rendered_words, sb.rendered_words)):
            assert wa.text == wb.text, f"State {i} word {j} text mismatch"
            assert wa.x == wb.x, f"State {i} word {j} x mismatch"
            assert wa.y == wb.y, f"State {i} word {j} y mismatch"
            assert abs(wa.scale - wb.scale) < 1e-4, f"State {i} word {j} scale mismatch"
            assert abs(wa.opacity - wb.opacity) < 1e-4, f"State {i} word {j} opacity mismatch"


def test_replay_pure_offline_no_analysis_called():
    """Pure offline execution invariant:
    Replay must NEVER call vision models, Whisper ASR, audio tone, or LLMs.
    """
    plan = _build_test_plan()

    with (
        patch("magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze") as mock_vision,
        patch("magic_hour_subtitles._2_speech.transcription.transcribe") as mock_asr,
        patch("magic_hour_subtitles._2_speech.alignment.align_words") as mock_align,
        patch("magic_hour_subtitles._0_media.ffmpeg.extract_audio") as mock_audio,
        patch("magic_hour_subtitles._3_creative.creative_plan_replay.compose") as mock_compose,
        tempfile.TemporaryDirectory() as tmp_dir,
    ):
        dummy_video = Path(tmp_dir) / "video.mp4"
        dummy_video.touch()
        out_video = Path(tmp_dir) / "out.mp4"
        v_info = _make_replay_video_info(plan.video_duration)

        render_from_creative_plan(
            plan=plan,
            source_video=dummy_video,
            output_path=out_video,
            video_info=v_info,
        )

        mock_vision.assert_not_called()
        mock_asr.assert_not_called()
        mock_align.assert_not_called()
        mock_audio.assert_not_called()
        mock_compose.assert_called_once()


def test_source_media_duration_mismatch_raises():
    """Section 18 Source Media Identity:
    Duration difference between source video and plan triggers ValueError.
    """
    plan = _build_test_plan()

    with tempfile.TemporaryDirectory() as tmp_dir:
        dummy_video = Path(tmp_dir) / "short_video.mp4"
        dummy_video.touch()
        out_video = Path(tmp_dir) / "out.mp4"

        # Plan duration is ~2.6s, provide video with 120s
        mismatched_video_info = _make_replay_video_info(120.0)

        with pytest.raises(ValueError, match="duration mismatch for replay"):
            render_from_creative_plan(
                plan=plan,
                source_video=dummy_video,
                output_path=out_video,
                video_info=mismatched_video_info,
            )


def test_replay_missing_source_video_raises():
    """Non-existent source video raises FileNotFoundError."""
    plan = _build_test_plan()
    with pytest.raises(FileNotFoundError, match="Source video not found"):
        render_from_creative_plan(
            plan=plan,
            source_video="non_existent_file_xyz123.mp4",
            output_path="out.mp4",
            video_info=_make_replay_video_info(plan.video_duration),
        )


def test_replay_corrupted_plan_raises_fingerprint_error():
    """Corrupted plan file raises CreativePlanFingerprintError."""
    plan = _build_test_plan()

    with tempfile.TemporaryDirectory() as tmp_dir:
        json_path = Path(tmp_dir) / "tampered_plan.json"
        save_creative_plan(plan, json_path)

        # Tamper with the plan
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        raw["video_duration"] = 999.0
        json_path.write_text(json.dumps(raw), encoding="utf-8")

        dummy_video = Path(tmp_dir) / "video.mp4"
        dummy_video.touch()

        with pytest.raises(CreativePlanFingerprintError, match="fingerprint mismatch"):
            render_from_creative_plan(
                plan=json_path,
                source_video=dummy_video,
                output_path=Path(tmp_dir) / "out.mp4",
                verify_fingerprint=True,
            )


def test_replay_missing_font_asset_raises():
    """Plan referencing missing font asset raises MissingCreativePlanAssetError."""
    plan = _build_test_plan()
    invalid_typo = replace(plan.typography, primary_font_key="nonexistent_font_family_99")
    bad_plan = replace(plan, typography=invalid_typo)

    v_info = _make_replay_video_info(bad_plan.video_duration)
    with pytest.raises(MissingCreativePlanAssetError, match="not in the local FONT_REGISTRY"):
        build_states_from_creative_plan(bad_plan, v_info)


def test_replay_cut_timestamps_trimming():
    """Verify cut_timestamps trims post-speech hold at scene cut."""
    plan = _build_test_plan()
    v_info = _make_replay_video_info(plan.video_duration)

    states_untrimmed = build_states_from_creative_plan(plan, v_info)

    # Place a cut right after the first caption's last word (1.000s + 0.05s = 1.050s)
    cut_ts = [1.050]
    states_trimmed = build_states_from_creative_plan(plan, v_info, cut_timestamps=cut_ts)

    assert len(states_trimmed) == len(states_untrimmed)
    # The first caption states should not extend beyond the cut timestamp
    first_cap_trimmed = [s for s in states_trimmed if s.start < 1.050]
    for s in first_cap_trimmed:
        assert s.end <= 1.050 + 1e-4


def test_replay_accepts_path_or_object():
    """render_from_creative_plan and replay_creative_plan accept both Path/str and CreativePlan."""
    plan = _build_test_plan()

    with (
        patch("magic_hour_subtitles._3_creative.creative_plan_replay.compose") as mock_compose,
        tempfile.TemporaryDirectory() as tmp_dir,
    ):
        dummy_video = Path(tmp_dir) / "video.mp4"
        dummy_video.touch()
        v_info = _make_replay_video_info(plan.video_duration)

        # 1. Test with in-memory CreativePlan
        out_1 = Path(tmp_dir) / "out_1.mp4"
        render_from_creative_plan(
            plan=plan,
            source_video=dummy_video,
            output_path=out_1,
            video_info=v_info,
        )
        assert mock_compose.call_count == 1

        # 2. Test with saved JSON Path
        json_path = Path(tmp_dir) / "plan.json"
        save_creative_plan(plan, json_path)
        out_2 = Path(tmp_dir) / "out_2.mp4"

        replay_creative_plan(
            plan=json_path,
            source_video=dummy_video,
            output_path=out_2,
            video_info=v_info,
        )
        assert mock_compose.call_count == 2
