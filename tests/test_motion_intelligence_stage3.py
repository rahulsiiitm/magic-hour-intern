"""Phase 2D Stage 3: Deterministic Motion Intelligence V1 Tests.

Validates bounded prosody modulation, semantic precedence, safety envelopes,
provenance truth, determinism, speech onset preservation, and layer boundaries.
"""
from dataclasses import replace
from pathlib import Path
import pytest

from src.core.models import (
    Caption,
    CaptionPlan,
    FontRole,
    LayoutConfig,
    SemanticFontRole,
    StyleConfig,
    VideoInfo,
    Word,
)
from src._2_speech.prosody import CaptionMotionFactors, ProsodyProfile
from src._4_layout.caption_composition import CaptionComposition
from src._3_creative.motion.motion_style_plan import (
    MotionProvenance,
    MotionResolutionSource,
    MotionStylePlan,
    resolve_motion_style_plan,
)
from src._3_creative.planning.caption_treatment_director import (
    AnimationProfileId,
    CaptionIntent,
    CaptionTreatmentPlan,
    ColorRole,
    EffectProfileId,
    TypographyRole,
)
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src._3_creative.planning.caption_analysis import analyze_captions


def _create_test_plan(text="Building intelligent motion", words_timing=None, treatment=None):
    if words_timing is None:
        words = [Word("Building", 0.0, 0.4), Word("intelligent", 0.4, 0.9), Word("motion", 0.9, 1.4)]
    else:
        words = [Word(w, s, e) for w, s, e in words_timing]
    caption = Caption(words=words)
    plan = analyze_captions([caption])[0]
    if treatment is not None:
        plan = replace(plan, treatment_plan=treatment)
    return plan


def test_bounded_prosody_modulation():
    """Verify prosody factors gently modulate nominal style within safe bounds."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(1,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
        motion_factors=CaptionMotionFactors(
            entrance_duration=0.95,
            reveal_duration=0.96,
            settle_fraction=1.05,
        ),
    )
    plan = _create_test_plan(treatment=treatment)
    motion_plan = resolve_motion_style_plan(plan, style, is_creative_engine=True)

    # TECH_SPEC base enter = max(120, 200 * 0.85) = 170 ms.
    # Modulated by prosody 0.95: 170 * 0.95 = 161.5 ms.
    assert abs(motion_plan.caption_enter_duration_ms - 161.5) < 1e-3

    # TECH_SPEC base reveal = max(90, 120 * 0.85) = 102 ms.
    # Modulated by prosody 0.96: 102 * 0.96 = 97.92 ms.
    assert abs(motion_plan.word_reveal_duration_ms - 97.92) < 1e-3

    # TECH_SPEC base settle = 0.75.
    # Modulated by prosody 1.05: 0.75 * 1.05 = 0.7875.
    assert abs(motion_plan.settle_rate - 0.7875) < 1e-3

    # Provenance truth
    prov = motion_plan.provenance
    assert prov.prosody_applied is True
    assert prov.prosody_enter_multiplier == 0.95
    assert prov.prosody_reveal_multiplier == 0.96
    assert prov.prosody_settle_multiplier == 1.05
    assert "prosody:active" in prov.reasons


def test_no_prosody_fallback():
    """Verify that when no prosody is available, semantic baseline is perfectly preserved."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.EMOTIONAL_CONFESSION,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.EMOTIONAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_EMOTIONAL,
        effect_profile=EffectProfileId.SOFT_WHITE_GLOW,
        animation_profile=AnimationProfileId.EMOTIONAL_LAND,
        color_role=ColorRole.ACCENT_EMOTIONAL,
        motion_factors=None,
    )
    plan = _create_test_plan(treatment=treatment)
    motion_plan = resolve_motion_style_plan(plan, style, is_creative_engine=True)

    # EMOTIONAL_LAND base enter = min(260, 200 * 1.15) = 230 ms.
    assert motion_plan.caption_enter_duration_ms == 230.0
    # EMOTIONAL_LAND base reveal = min(200, 120 * 1.15) = 138 ms.
    assert motion_plan.word_reveal_duration_ms == 138.0
    # EMOTIONAL_LAND base settle = 0.45.
    assert motion_plan.settle_rate == 0.45

    prov = motion_plan.provenance
    assert prov.prosody_applied is False
    assert prov.prosody_enter_multiplier == 1.0
    assert prov.prosody_reveal_multiplier == 1.0
    assert prov.prosody_settle_multiplier == 1.0


def test_treatment_plus_prosody_precedence():
    """Verify semantic profile establishes motion character and prosody cannot override profile identity."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    # Fast speech prosody on EMOTIONAL_LAND (maximum speedup 0.90)
    treatment_emo = CaptionTreatmentPlan(
        intent=CaptionIntent.EMOTIONAL_CONFESSION,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.EMOTIONAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_EMOTIONAL,
        effect_profile=EffectProfileId.SOFT_WHITE_GLOW,
        animation_profile=AnimationProfileId.EMOTIONAL_LAND,
        color_role=ColorRole.ACCENT_EMOTIONAL,
        motion_factors=CaptionMotionFactors(entrance_duration=0.90, reveal_duration=0.92, settle_fraction=0.90),
    )
    plan_emo = _create_test_plan(treatment=treatment_emo)
    motion_emo = resolve_motion_style_plan(plan_emo, style, is_creative_engine=True)

    # Slow speech prosody on TECH_SPEC (maximum slowdown 1.10)
    treatment_tech = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
        motion_factors=CaptionMotionFactors(entrance_duration=1.10, reveal_duration=1.08, settle_fraction=1.10),
    )
    plan_tech = _create_test_plan(treatment=treatment_tech)
    motion_tech = resolve_motion_style_plan(plan_tech, style, is_creative_engine=True)

    # Even with maximum speedup on emotional and maximum slowdown on tech:
    # Emotional enter (230 * 0.90 = 207 ms) is strictly slower than Tech enter (170 * 1.10 = 187 ms)
    assert motion_emo.caption_enter_duration_ms > motion_tech.caption_enter_duration_ms
    # Emotional settle (0.45 * 0.90 = 0.405) is strictly softer than Tech settle (0.75 * 1.10 = 0.825)
    assert motion_emo.settle_rate < motion_tech.settle_rate


def test_extreme_factor_clamping():
    """Verify extreme/out-of-bounds prosody factors are strictly clamped by safety envelope."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    # Extreme low factors
    treatment_low = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
        motion_factors=CaptionMotionFactors(entrance_duration=0.10, reveal_duration=0.10, settle_fraction=0.10),
    )
    plan_low = _create_test_plan(treatment=treatment_low)
    motion_low = resolve_motion_style_plan(plan_low, style, is_creative_engine=True)

    assert motion_low.caption_enter_duration_ms >= 100.0
    assert motion_low.word_reveal_duration_ms >= 70.0
    assert motion_low.settle_rate >= 0.35

    # Extreme high factors
    treatment_high = CaptionTreatmentPlan(
        intent=CaptionIntent.EMOTIONAL_CONFESSION,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.EMOTIONAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_EMOTIONAL,
        effect_profile=EffectProfileId.SOFT_WHITE_GLOW,
        animation_profile=AnimationProfileId.EMOTIONAL_LAND,
        color_role=ColorRole.ACCENT_EMOTIONAL,
        motion_factors=CaptionMotionFactors(entrance_duration=3.0, reveal_duration=3.0, settle_fraction=3.0),
    )
    plan_high = _create_test_plan(treatment=treatment_high)
    motion_high = resolve_motion_style_plan(plan_high, style, is_creative_engine=True)

    assert motion_high.caption_enter_duration_ms <= 300.0
    assert motion_high.word_reveal_duration_ms <= 220.0
    assert motion_high.settle_rate <= 0.85


def test_determinism():
    """Verify that motion resolution is 100% deterministic across multiple invocations."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.EXCITED_REACTION,
        emphasis_span=(1,),
        emphasis_role=SemanticFontRole.IMPACT,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_IMPACT,
        effect_profile=EffectProfileId.HERO_GLOW,
        animation_profile=AnimationProfileId.IMPACT,
        color_role=ColorRole.ACCENT_WARM,
        motion_factors=CaptionMotionFactors(entrance_duration=0.93, reveal_duration=0.98, settle_fraction=1.04),
    )
    plan = _create_test_plan(treatment=treatment)

    baseline = resolve_motion_style_plan(plan, style, is_creative_engine=True)
    for _ in range(50):
        run = resolve_motion_style_plan(plan, style, is_creative_engine=True)
        assert run == baseline
        assert run.to_dict() == baseline.to_dict()


def test_speech_onset_preservation():
    """Verify that prosody motion modulation does NOT alter speech onset timestamps or visual starts."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, speech_anchored_reveal=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    words_timing = [("First", 0.0, 0.4), ("Second", 0.5, 0.9), ("Third", 1.0, 1.4)]

    # Plan with no prosody
    plan_base = _create_test_plan(words_timing=words_timing)
    engine_base = LayoutEngine(video, style, layout)
    states_base = engine_base.build_dynamic_states([plan_base])
    diags_base = engine_base.timing_diagnostics

    # Plan with fast prosody
    treatment_fast = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=None,
        emphasis_role=SemanticFontRole.BASE,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.BASE_ONLY,
        effect_profile=EffectProfileId.NONE,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.BASE_WHITE,
        motion_factors=CaptionMotionFactors(entrance_duration=0.90, reveal_duration=0.92, settle_fraction=0.90),
    )
    plan_fast = _create_test_plan(words_timing=words_timing, treatment=treatment_fast)
    engine_fast = LayoutEngine(video, style, layout)
    states_fast = engine_fast.build_dynamic_states([plan_fast])
    diags_fast = engine_fast.timing_diagnostics

    # Check timing equivalence
    assert len(diags_base) == len(diags_fast)
    for db, df in zip(diags_base, diags_fast):
        # Speech onset timestamps must be identical
        assert db.raw_start == df.raw_start
        assert db.aligned_start == df.aligned_start
        # Visual reveals must start at identical timestamps (speech decides WHEN)
        assert abs(db.visual_start - df.visual_start) < 1e-5


def test_diagnostic_truth():
    """Verify timing diagnostics summary derives clamp distance from desired_visual_start truthfully."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, speech_anchored_reveal=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    # Crowded words forced into clamp
    words_timing = [("A", 0.0, 0.20), ("B", 0.015, 0.50)]
    plan = _create_test_plan(words_timing=words_timing)

    engine = LayoutEngine(video, style, layout)
    engine.build_dynamic_states([plan])
    summary = engine.get_timing_diagnostics_summary()

    assert summary["num_clamped"] > 0
    assert summary["mean_clamp_amount_ms"] > 0.0
    assert summary["requested_delay_ms"] == 30.0


def test_layer4_no_semantic_inspection():
    """Architecture check: Layer 4 layout.py contains no semantic imports or AnimationProfileId references."""
    layout_py = Path("src/_4_layout/layout.py")
    assert layout_py.exists()
    content = layout_py.read_text(encoding="utf-8")
    assert "AnimationProfileId" not in content
    assert "CaptionIntent" not in content


def test_layer5_purity():
    """Architecture check: Layer 5 rendering code never imports MotionStylePlan or MotionProvenance."""
    render_dir = Path("src/_5_render")
    assert render_dir.exists()
    for py_file in render_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "MotionStylePlan" not in text, f"{py_file.name} must not import MotionStylePlan"
        assert "MotionProvenance" not in text, f"{py_file.name} must not import MotionProvenance"


def test_disabled_animation_behavior():
    """Verify enable_animation=False cleanly disables animation across Layer 4 without errors."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    disabled_style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, enable_animation=False),
        LayoutConfig(position="bottom-center-safe"),
    )
    plan = _create_test_plan()
    engine = LayoutEngine(video, disabled_style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0
    assert all(d.animation_status == "skipped" for d in engine.timing_diagnostics)


def test_short_word_behavior():
    """Verify very short words (20ms) do not create zero-duration or negative states."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    words_timing = [("short1", 0.0, 0.02), ("short2", 0.05, 0.07)]
    plan = _create_test_plan(words_timing=words_timing)
    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0
    for s in states:
        assert s.end > s.start
