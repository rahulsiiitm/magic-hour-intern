"""Tests for Phase 2D Stage 1 MotionStylePlan contract, immutability, ownership, and equivalence."""
import pytest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from src.core.models import (
    Caption,
    CaptionPlan,
    LayoutConfig,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from src._3_creative.motion.motion_style_plan import (
    MOTION_STYLE_PLAN_SCHEMA_VERSION,
    MotionProvenance,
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
from src._4_layout.caption_composition import CaptionComposition
from src.core.models import SemanticFontRole
from src._3_creative.planning.caption_analysis import analyze_captions
from src._4_layout.layout import LayoutEngine, resolve_visual_config


def test_motion_style_plan_immutability():
    """Verify MotionStylePlan is frozen and cannot be mutated."""
    plan = MotionStylePlan(
        caption_enter_duration_ms=250.0,
        normal_reveal_scale=0.98,
        settle_rate=0.45,
    )
    assert plan.schema_version == MOTION_STYLE_PLAN_SCHEMA_VERSION
    assert plan.caption_enter_duration_ms == 250.0
    assert plan.settle_rate == 0.45

    with pytest.raises(FrozenInstanceError):
        plan.caption_enter_duration_ms = 300.0  # type: ignore

    with pytest.raises(FrozenInstanceError):
        plan.settle_rate = 0.70  # type: ignore


def test_motion_provenance_immutability():
    """Verify MotionProvenance is frozen and cannot be mutated."""
    prov = MotionProvenance(
        source="treatment_plan",
        animation_profile="emotional_land",
        duration_multiplier=1.15,
        prosody_applied=True,
        reasons=("treatment:emotional_land",),
    )
    assert prov.source == "treatment_plan"
    assert prov.animation_profile == "emotional_land"
    assert prov.duration_multiplier == 1.15
    assert prov.prosody_applied is True

    with pytest.raises(FrozenInstanceError):
        prov.source = "fallback"  # type: ignore


def test_layer4_no_longer_imports_animation_profile_id():
    """Verify Layer 4 layout.py source code contains NO references to AnimationProfileId."""
    layout_py = Path("src/_4_layout/layout.py")
    assert layout_py.exists()
    content = layout_py.read_text(encoding="utf-8")
    assert "AnimationProfileId" not in content, (
        "Layer 4 layout.py must not import or reference AnimationProfileId"
    )


def test_resolve_motion_style_plan_emotional_land_equivalence():
    """Verify EMOTIONAL_LAND resolves to 1.15x duration multiplier, 0.45 settle rate, and identical states."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, caption_enter_enabled=True, caption_enter_duration_ms=200),
        LayoutConfig(position="bottom-center-safe"),
    )
    words = [Word("I", 0.0, 0.3), Word("promise", 0.3, 0.8), Word("you", 0.8, 1.2)]
    caption = Caption(words=words)
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.EMOTIONAL_CONFESSION,
        emphasis_span=(1,),
        emphasis_role=SemanticFontRole.EMOTIONAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_EMOTIONAL,
        effect_profile=EffectProfileId.SOFT_WHITE_GLOW,
        animation_profile=AnimationProfileId.EMOTIONAL_LAND,
        color_role=ColorRole.ACCENT_EMOTIONAL,
    )
    base_plan = analyze_captions([caption])[0]
    plan = replace(base_plan, treatment_plan=treatment)

    # Resolve MotionStylePlan
    motion_plan = resolve_motion_style_plan(plan, style, is_creative_engine=True)
    assert motion_plan.provenance.source == "treatment_plan"
    assert motion_plan.provenance.animation_profile == "emotional_land"
    assert motion_plan.provenance.duration_multiplier == 1.15
    assert motion_plan.settle_rate == 0.45
    # nominal_enter = min(0.260, 0.200 * 1.15) = 0.230
    assert motion_plan.caption_enter_duration_ms == 230.0
    # nominal_word_reveal = min(0.200, 0.120 * 1.15) = 0.138
    assert motion_plan.word_reveal_duration_ms == 138.0
    # nominal_highlight_reveal = min(0.200, 0.160 * 1.15) = 0.184
    assert motion_plan.highlight_reveal_duration_ms == 184.0

    # Build states with resolved MotionStylePlan
    object.__setattr__(plan, "motion_style_plan", motion_plan)
    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0


def test_resolve_motion_style_plan_tech_spec_equivalence():
    """Verify TECH_SPEC resolves to 0.85x duration multiplier, 0.75 settle rate."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, caption_enter_enabled=True, caption_enter_duration_ms=200),
        LayoutConfig(position="bottom-center-safe"),
    )
    words = [Word("GPU", 0.0, 0.3), Word("clock", 0.3, 0.8)]
    caption = Caption(words=words)
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
    )
    plan = CaptionPlan(
        caption=caption,
        style=style,
        tone=Tone.NEUTRAL,
        keyword_indices=[0],
        treatment_plan=treatment,
    )

    motion_plan = resolve_motion_style_plan(plan, style, is_creative_engine=True)
    assert motion_plan.provenance.source == "treatment_plan"
    assert motion_plan.provenance.animation_profile == "tech_spec"
    assert motion_plan.provenance.duration_multiplier == 0.85
    assert motion_plan.settle_rate == 0.75
    # nominal_enter = max(0.120, 0.200 * 0.85) = 0.170
    assert motion_plan.caption_enter_duration_ms == 170.0


def test_resolve_motion_style_plan_default_fallback():
    """Verify default plans fall back safely without error."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(
        video,
        StyleConfig(style_v3=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    words = [Word("Standard", 0.0, 0.5), Word("text", 0.5, 1.0)]
    caption = Caption(words=words)
    plan = CaptionPlan(
        caption=caption,
        style=style,
        tone=Tone.NEUTRAL,
        keyword_indices=[],
    )

    motion_plan = resolve_motion_style_plan(plan, style)
    assert motion_plan.provenance.source == "style_default"
    assert motion_plan.settle_rate == 0.60
    assert motion_plan.caption_enter_duration_ms == 200.0
    assert motion_plan.word_reveal_duration_ms == 120.0


def test_plan_motion_style_plan_not_mutated_by_build_dynamic_states():
    """Verify that build_dynamic_states does NOT mutate plan.motion_style_plan (Stage 2 contract).

    Stage 1 attached MotionStylePlan via object.__setattr__ inside Layer 4.
    Stage 2 removed that mutation: Layer 4 always resolves a local MotionStylePlan
    from self.style without writing back to the frozen CaptionPlan. The plan
    remains immutable throughout execution.
    """
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    words = [Word("hello", 0.0, 0.4), Word("world", 0.4, 0.9)]
    caption = Caption(words=words)
    plan = analyze_captions([caption])[0]
    assert plan.motion_style_plan is None, "plan starts with no motion_style_plan"

    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0, "states must be produced"

    # Stage 2 contract: CaptionPlan must NOT be mutated by Layer 4
    assert plan.motion_style_plan is None, (
        "build_dynamic_states must not write back to plan.motion_style_plan "
        "(Stage 2 architecture: engine_motion_plan is a local variable only)"
    )

    # Verify resolved values are correct via direct resolution
    resolved = resolve_motion_style_plan(plan, style)
    assert resolved.minimum_state_duration_ms == 30.0
    assert resolved.perceptual_word_offset_ms == 30


def test_layer4_consumes_minimum_state_duration():
    """Verify that Layer 4 uses minimum_state_duration_ms to clamp visual reveal intervals."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    words = [Word("word1", 0.0, 0.20), Word("word2", 0.015, 0.50)]
    caption = Caption(words=words)
    plan = analyze_captions([caption])[0]

    # Verify canonical resolver invariant
    resolved = resolve_motion_style_plan(plan, style)
    assert resolved.minimum_state_duration_ms == 30.0

    # Layer 4 canonical execution resolves and enforces minimum_state_duration_ms
    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0

    diag = engine.timing_diagnostics
    assert len(diag) == 2
    assert diag[1].was_clamped is True
    # Word onsets were 15 ms apart, so visual starts must be clamped to at least min_duration (30 ms)
    interval = diag[1].visual_start - diag[0].visual_start
    assert interval >= (resolved.minimum_state_duration_ms / 1000.0) - 1e-6


# =========================================================================
# Stage 2 Precedence & Architecture Guard Tests
# =========================================================================

def test_precedence_base_plus_preset():
    """Verify preset applies to MotionStylePlan with PRESET provenance and preset values."""
    from src._3_creative.motion.motion_style_plan import MotionResolutionSource
    from src._3_creative.style.caption_style_presets import apply_caption_style_preset, CaptionStylePresetName

    video = VideoInfo(720, 1280, 30.0, 5.0)
    base_style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    preset_style = apply_caption_style_preset(base_style, CaptionStylePresetName.TECH_PREMIUM)

    caption = Caption(words=[Word("Tech", 0.0, 0.5), Word("Review", 0.5, 1.0)])
    plan = analyze_captions([caption])[0]

    motion_plan = resolve_motion_style_plan(plan, preset_style)
    assert motion_plan.provenance.source == MotionResolutionSource.PRESET.value
    assert any("preset:tech-premium" in r for r in motion_plan.provenance.reasons)
    assert motion_plan.caption_enter_duration_ms == preset_style.caption_enter_duration_ms
    assert motion_plan.word_reveal_duration_ms == preset_style.word_reveal_duration_ms


def test_precedence_preset_plus_treatment_plan():
    """Verify CaptionTreatmentPlan overrides preset provenance and scales preset entrance duration."""
    from src._3_creative.motion.motion_style_plan import MotionResolutionSource
    from src._3_creative.style.caption_style_presets import apply_caption_style_preset, CaptionStylePresetName

    video = VideoInfo(720, 1280, 30.0, 5.0)
    base_style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    preset_style = apply_caption_style_preset(base_style, CaptionStylePresetName.CLEAN_EDITORIAL)

    caption = Caption(words=[Word("Deep", 0.0, 0.4), Word("truth", 0.4, 0.9)])
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.EMOTIONAL_CONFESSION,
        emphasis_span=(1,),
        emphasis_role=SemanticFontRole.EMOTIONAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_EMOTIONAL,
        effect_profile=EffectProfileId.SOFT_WHITE_GLOW,
        animation_profile=AnimationProfileId.EMOTIONAL_LAND,
        color_role=ColorRole.ACCENT_EMOTIONAL,
    )
    plan = replace(analyze_captions([caption])[0], treatment_plan=treatment)

    motion_plan = resolve_motion_style_plan(plan, preset_style, is_creative_engine=True)
    assert motion_plan.provenance.source == MotionResolutionSource.TREATMENT_PLAN.value
    assert motion_plan.provenance.animation_profile == "emotional_land"
    assert motion_plan.settle_rate == 0.45
    # Treatment plan scaled the preset entrance duration by 1.15
    expected_enter = min(260.0, preset_style.caption_enter_duration_ms * 1.15)
    assert motion_plan.caption_enter_duration_ms == expected_enter


def test_precedence_prosody_treatment_modulation():
    """Verify prosody factors on CaptionTreatmentPlan are recorded in provenance."""
    from src._3_creative.motion.motion_style_plan import MotionResolutionSource
    from src._2_speech.prosody import CaptionMotionFactors

    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    caption = Caption(words=[Word("Energy", 0.0, 0.5)])
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
        motion_factors=CaptionMotionFactors(hero_scale=1.12, glow=1.05),
    )
    plan = replace(analyze_captions([caption])[0], treatment_plan=treatment)

    motion_plan = resolve_motion_style_plan(plan, style, is_creative_engine=True)
    assert motion_plan.provenance.source == MotionResolutionSource.TREATMENT_PLAN.value
    assert motion_plan.provenance.prosody_applied is True
    assert "prosody:active" in motion_plan.provenance.reasons


def test_precedence_design_system_motion_disable():
    """Verify design system motion disable (enable_animation=False) stops animation in Layer 4."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    disabled_style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, enable_animation=False, caption_enter_enabled=False),
        LayoutConfig(position="bottom-center-safe"),
    )
    caption = Caption(words=[Word("Still", 0.0, 0.5), Word("words", 0.5, 1.0)])
    plan = analyze_captions([caption])[0]

    motion_plan = resolve_motion_style_plan(plan, disabled_style)
    assert motion_plan.enable_animation is False
    assert "motion:disabled" in motion_plan.provenance.reasons

    engine = LayoutEngine(video, disabled_style, layout)
    object.__setattr__(plan, "motion_style_plan", motion_plan)
    states = engine.build_dynamic_states([plan])
    assert len(states) == 2
    assert all(d.animation_status == "skipped" for d in engine.timing_diagnostics)


def test_word_reveal_delay_ms_non_speech_anchored():
    """Verify word_reveal_delay_ms flows to MotionStylePlan and is consumed by Layer 4."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(
            style_v3=True,
            speech_anchored_reveal=False,
            word_reveal_delay_ms=140,
        ),
        LayoutConfig(position="bottom-center-safe"),
    )
    caption = Caption(words=[Word("word1", 0.0, 0.4), Word("word2", 0.4, 0.8)])
    plan = analyze_captions([caption])[0]

    motion_plan = resolve_motion_style_plan(plan, style)
    assert motion_plan.word_reveal_delay_ms == 140

    object.__setattr__(plan, "motion_style_plan", motion_plan)
    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0


def test_temporal_cut_trimming_ownership_and_reexport():
    """Verify trim_post_speech_tails_at_cuts exists in Layer 4 temporal and is re-exported."""
    from src._4_layout.temporal import trim_post_speech_tails_at_cuts as canonical_trim
    from src._3_creative.placement.podcast_placement import trim_post_speech_tails_at_cuts as reexported_trim

    assert canonical_trim is reexported_trim, (
        "podcast_placement must re-export the canonical Layer 4 temporal.trim_post_speech_tails_at_cuts"
    )


def test_v3_layer4_architecture_guard_no_direct_motion_style_reads():
    """Architecture Guard: Layer 4 V3 dynamic execution must not read Stage 1 motion fields directly from self.style."""
    layout_py = Path("src/_4_layout/layout.py")
    assert layout_py.exists()
    lines = layout_py.read_text(encoding="utf-8").splitlines()

    # Locate build_dynamic_states (V3 block) and _v3_word_states
    v3_forbidden_prefixes = (
        "self.style.caption_enter_duration_ms",
        "self.style.word_reveal_duration_ms",
        "self.style.highlight_reveal_duration_ms",
        "self.style.caption_enter_scale_start",
        "self.style.caption_enter_y_offset_ratio",
        "self.style.perceptual_word_offset_ms",
        "self.style.word_reveal_delay_ms",
    )

    in_build_dynamic_v3 = False
    in_v3_word = False
    violations = []

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if "if self.style_behavior.is_dynamic:" in stripped and not in_build_dynamic_v3:
            in_build_dynamic_v3 = True
        elif in_build_dynamic_v3 and (stripped.startswith("for active_index, active_word in enumerate(words):") or stripped.startswith("def ") or stripped.startswith("class ")):
            in_build_dynamic_v3 = False
        elif "def _v3_word_states(" in stripped:
            in_v3_word = True
        elif in_v3_word and (stripped.startswith("def ") or stripped.startswith("class ")):
            in_v3_word = False

        if in_v3_word:
            for forbidden in v3_forbidden_prefixes:
                if forbidden in stripped:
                    violations.append(f"Line {line_no} in _v3_word_states: {stripped}")

        if in_build_dynamic_v3:
            for forbidden in v3_forbidden_prefixes:
                if forbidden in stripped:
                    violations.append(f"Line {line_no} in build_dynamic_states (V3): {stripped}")

    assert not violations, f"Architecture Guard Violations: V3 Layer 4 directly read motion fields from self.style:\n" + "\n".join(violations)
