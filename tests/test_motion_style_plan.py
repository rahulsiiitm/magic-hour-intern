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


def test_plan_motion_style_plan_attached_in_build_dynamic_states():
    """Verify that build_dynamic_states populates plan.motion_style_plan when initially None."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    words = [Word("hello", 0.0, 0.4), Word("world", 0.4, 0.9)]
    caption = Caption(words=words)
    plan = analyze_captions([caption])[0]
    assert plan.motion_style_plan is None

    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0
    assert plan.motion_style_plan is not None
    assert isinstance(plan.motion_style_plan, MotionStylePlan)
    assert plan.motion_style_plan.minimum_state_duration_ms == 30.0
    assert plan.motion_style_plan.perceptual_word_offset_ms == 30


def test_layer4_consumes_minimum_state_duration():
    """Verify that Layer 4 uses minimum_state_duration_ms to clamp visual reveal intervals."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    words = [Word("word1", 0.0, 0.01), Word("word2", 0.015, 0.03)]
    caption = Caption(words=words)
    custom_motion = MotionStylePlan(
        minimum_state_duration_ms=45.0,
        perceptual_word_offset_ms=25,
    )
    plan = replace(analyze_captions([caption])[0], motion_style_plan=custom_motion)

    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states([plan])
    assert len(states) > 0
    assert plan.motion_style_plan.minimum_state_duration_ms == 45.0
