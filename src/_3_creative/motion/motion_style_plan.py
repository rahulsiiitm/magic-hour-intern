"""Layer 3 Motion Style Plan and Resolution.

Provides the immutable motion contract (MotionStylePlan) and deterministic
resolution for Layer 4 temporal presentation, isolating creative intent from
layout geometry and rendering execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.core.models import CaptionPlan, StyleConfig
from ..style.styles import MAGIC_HOUR_STYLE_V3


from enum import Enum

MOTION_STYLE_PLAN_SCHEMA_VERSION = "motion-style-plan.v1"


class MotionResolutionSource(str, Enum):
    """Canonical classification of motion configuration authority."""

    STYLE_DEFAULT = "style_default"
    PRESET = "preset"
    GENRE_DEFAULT = "genre_default"
    CREATIVE_STYLE = "creative_style"
    TREATMENT_PLAN = "treatment_plan"
    EMPHASIS_INTENT = "emphasis_intent"
    DESIGN_SYSTEM = "design_system"
    CONTEXTUAL_PLANNING = "contextual_planning"
    MANUAL_OVERRIDE = "manual_override"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class MotionProvenance:
    """Audit trail for motion parameter resolution."""

    source: str  # MotionResolutionSource value
    animation_profile: str | None = None
    emphasis_intent: str | None = None
    duration_multiplier: float = 1.0
    prosody_applied: bool = False
    reasons: tuple[str, ...] = ()
    fallback_reason: str | None = None


@dataclass(frozen=True)
class MotionStylePlan:
    """Immutable Layer 3 motion specification consumed by Layer 4 LayoutEngine.

    Contains fully resolved temporal/motion parameters, independent of semantic
    classifications, mood, or font selection.
    """

    schema_version: str = MOTION_STYLE_PLAN_SCHEMA_VERSION

    # Entrance animation
    caption_enter_enabled: bool = False
    caption_enter_duration_ms: float = 200.0
    caption_enter_scale_start: float = 0.96
    caption_enter_y_offset_ratio: float = 0.015

    # Word reveal animation
    word_reveal_duration_ms: float = 120.0
    highlight_reveal_duration_ms: float = 160.0
    normal_reveal_scale: float = 0.98
    highlight_reveal_scale: float = 0.97

    # Dynamics & Settle
    settle_rate: float = 0.60

    # Safety & Constraints
    enable_animation: bool = True
    perceptual_word_offset_ms: int = 30
    word_reveal_delay_ms: int = 0
    minimum_state_duration_ms: float = 30.0

    # Provenance
    provenance: MotionProvenance = field(default_factory=lambda: MotionProvenance(source="default"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_motion_style_plan(
    plan: CaptionPlan,
    style: StyleConfig,
    *,
    is_creative_engine: bool | None = None,
    source: MotionResolutionSource | str | None = None,
) -> MotionStylePlan:
    """Resolve an explicit, immutable MotionStylePlan for one caption.

    Extracts creative motion intent from CaptionTreatmentPlan, emphasis_intent,
    and style defaults into explicit numerical durations, scales, and settle rates.
    Layer 4 consumes the resulting plan directly without semantic introspection.
    """
    definition = MAGIC_HOUR_STYLE_V3

    nominal_enter = getattr(style, "caption_enter_duration_ms", 200) / 1000.0
    nominal_word_reveal = getattr(style, "word_reveal_duration_ms", 120) / 1000.0
    nominal_highlight_reveal = getattr(style, "highlight_reveal_duration_ms", 160) / 1000.0

    caption_enter_enabled = bool(getattr(style, "caption_enter_enabled", False))
    caption_enter_scale_start = getattr(style, "caption_enter_scale_start", 0.96)
    caption_enter_y_offset_ratio = getattr(style, "caption_enter_y_offset_ratio", 0.015)

    normal_reveal_scale = definition.normal_reveal_scale
    highlight_reveal_scale = (
        style.highlight_reveal_scale_start
        if getattr(style, "highlight_reveal_scale_start", None) is not None
        else definition.highlight_reveal_scale
    )

    perceptual_offset = getattr(style, "perceptual_word_offset_ms", 30)
    word_reveal_delay_ms = int(getattr(style, "word_reveal_delay_ms", 0) or 0)
    enable_animation = getattr(style, "enable_animation", True)

    if is_creative_engine is None:
        is_creative_engine = bool(getattr(style, "creative_accent_roles", ()))

    intent = getattr(plan, "emphasis_intent", None)
    tp = getattr(plan, "treatment_plan", None)

    explicit_source = source.value if isinstance(source, MotionResolutionSource) else (str(source) if source else None)
    resolved_source = explicit_source or MotionResolutionSource.STYLE_DEFAULT.value
    profile_id = None
    mult = 1.0
    prosody_applied = False
    reasons: list[str] = []

    preset_source = getattr(style, "caption_style_preset_source", None)
    if preset_source and preset_source != "none":
        reasons.append(f"preset:{preset_source}")
        if explicit_source is None:
            resolved_source = MotionResolutionSource.PRESET.value

    if tp is not None and is_creative_engine:
        from ..planning.caption_treatment_director import AnimationProfileId
        ap = getattr(tp, "animation_profile", None)
        profile_id = getattr(ap, "value", str(ap)) if ap is not None else None
        if explicit_source is None:
            resolved_source = MotionResolutionSource.TREATMENT_PLAN.value
        if getattr(tp, "motion_factors", None) is not None:
            prosody_applied = True
            reasons.append("prosody:active")

        if ap == AnimationProfileId.EMOTIONAL_LAND:
            nominal_enter = min(0.260, nominal_enter * 1.15)
            nominal_word_reveal = min(0.200, nominal_word_reveal * 1.15)
            nominal_highlight_reveal = min(0.200, nominal_highlight_reveal * 1.15)
            settle_rate = 0.45
            mult = 1.15
            reasons.append("treatment:emotional_land")
        elif ap == AnimationProfileId.TECH_SPEC:
            nominal_enter = max(0.120, nominal_enter * 0.85)
            nominal_word_reveal = max(0.090, nominal_word_reveal * 0.85)
            nominal_highlight_reveal = max(0.090, nominal_highlight_reveal * 0.85)
            settle_rate = 0.75
            mult = 0.85
            reasons.append("treatment:tech_spec")
        elif ap == AnimationProfileId.IMPACT:
            nominal_enter = max(0.130, nominal_enter * 0.90)
            settle_rate = 0.75
            mult = 0.90
            reasons.append("treatment:impact")
        else:
            settle_rate = 0.60
            reasons.append("treatment:default")
    elif intent in ("emotional", "reflective", "soft"):
        nominal_enter = min(0.260, nominal_enter * 1.15)
        settle_rate = 0.45
        if explicit_source is None:
            resolved_source = MotionResolutionSource.EMPHASIS_INTENT.value
        mult = 1.15
        reasons.append(f"intent:{intent}")
    elif intent in ("confident", "impact", "excited"):
        nominal_enter = max(0.130, nominal_enter * 0.90)
        settle_rate = 0.70
        if explicit_source is None:
            resolved_source = MotionResolutionSource.EMPHASIS_INTENT.value
        mult = 0.90
        reasons.append(f"intent:{intent}")
    else:
        settle_rate = 0.60
        reasons.append("default_v3")

    if not enable_animation:
        reasons.append("motion:disabled")
    if caption_enter_enabled:
        reasons.append("entrance:enabled")

    provenance = MotionProvenance(
        source=resolved_source,
        animation_profile=profile_id,
        emphasis_intent=intent,
        duration_multiplier=mult,
        prosody_applied=prosody_applied,
        reasons=tuple(reasons),
    )

    return MotionStylePlan(
        schema_version=MOTION_STYLE_PLAN_SCHEMA_VERSION,
        caption_enter_enabled=caption_enter_enabled,
        caption_enter_duration_ms=round(nominal_enter * 1000.0, 4),
        caption_enter_scale_start=caption_enter_scale_start,
        caption_enter_y_offset_ratio=caption_enter_y_offset_ratio,
        word_reveal_duration_ms=round(nominal_word_reveal * 1000.0, 4),
        highlight_reveal_duration_ms=round(nominal_highlight_reveal * 1000.0, 4),
        normal_reveal_scale=normal_reveal_scale,
        highlight_reveal_scale=highlight_reveal_scale,
        settle_rate=settle_rate,
        enable_animation=enable_animation,
        perceptual_word_offset_ms=perceptual_offset,
        word_reveal_delay_ms=word_reveal_delay_ms,
        minimum_state_duration_ms=30.0,
        provenance=provenance,
    )
