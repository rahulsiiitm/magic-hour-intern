"""Layer 3 Motion Style Plan and Resolution.

Provides the immutable motion contract (MotionStylePlan) and deterministic
resolution for Layer 4 temporal presentation, isolating creative intent from
layout geometry and rendering execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from magic_hour_subtitles.core.models import CaptionPlan, StyleConfig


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

    # Stage 3 numerical provenance
    semantic_enter_multiplier: float = 1.0
    prosody_enter_multiplier: float = 1.0
    semantic_reveal_multiplier: float = 1.0
    prosody_reveal_multiplier: float = 1.0
    semantic_settle_rate: float = 0.60
    prosody_settle_multiplier: float = 1.0
    clamped_fields: tuple[str, ...] = ()

    # Stage 4 sequence provenance
    sequence_applied: bool = False
    sequence_enter_multiplier: float = 1.0
    sequence_reveal_multiplier: float = 1.0
    sequence_settle_multiplier: float = 1.0
    sequence_transition_kind: str | None = None
    sequence_run_length: int = 0
    sequence_gap_ms: float = 0.0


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
    # Executable reveal vocabulary; geometry is reserved before animation.
    highlight_reveal_kind: str = "fade"
    # Explicit word fade: start opacity and timing curve ("css-ease" is CSS
    # cubic-bezier(.25,.1,.25,1)). None keeps the established style-derived
    # fade (and its speech-anchored length cap) for historical plans.
    reveal_opacity_start: float | None = None
    reveal_easing: str = "quadratic-out"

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


def css_ease(progress: float) -> float:
    """CSS ``ease`` timing, cubic-bezier(.25, .1, .25, 1), at linear time ``progress``."""
    x1, y1, x2, y2 = .25, .1, .25, 1.
    t = min(1., max(0., progress))
    for _ in range(8):  # Newton iterations solve x(u) = t for the curve parameter.
        x = 3 * x1 * t * (1 - t) ** 2 + 3 * x2 * t * t * (1 - t) + t ** 3 - progress
        dx = 3 * x1 * (1 - t) ** 2 + 6 * (x2 - x1) * t * (1 - t) + 3 * (1 - x2) * t * t
        if abs(x) < 1e-7 or dx == 0:
            break
        t = min(1., max(0., t - x / dx))
    return 3 * y1 * t * (1 - t) ** 2 + 3 * y2 * t * t * (1 - t) + t ** 3


def resolve_motion_style_plan(
    plan: CaptionPlan,
    style: StyleConfig,
    *,
    is_creative_engine: bool | None = None,
    source: MotionResolutionSource | str | None = None,
    sequence_enter_multiplier: float = 1.0,
    sequence_reveal_multiplier: float = 1.0,
    sequence_settle_multiplier: float = 1.0,
    sequence_transition_kind: str | None = None,
    sequence_run_length: int = 0,
    sequence_gap_ms: float = 0.0,
    sequence_reasons: Sequence[str] = (),
) -> MotionStylePlan:
    """Resolve an explicit, immutable MotionStylePlan for one caption.

    Extracts creative motion intent from CaptionTreatmentPlan, emphasis_intent,
    prosody motion factors, sequence coherence, and style defaults into explicit
    numerical durations, scales, and settle rates bounded by strict safety envelopes.
    Layer 4 consumes the resulting plan directly without semantic introspection.
    """
    # Load style defaults after the motion contracts are defined; the template
    # registry constructs MotionStylePlans while the style package initializes.
    from ..style.renderer_style_defaults import DYNAMIC_STYLE_DEFAULTS

    definition = DYNAMIC_STYLE_DEFAULTS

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
    reasons: list[str] = []

    preset_source = getattr(style, "caption_style_preset_source", None)
    if preset_source and preset_source != "none":
        reasons.append(f"preset:{preset_source}")
        if explicit_source is None:
            resolved_source = MotionResolutionSource.PRESET.value

    # Step 1: Semantic Art Direction Prior
    semantic_enter = nominal_enter
    semantic_word_reveal = nominal_word_reveal
    semantic_highlight_reveal = nominal_highlight_reveal
    semantic_settle_rate = 0.60
    semantic_enter_mult = 1.0
    semantic_reveal_mult = 1.0

    if tp is not None and is_creative_engine:
        from ..planning.caption_treatment_director import AnimationProfileId
        ap = getattr(tp, "animation_profile", None)
        profile_id = getattr(ap, "value", str(ap)) if ap is not None else None
        if explicit_source is None:
            resolved_source = MotionResolutionSource.TREATMENT_PLAN.value

        if ap == AnimationProfileId.EMOTIONAL_LAND:
            semantic_enter = min(0.260, nominal_enter * 1.15)
            semantic_word_reveal = min(0.200, nominal_word_reveal * 1.15)
            semantic_highlight_reveal = min(0.200, nominal_highlight_reveal * 1.15)
            semantic_settle_rate = 0.45
            semantic_enter_mult = 1.15
            semantic_reveal_mult = 1.15
            reasons.append("treatment:emotional_land")
        elif ap == AnimationProfileId.TECH_SPEC:
            semantic_enter = max(0.120, nominal_enter * 0.85)
            semantic_word_reveal = max(0.090, nominal_word_reveal * 0.85)
            semantic_highlight_reveal = max(0.090, nominal_highlight_reveal * 0.85)
            semantic_settle_rate = 0.75
            semantic_enter_mult = 0.85
            semantic_reveal_mult = 0.85
            reasons.append("treatment:tech_spec")
        elif ap == AnimationProfileId.IMPACT:
            semantic_enter = max(0.130, nominal_enter * 0.90)
            semantic_word_reveal = nominal_word_reveal
            semantic_highlight_reveal = nominal_highlight_reveal
            semantic_settle_rate = 0.75
            semantic_enter_mult = 0.90
            semantic_reveal_mult = 1.00
            reasons.append("treatment:impact")
        elif ap == AnimationProfileId.SOFT_EDITORIAL:
            semantic_enter = min(0.260, nominal_enter * 1.10)
            semantic_word_reveal = min(0.200, nominal_word_reveal * 1.10)
            semantic_highlight_reveal = min(0.200, nominal_highlight_reveal * 1.10)
            semantic_settle_rate = 0.50
            semantic_enter_mult = 1.10
            semantic_reveal_mult = 1.10
            reasons.append("treatment:soft_editorial")
        else:
            semantic_settle_rate = 0.60
            reasons.append("treatment:default")
    elif intent in ("emotional", "reflective", "soft"):
        semantic_enter = min(0.260, nominal_enter * 1.15)
        semantic_word_reveal = min(0.200, nominal_word_reveal * 1.15)
        semantic_highlight_reveal = min(0.200, nominal_highlight_reveal * 1.15)
        semantic_settle_rate = 0.45
        semantic_enter_mult = 1.15
        semantic_reveal_mult = 1.15
        if explicit_source is None:
            resolved_source = MotionResolutionSource.EMPHASIS_INTENT.value
        reasons.append(f"intent:{intent}")
    elif intent in ("confident", "impact", "excited"):
        semantic_enter = max(0.130, nominal_enter * 0.90)
        semantic_word_reveal = nominal_word_reveal
        semantic_highlight_reveal = nominal_highlight_reveal
        semantic_settle_rate = 0.70
        semantic_enter_mult = 0.90
        semantic_reveal_mult = 1.00
        if explicit_source is None:
            resolved_source = MotionResolutionSource.EMPHASIS_INTENT.value
        reasons.append(f"intent:{intent}")
    else:
        semantic_settle_rate = 0.60
        reasons.append("default_settle")

    # Step 2: Bounded Acoustic Prosody Modulation
    mf = getattr(tp, "motion_factors", None) if tp is not None else None
    prosody_applied = False
    prosody_enter_mult = 1.0
    prosody_reveal_mult = 1.0
    prosody_settle_mult = 1.0

    if mf is not None:
        prosody_applied = True
        reasons.append("prosody:active")
        raw_p_enter = float(getattr(mf, "entrance_duration", 1.0))
        raw_p_reveal = float(getattr(mf, "reveal_duration", 1.0))
        raw_p_settle = float(getattr(mf, "settle_fraction", 1.0))

        # Enforce perceptual safety envelopes [0.90, 1.10], [0.92, 1.08], [0.90, 1.10]
        prosody_enter_mult = max(0.90, min(1.10, raw_p_enter))
        prosody_reveal_mult = max(0.92, min(1.08, raw_p_reveal))
        prosody_settle_mult = max(0.90, min(1.10, raw_p_settle))

        reasons.append(f"prosody:enter_mult={prosody_enter_mult:.3f}")
        reasons.append(f"prosody:reveal_mult={prosody_reveal_mult:.3f}")
        reasons.append(f"prosody:settle_mult={prosody_settle_mult:.3f}")

    # Step 3: Bounded Sequence Coherence Modulation (Stage 4)
    # Strict safety envelopes: enter [0.94, 1.06], reveal [0.96, 1.04], settle [0.95, 1.05]
    seq_enter_clamped = max(0.94, min(1.06, float(sequence_enter_multiplier)))
    seq_reveal_clamped = max(0.96, min(1.04, float(sequence_reveal_multiplier)))
    seq_settle_clamped = max(0.95, min(1.05, float(sequence_settle_multiplier)))

    sequence_applied = (
        abs(seq_enter_clamped - 1.0) > 1e-4
        or abs(seq_reveal_clamped - 1.0) > 1e-4
        or abs(seq_settle_clamped - 1.0) > 1e-4
        or sequence_transition_kind is not None
    )
    if sequence_applied:
        reasons.append("sequence:active")
        for sr in sequence_reasons:
            reasons.append(sr)

    # Step 4: Modulated Values (continuous refinement)
    mod_enter_ms = semantic_enter * 1000.0 * prosody_enter_mult * seq_enter_clamped
    mod_word_reveal_ms = semantic_word_reveal * 1000.0 * prosody_reveal_mult * seq_reveal_clamped
    mod_highlight_reveal_ms = semantic_highlight_reveal * 1000.0 * prosody_reveal_mult * seq_reveal_clamped
    mod_settle_rate = semantic_settle_rate * prosody_settle_mult * seq_settle_clamped

    # Step 5: Hard Safety Clamps
    # - caption_enter_duration_ms: [100.0, 300.0] ms
    # - word_reveal_duration_ms: [70.0, 220.0] ms
    # - highlight_reveal_duration_ms: [70.0, 240.0] ms
    # - settle_rate: [0.35, 0.85]
    clamped_fields: list[str] = []

    final_enter_ms = max(100.0, min(300.0, mod_enter_ms))
    if abs(final_enter_ms - mod_enter_ms) > 1e-4:
        clamped_fields.append("caption_enter_duration_ms")

    final_word_reveal_ms = max(70.0, min(220.0, mod_word_reveal_ms))
    if abs(final_word_reveal_ms - mod_word_reveal_ms) > 1e-4:
        clamped_fields.append("word_reveal_duration_ms")

    final_highlight_reveal_ms = max(70.0, min(240.0, mod_highlight_reveal_ms))
    if abs(final_highlight_reveal_ms - mod_highlight_reveal_ms) > 1e-4:
        clamped_fields.append("highlight_reveal_duration_ms")

    final_settle_rate = max(0.35, min(0.85, mod_settle_rate))
    if abs(final_settle_rate - mod_settle_rate) > 1e-4:
        clamped_fields.append("settle_rate")

    for cf in clamped_fields:
        reasons.append(f"clamp:{cf}")

    if not enable_animation:
        reasons.append("motion:disabled")
    if caption_enter_enabled:
        reasons.append("entrance:enabled")

    duration_mult = round(semantic_enter_mult * prosody_enter_mult * seq_enter_clamped, 4)

    provenance = MotionProvenance(
        source=resolved_source,
        animation_profile=profile_id,
        emphasis_intent=intent,
        duration_multiplier=duration_mult,
        prosody_applied=prosody_applied,
        reasons=tuple(reasons),
        semantic_enter_multiplier=round(semantic_enter_mult, 4),
        prosody_enter_multiplier=round(prosody_enter_mult, 4),
        semantic_reveal_multiplier=round(semantic_reveal_mult, 4),
        prosody_reveal_multiplier=round(prosody_reveal_mult, 4),
        semantic_settle_rate=round(semantic_settle_rate, 4),
        prosody_settle_multiplier=round(prosody_settle_mult, 4),
        clamped_fields=tuple(clamped_fields),
        sequence_applied=sequence_applied,
        sequence_enter_multiplier=round(seq_enter_clamped, 4),
        sequence_reveal_multiplier=round(seq_reveal_clamped, 4),
        sequence_settle_multiplier=round(seq_settle_clamped, 4),
        sequence_transition_kind=sequence_transition_kind,
        sequence_run_length=sequence_run_length,
        sequence_gap_ms=round(sequence_gap_ms, 2),
    )

    return MotionStylePlan(
        schema_version=MOTION_STYLE_PLAN_SCHEMA_VERSION,
        caption_enter_enabled=caption_enter_enabled,
        caption_enter_duration_ms=round(final_enter_ms, 4),
        caption_enter_scale_start=caption_enter_scale_start,
        caption_enter_y_offset_ratio=caption_enter_y_offset_ratio,
        word_reveal_duration_ms=round(final_word_reveal_ms, 4),
        highlight_reveal_duration_ms=round(final_highlight_reveal_ms, 4),
        normal_reveal_scale=normal_reveal_scale,
        highlight_reveal_scale=highlight_reveal_scale,
        highlight_reveal_kind=(
            ("typewriter" if any(char.isdigit() for word in plan.caption.words for char in word.text)
             else "pop") if preset_source == "tech-premium"
            else "bounce" if intent in ("impact", "excited")
            else "fade"
        ),
        settle_rate=round(final_settle_rate, 4),
        enable_animation=enable_animation,
        perceptual_word_offset_ms=perceptual_offset,
        word_reveal_delay_ms=word_reveal_delay_ms,
        minimum_state_duration_ms=30.0,
        provenance=provenance,
    )
