"""Evaluation-only Creative Motion Grammar V1.

Maps an existing :class:`CreativeCaptionIntent` onto bounded V3 style,
composition, reveal, and placement controls.  This module is deliberately not
imported by the production pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from ..._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from ..semantics.creative_intent import (
    CreativeCaptionIntent,
    CreativeIntentMode,
    PlacementTendency,
    RevealMode,
    VisualIntensity,
)
from src.core.models import CaptionPlan, LayoutConfig, StyleConfig


class MotionGrammar(str, Enum):
    QUIET_CONVERSATION = "quiet-conversation"
    SEMANTIC_LANDING = "semantic-landing"
    ISOLATED_PUNCH = "isolated-punch"
    BOTTOM_SAFE_PUNCH = "bottom-safe-punch"
    EDITORIAL_CINEMATIC = "editorial-cinematic"
    MVP_FALLBACK = "mvp-inline-fallback"


class AccentBehavior(str, Enum):
    NONE = "none"
    PRESET_HERO = "preset-hero"
    HIGH_INTENSITY_PRESET = "high-intensity-preset"


@dataclass(frozen=True)
class IntensityEnvelope:
    normal_scale: float
    hero_scale_min: float
    hero_scale_max: float
    glow_alpha: int
    hero_glow_alpha: int
    entrance_duration_ms: int
    entrance_scale: float
    word_reveal_duration_ms: int
    hero_reveal_duration_ms: int
    hero_reveal_scale: float

    def to_dict(self) -> dict[str, int | float]:
        return vars(self).copy()


INTENSITY_ENVELOPES: dict[VisualIntensity, IntensityEnvelope] = {
    VisualIntensity.LOW: IntensityEnvelope(
        0.98, 1.00, 1.06, 0, 25, 240, 0.985, 90, 130, 0.97,
    ),
    VisualIntensity.MEDIUM: IntensityEnvelope(
        1.00, 1.18, 1.27, 45, 78, 200, 0.96, 110, 165, 0.92,
    ),
    VisualIntensity.HIGH: IntensityEnvelope(
        1.08, 1.24, 1.36, 65, 105, 130, 0.90, 80, 110, 0.82,
    ),
}


@dataclass(frozen=True)
class CreativeMotionDecision:
    motion_grammar: MotionGrammar
    intent: CreativeCaptionIntent
    style: StyleConfig
    layout: LayoutConfig
    composition_policy: CaptionCompositionPolicy
    placement: str
    accent_behavior: AccentBehavior
    envelope: IntensityEnvelope
    fallback_used: bool = False
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_intent_mode": self.intent.mode.value,
            "visual_intensity": self.intent.intensity.value,
            "semantic_span": list(self.composition_policy.hero_span),
            "composition": self.composition_policy.composition.value,
            "placement": self.placement,
            "reveal_mode": (
                RevealMode.PHRASE_ACCUMULATE.value
                if self.composition_policy.phrase_accumulate
                else RevealMode.WORD.value
            ),
            "motion_grammar": self.motion_grammar.value,
            "accent_behavior": self.accent_behavior.value,
            "accent_color": (
                None if self.accent_behavior is AccentBehavior.NONE
                else self.style.highlight_color
            ),
            "scale_glow_envelope": self.envelope.to_dict(),
            "resolved_style": {
                "editorial_scale": self.style.editorial_scale,
                "normal_scale": self.style.normal_scale,
                "white_glow_alpha": self.style.white_glow_alpha,
                "white_glow_highlight_alpha": self.style.white_glow_highlight_alpha,
                "caption_enter_duration_ms": self.style.caption_enter_duration_ms,
                "caption_enter_scale_start": self.style.caption_enter_scale_start,
                "word_reveal_duration_ms": self.style.word_reveal_duration_ms,
                "highlight_reveal_duration_ms": self.style.highlight_reveal_duration_ms,
                "highlight_reveal_scale_start": self.style.highlight_reveal_scale_start,
            },
            "reasons": self.intent.reason,
            "signals": list(self.intent.signals),
            "fallback_status": {
                "used": self.fallback_used,
                "reason": self.fallback_reason,
            },
        }


def _mvp_fallback(
    intent: CreativeCaptionIntent | None,
    base_style: StyleConfig,
    base_layout: LayoutConfig,
    reason: str,
) -> CreativeMotionDecision:
    safe_intent = intent if isinstance(intent, CreativeCaptionIntent) else CreativeCaptionIntent(
        reason="unknown creative intent",
        fallback_used=True,
    )
    return CreativeMotionDecision(
        motion_grammar=MotionGrammar.MVP_FALLBACK,
        intent=safe_intent,
        style=base_style,
        layout=replace(base_layout, position="bottom-center-safe", max_lines=min(2, base_layout.max_lines)),
        composition_policy=CaptionCompositionPolicy(composition=CaptionComposition.INLINE),
        placement="bottom-center-safe",
        accent_behavior=AccentBehavior.NONE,
        envelope=INTENSITY_ENVELOPES[VisualIntensity.LOW],
        fallback_used=True,
        fallback_reason=reason,
    )


def resolve_creative_motion(
    intent: CreativeCaptionIntent | object,
    plan: CaptionPlan,
    base_style: StyleConfig,
    base_layout: LayoutConfig,
) -> CreativeMotionDecision:
    """Resolve one deterministic, geometry-safe motion decision."""
    if not isinstance(intent, CreativeCaptionIntent):
        return _mvp_fallback(None, base_style, base_layout, "unknown intent type")
    count = len(plan.caption.words)
    if intent.fallback_used or count == 0:
        return _mvp_fallback(intent, base_style, base_layout, "creative intent requested fallback")
    if any(index < 0 or index >= count for index in intent.emphasis_span):
        return _mvp_fallback(intent, base_style, base_layout, "semantic span is outside caption")

    envelope = INTENSITY_ENVELOPES[intent.intensity]
    layout = replace(base_layout, position="bottom-center-safe", max_lines=min(2, base_layout.max_lines))
    span = intent.emphasis_span
    composition = intent.composition
    phrase_accumulate = (
        intent.reveal_mode is RevealMode.PHRASE_ACCUMULATE and len(span) >= 2
    )

    if intent.mode is CreativeIntentMode.NEUTRAL:
        grammar = MotionGrammar.QUIET_CONVERSATION
        accent = AccentBehavior.NONE
        span = ()
        composition = CaptionComposition.INLINE
        phrase_accumulate = False
        style = replace(
            base_style,
            normal_scale=envelope.normal_scale,
            editorial_word_limit=0,
            editorial_scale=envelope.hero_scale_max,
            highlight_color=base_style.font_color,
            white_glow_alpha=envelope.glow_alpha,
            white_glow_highlight_alpha=envelope.hero_glow_alpha,
            caption_enter_enabled=True,
            caption_enter_duration_ms=envelope.entrance_duration_ms,
            caption_enter_scale_start=envelope.entrance_scale,
            caption_enter_y_offset_ratio=0.003,
            word_reveal_duration_ms=envelope.word_reveal_duration_ms,
            highlight_reveal_duration_ms=envelope.hero_reveal_duration_ms,
            highlight_reveal_scale_start=envelope.hero_reveal_scale,
        )
    elif intent.mode is CreativeIntentMode.EMPHASIS:
        grammar = MotionGrammar.SEMANTIC_LANDING
        accent = AccentBehavior.PRESET_HERO
        if composition not in {CaptionComposition.INLINE, CaptionComposition.TWO_LINE_BALANCED}:
            composition = CaptionComposition.INLINE
        style = replace(
            base_style,
            normal_scale=envelope.normal_scale,
            editorial_word_limit=max(1, len(span)),
            editorial_scale=min(envelope.hero_scale_max, max(envelope.hero_scale_min, base_style.editorial_scale)),
            white_glow_alpha=envelope.glow_alpha,
            white_glow_highlight_alpha=envelope.hero_glow_alpha,
            caption_enter_enabled=True,
            caption_enter_duration_ms=envelope.entrance_duration_ms,
            caption_enter_scale_start=envelope.entrance_scale,
            caption_enter_y_offset_ratio=0.008,
            word_reveal_duration_ms=envelope.word_reveal_duration_ms,
            highlight_reveal_duration_ms=envelope.hero_reveal_duration_ms,
            highlight_reveal_scale_start=envelope.hero_reveal_scale,
        )
    elif intent.mode is CreativeIntentMode.PUNCH:
        isolated = count <= 2
        grammar = MotionGrammar.ISOLATED_PUNCH if isolated else MotionGrammar.BOTTOM_SAFE_PUNCH
        accent = AccentBehavior.HIGH_INTENSITY_PRESET
        span = tuple(range(count)) if isolated else span
        composition = CaptionComposition.INLINE
        phrase_accumulate = False
        if isolated and intent.placement_tendency is PlacementTendency.CENTER_WEIGHTED:
            layout = replace(layout, position="center")
        style = replace(
            base_style,
            normal_scale=envelope.normal_scale,
            editorial_word_limit=max(1, len(span)),
            editorial_scale=min(envelope.hero_scale_max, max(envelope.hero_scale_min, base_style.editorial_scale)),
            white_glow_alpha=envelope.glow_alpha,
            white_glow_highlight_alpha=envelope.hero_glow_alpha,
            caption_enter_enabled=True,
            caption_enter_duration_ms=envelope.entrance_duration_ms,
            caption_enter_scale_start=envelope.entrance_scale,
            caption_enter_y_offset_ratio=0.018,
            word_reveal_duration_ms=envelope.word_reveal_duration_ms,
            highlight_reveal_duration_ms=envelope.hero_reveal_duration_ms,
            highlight_reveal_scale_start=envelope.hero_reveal_scale,
        )
    else:  # CINEMATIC
        grammar = MotionGrammar.EDITORIAL_CINEMATIC
        accent = AccentBehavior.PRESET_HERO
        style = replace(
            base_style,
            normal_scale=0.99,
            editorial_word_limit=max(1, len(span)),
            editorial_scale=min(1.28, max(1.20, base_style.editorial_scale)),
            white_glow_alpha=32,
            white_glow_highlight_alpha=55,
            caption_enter_enabled=True,
            caption_enter_duration_ms=320,
            caption_enter_scale_start=0.975,
            caption_enter_y_offset_ratio=0.004,
            word_reveal_duration_ms=170,
            highlight_reveal_duration_ms=220,
            highlight_reveal_scale_start=0.95,
        )
        envelope = IntensityEnvelope(0.99, 1.20, 1.28, 32, 55, 320, 0.975, 170, 220, 0.95)

    policy = CaptionCompositionPolicy(
        composition=composition,
        hero_span=span,
        hero_uppercase=(grammar is MotionGrammar.ISOLATED_PUNCH),
        phrase_accumulate=phrase_accumulate,
    )
    return CreativeMotionDecision(
        motion_grammar=grammar,
        intent=intent,
        style=style,
        layout=layout,
        composition_policy=policy,
        placement=layout.position,
        accent_behavior=accent,
        envelope=envelope,
    )
