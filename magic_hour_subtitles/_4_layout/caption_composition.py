"""Evaluation-friendly display composition for already analyzed captions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class CaptionComposition(str, Enum):
    INLINE = "inline"
    HERO_SECOND_LINE = "hero-second-line"
    HERO_CENTERED = "hero-centered"
    TWO_LINE_BALANCED = "two-line-balanced"


@dataclass(frozen=True)
class CaptionCompositionPolicy:
    """Display-only choices; word timing and caption membership are untouched."""

    composition: CaptionComposition = CaptionComposition.INLINE
    hero_span: tuple[int, ...] = ()
    hero_uppercase: bool = False
    line_gap_multiplier: float = 1.0
    stroke_width: int | None = None
    stroke_color: str | None = None
    stroke_alpha: int | None = None
    backplate_enabled: bool | None = None
    backplate_color: str | None = None
    backplate_alpha: int | None = None
    backplate_padding_ratio: float | None = None
    backplate_radius_ratio: float | None = None
    # Evaluation-only reveal behavior. Layout and renderer primitives stay the
    # same; LayoutEngine falls back to ordinary WORD reveal when the span or
    # resolved geometry is not safe for a shared settle.
    phrase_accumulate: bool = False
    # Group reveal uses the already-measured complete caption at speech onset.
    whole_caption_reveal: bool = False
    word_spacing_multiplier: float = 1.
    # Explicit measured group width; ordinary captions retain their compact cap.
    caption_width_ratio: float | None = None
    # CSS line boxes for authored rows: (ascent, descent) in em of each row's
    # largest scale, as ``line-height: 1`` resolves them. Rows then stack by
    # line box instead of measured ink plus a gap. None keeps ink stacking.
    line_box_em: tuple[float, float] | None = None
    # True: rows are centred on the block whatever side it is placed on
    # (a face-side block otherwise aligns its rows toward the face).
    center_rows: bool = False

    def __post_init__(self) -> None:
        if self.caption_width_ratio is not None and not .2 <= self.caption_width_ratio <= 1.:
            raise ValueError("caption width ratio must be between 0.2 and 1.0")
        span = self.hero_span
        if len(span) > 3:
            raise ValueError("hero span supports at most three words")
        if span and (min(span) < 0 or tuple(range(span[0], span[-1] + 1)) != span):
            raise ValueError("hero span must contain contiguous non-negative indices")
        if self.stroke_width is not None and self.stroke_width < 0:
            raise ValueError("stroke width cannot be negative")
        for name, value in (
            ("stroke alpha", self.stroke_alpha),
            ("backplate alpha", self.backplate_alpha),
        ):
            if value is not None and not 0 <= value <= 255:
                raise ValueError(f"{name} must be between 0 and 255")
        if (
            self.backplate_padding_ratio is not None
            and self.backplate_padding_ratio < 0
        ) or (
            self.backplate_radius_ratio is not None
            and self.backplate_radius_ratio < 0
        ):
            raise ValueError("backplate ratios cannot be negative")
        if not .5 <= self.word_spacing_multiplier <= 3.:
            raise ValueError("word spacing multiplier must be between 0.5 and 3.0")
        if not 0.8 <= self.line_gap_multiplier <= 6.0:
            raise ValueError("line gap multiplier must be between 0.8 and 6.0")


@dataclass(frozen=True)
class CompositionDiagnostics:
    requested_policy: str
    resolved_policy: str
    resolved_lines: tuple[str, ...]
    hero_span: tuple[int, ...]
    hero_text: str
    hero_only_casing: bool
    measured_line_widths: tuple[float, ...]
    layout_bbox: tuple[int, int, int, int]
    fallback_composition: str | None
    clipping_prevention_triggered: bool

    def to_dict(self) -> dict:
        return {
            "requested_policy": self.requested_policy,
            "resolved_policy": self.resolved_policy,
            "resolved_lines": list(self.resolved_lines),
            "hero_span": list(self.hero_span),
            "hero_text": self.hero_text,
            "hero_only_casing": self.hero_only_casing,
            "measured_line_widths": list(self.measured_line_widths),
            "layout_bbox": list(self.layout_bbox),
            "fallback_composition": self.fallback_composition,
            "clipping_prevention_triggered": self.clipping_prevention_triggered,
        }


PRESET_COMPOSITION_PREFERENCES: dict[str, tuple[CaptionComposition, ...]] = {
    "clean-editorial": (
        CaptionComposition.INLINE,
        CaptionComposition.TWO_LINE_BALANCED,
    ),
    "tech-premium": (
        CaptionComposition.INLINE,
        CaptionComposition.TWO_LINE_BALANCED,
    ),
    "educational-focus": (
        CaptionComposition.INLINE,
        CaptionComposition.TWO_LINE_BALANCED,
    ),
    "social-punch": (
        CaptionComposition.INLINE,
        CaptionComposition.HERO_SECOND_LINE,
        CaptionComposition.HERO_CENTERED,
    ),
    "sports-hype": (
        CaptionComposition.HERO_SECOND_LINE,
        CaptionComposition.HERO_CENTERED,
    ),
    "cinematic-minimal": (
        CaptionComposition.INLINE,
        CaptionComposition.TWO_LINE_BALANCED,
    ),
    "creator-story": (
        CaptionComposition.INLINE,
        CaptionComposition.HERO_SECOND_LINE,
        CaptionComposition.HERO_CENTERED,
    ),
    "creator-casual": (
        CaptionComposition.INLINE,
        CaptionComposition.HERO_SECOND_LINE,
    ),
}


def apply_composition_effects(style, policy: CaptionCompositionPolicy):
    """Apply optional V3 readability effects without changing default styles."""
    return replace(
        style,
        uppercase=False if policy.hero_uppercase else style.uppercase,
        outline_width=(
            style.outline_width
            if policy.stroke_width is None else policy.stroke_width
        ),
        outline_color=(
            style.outline_color
            if policy.stroke_color is None else policy.stroke_color
        ),
        outline_alpha=(
            style.outline_alpha
            if policy.stroke_alpha is None else policy.stroke_alpha
        ),
        backplate_enabled=(
            style.backplate_enabled
            if policy.backplate_enabled is None else policy.backplate_enabled
        ),
        backplate_color=(
            style.backplate_color
            if policy.backplate_color is None else policy.backplate_color
        ),
        backplate_alpha=(
            style.backplate_alpha
            if policy.backplate_alpha is None else policy.backplate_alpha
        ),
        backplate_padding_ratio=(
            style.backplate_padding_ratio
            if policy.backplate_padding_ratio is None
            else policy.backplate_padding_ratio
        ),
        backplate_radius_ratio=(
            style.backplate_radius_ratio
            if policy.backplate_radius_ratio is None
            else policy.backplate_radius_ratio
        ),
    )
