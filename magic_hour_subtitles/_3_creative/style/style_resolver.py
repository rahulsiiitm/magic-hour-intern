"""Resolve semantic caption style modes and legacy flags into runtime behavior.

The public configuration still exposes ``style_v1``/``style_v2``/``style_v3``
as deprecated compatibility fields. Internal orchestration uses semantic modes
so precedence and cross-stage behavior are defined once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from magic_hour_subtitles.core.models import PipelineConfig, StyleConfig


class CaptionStyleMode(str, Enum):
    """Internal renderer/layout capability families."""

    CLASSIC = "classic"
    EDITORIAL = "editorial"
    POLISHED = "polished"
    DYNAMIC = "dynamic"




@dataclass(frozen=True)
class StyleBehavior:
    """Current cross-stage behavior for one resolved semantic style mode."""

    mode: CaptionStyleMode
    paired_geometry: bool = False
    phrase_polish: bool = False
    progressive_reveal: bool = False
    adaptive_placement: bool = False
    allows_behind_subject: bool = True
    force_dynamic_captions: bool = False
    force_smart_placement: bool = False
    max_layout_lines: int | None = None
    person_safe_threshold: float | None = None


    @property
    def is_editorial(self) -> bool:
        return self.mode is CaptionStyleMode.EDITORIAL

    @property
    def is_polished(self) -> bool:
        return self.mode is CaptionStyleMode.POLISHED

    @property
    def is_dynamic(self) -> bool:
        return self.mode is CaptionStyleMode.DYNAMIC



STYLE_BEHAVIORS = {
    CaptionStyleMode.CLASSIC: StyleBehavior(CaptionStyleMode.CLASSIC),
    CaptionStyleMode.EDITORIAL: StyleBehavior(CaptionStyleMode.EDITORIAL),
    CaptionStyleMode.POLISHED: StyleBehavior(
        CaptionStyleMode.POLISHED,
        paired_geometry=True,
        phrase_polish=True,
        allows_behind_subject=False,
        force_dynamic_captions=True,
        max_layout_lines=2,
    ),
    CaptionStyleMode.DYNAMIC: StyleBehavior(
        CaptionStyleMode.DYNAMIC,
        paired_geometry=True,
        phrase_polish=True,
        progressive_reveal=True,
        adaptive_placement=True,
        allows_behind_subject=False,
        force_dynamic_captions=True,
        max_layout_lines=2,
        person_safe_threshold=0.12,
    ),
}


def select_caption_style_mode(
    style: StyleConfig | None = None,
    *,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> CaptionStyleMode:
    """Return the active mode using the established dynamic precedence."""

    if style_v3 or (style is not None and style.style_v3):
        return CaptionStyleMode.DYNAMIC
    if style_v2 or (style is not None and style.style_v2):
        return CaptionStyleMode.POLISHED
    if style_v1 or (style is not None and style.style_v1):
        return CaptionStyleMode.EDITORIAL
    return CaptionStyleMode.CLASSIC


def style_flags(mode: CaptionStyleMode | str) -> dict[str, bool]:
    """Return deprecated compatibility booleans for a selected mode."""

    mode = CaptionStyleMode(mode)
    return {
        "style_v1": mode is CaptionStyleMode.EDITORIAL,
        "style_v2": mode is CaptionStyleMode.POLISHED,
        "style_v3": mode is CaptionStyleMode.DYNAMIC,
    }


def renderer_mode_identifier(mode: CaptionStyleMode | str) -> str:
    """Describe the selected runtime renderer capabilities."""
    return CaptionStyleMode(mode).value


def resolve_style_behavior(
    style: StyleConfig | None = None,
    *,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> StyleBehavior:
    mode = select_caption_style_mode(
        style,
        style_v1=style_v1,
        style_v2=style_v2,
        style_v3=style_v3,
    )
    return STYLE_BEHAVIORS[mode]


def resolve_pipeline_style(config: PipelineConfig) -> tuple[PipelineConfig, StyleBehavior]:
    """Normalize duplicated compatibility flags without mutating the caller."""

    has_v1_or_v2 = (
        config.style_v1 or config.style_v2
        or (config.style is not None and (
            getattr(config.style, "style_v1", False) or getattr(config.style, "style_v2", False)
        ))
    )
    has_v3 = (
        config.style_v3
        or (config.style is not None and getattr(config.style, "style_v3", False))
    )

    if not has_v1_or_v2 and not has_v3 and (config.ai_creative or config.creative_plan or config.ai_palette or config.caption_accent_color):
        effective_style_v3 = True
    else:
        effective_style_v3 = config.style_v3

    behavior = resolve_style_behavior(
        config.style,
        style_v1=config.style_v1,
        style_v2=config.style_v2,
        style_v3=effective_style_v3,
    )
    flags = style_flags(behavior.mode)
    resolved_style = replace(config.style, **flags)
    resolved = replace(
        config,
        style=resolved_style,
        **flags,
        dynamic_captions=(
            config.dynamic_captions or behavior.force_dynamic_captions
        ),
        smart_placement=(
            config.smart_placement or behavior.force_smart_placement
        ),
        behind_subject=(
            config.behind_subject and behavior.allows_behind_subject
        ),
    )
    return resolved, behavior
