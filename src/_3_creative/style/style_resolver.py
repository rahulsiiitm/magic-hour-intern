"""Resolve semantic caption style modes and legacy flags into runtime behavior.

The public configuration still exposes ``style_v1``/``style_v2``/``style_v3``
as deprecated compatibility fields. Internal orchestration uses semantic modes
so precedence and cross-stage behavior are defined once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from src.core.models import PipelineConfig, StyleConfig


class CaptionStyleMode(str, Enum):
    """Canonical renderer/layout behavior families.

    Historical strings remain accepted by ``_missing_`` and the member aliases
    below. They are adapters, not the preferred internal vocabulary.
    """

    CLASSIC = "classic"
    EDITORIAL = "editorial"
    POLISHED = "polished"
    DYNAMIC = "dynamic"

    @classmethod
    def _missing_(cls, value: object) -> CaptionStyleMode | None:
        if isinstance(value, str):
            return LEGACY_STYLE_MODES.get(value.lower())
        return None


LEGACY_STYLE_MODES: dict[str, CaptionStyleMode] = {
    "baseline": CaptionStyleMode.CLASSIC,
    "v1": CaptionStyleMode.EDITORIAL,
    "v2": CaptionStyleMode.POLISHED,
    "v3": CaptionStyleMode.DYNAMIC,
}

LEGACY_STYLE_IDENTIFIERS: dict[CaptionStyleMode, str] = {
    mode: legacy for legacy, mode in LEGACY_STYLE_MODES.items()
}

class StyleVersion(str, Enum):
    """Deprecated legacy enum retained with unchanged values."""

    BASELINE = "baseline"
    V1 = "v1"
    V2 = "v2"
    V3 = "v3"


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
    def version(self) -> StyleVersion:
        """Deprecated attribute alias retained for source compatibility."""
        return StyleVersion(legacy_style_identifier(self.mode))

    @property
    def is_editorial(self) -> bool:
        return self.mode is CaptionStyleMode.EDITORIAL

    @property
    def is_polished(self) -> bool:
        return self.mode is CaptionStyleMode.POLISHED

    @property
    def is_dynamic(self) -> bool:
        return self.mode is CaptionStyleMode.DYNAMIC

    # Deprecated property aliases retained for source compatibility.
    is_v1 = property(lambda self: self.is_editorial)
    is_v2 = property(lambda self: self.is_polished)
    is_v3 = property(lambda self: self.is_dynamic)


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


def style_flags(mode: CaptionStyleMode | StyleVersion | str) -> dict[str, bool]:
    """Return deprecated compatibility booleans for a selected mode."""

    mode = CaptionStyleMode(mode.value if isinstance(mode, StyleVersion) else mode)
    return {
        "style_v1": mode is CaptionStyleMode.EDITORIAL,
        "style_v2": mode is CaptionStyleMode.POLISHED,
        "style_v3": mode is CaptionStyleMode.DYNAMIC,
    }


def legacy_style_identifier(mode: CaptionStyleMode | StyleVersion | str) -> str:
    """Serialize a mode with the unchanged historical identifier."""
    if isinstance(mode, StyleVersion):
        return mode.value
    return LEGACY_STYLE_IDENTIFIERS[CaptionStyleMode(mode)]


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


def select_style_version(
    style: StyleConfig | None = None,
    *,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> StyleVersion:
    """Deprecated resolver returning the unchanged historical enum."""
    mode = select_caption_style_mode(
        style,
        style_v1=style_v1,
        style_v2=style_v2,
        style_v3=style_v3,
    )
    return StyleVersion(legacy_style_identifier(mode))
