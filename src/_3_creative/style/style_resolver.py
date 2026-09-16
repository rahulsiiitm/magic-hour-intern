"""Resolve legacy style flags into one current runtime behavior description.

The public configuration still exposes ``style_v1``/``style_v2``/``style_v3``
for compatibility.  Internal orchestration should use this module so precedence
and cross-stage behavior are defined once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from src.core.models import PipelineConfig, StyleConfig


class StyleVersion(str, Enum):
    BASELINE = "baseline"
    V1 = "v1"
    V2 = "v2"
    V3 = "v3"


@dataclass(frozen=True)
class StyleBehavior:
    """Current cross-stage behavior for one resolved style version."""

    version: StyleVersion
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
    def is_v1(self) -> bool:
        return self.version is StyleVersion.V1

    @property
    def is_v2(self) -> bool:
        return self.version is StyleVersion.V2

    @property
    def is_v3(self) -> bool:
        return self.version is StyleVersion.V3


STYLE_BEHAVIORS = {
    StyleVersion.BASELINE: StyleBehavior(StyleVersion.BASELINE),
    StyleVersion.V1: StyleBehavior(StyleVersion.V1),
    StyleVersion.V2: StyleBehavior(
        StyleVersion.V2,
        paired_geometry=True,
        phrase_polish=True,
        allows_behind_subject=False,
        force_dynamic_captions=True,
        max_layout_lines=2,
    ),
    StyleVersion.V3: StyleBehavior(
        StyleVersion.V3,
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


def select_style_version(
    style: StyleConfig | None = None,
    *,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> StyleVersion:
    """Return the active version using the established V3 > V2 > V1 order."""

    if style_v3 or (style is not None and style.style_v3):
        return StyleVersion.V3
    if style_v2 or (style is not None and style.style_v2):
        return StyleVersion.V2
    if style_v1 or (style is not None and style.style_v1):
        return StyleVersion.V1
    return StyleVersion.BASELINE


def style_flags(version: StyleVersion | str) -> dict[str, bool]:
    """Return compatibility booleans for an already-selected version."""

    version = StyleVersion(version)
    return {
        "style_v1": version is StyleVersion.V1,
        "style_v2": version is StyleVersion.V2,
        "style_v3": version is StyleVersion.V3,
    }


def resolve_style_behavior(
    style: StyleConfig | None = None,
    *,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> StyleBehavior:
    version = select_style_version(
        style,
        style_v1=style_v1,
        style_v2=style_v2,
        style_v3=style_v3,
    )
    return STYLE_BEHAVIORS[version]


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

    if not has_v1_or_v2 and not has_v3 and (config.ai_creative or config.creative_plan):
        effective_style_v3 = True
    else:
        effective_style_v3 = config.style_v3

    behavior = resolve_style_behavior(
        config.style,
        style_v1=config.style_v1,
        style_v2=config.style_v2,
        style_v3=effective_style_v3,
    )
    flags = style_flags(behavior.version)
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
