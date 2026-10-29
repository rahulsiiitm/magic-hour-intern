"""Resolve the selected caption style mode into cross-stage runtime behavior.

``StyleConfig.caption_style_mode`` selects a capability family; this module
defines what each family means for layout, rendering and orchestration once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import PipelineConfig, StyleConfig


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


def resolve_style_behavior(style: StyleConfig | None = None) -> StyleBehavior:
    mode = style.caption_style_mode if style is not None else CaptionStyleMode.CLASSIC
    return STYLE_BEHAVIORS[CaptionStyleMode(mode)]


def renderer_mode_identifier(mode: CaptionStyleMode | str) -> str:
    """Describe the selected runtime renderer capabilities."""
    return CaptionStyleMode(mode).value


def resolve_pipeline_style(config: PipelineConfig) -> tuple[PipelineConfig, StyleBehavior]:
    """Apply the selected mode's orchestration behavior without mutating the caller."""

    resolved_style = config.style
    if (
        resolved_style.caption_style_mode is CaptionStyleMode.CLASSIC
        and (config.ai_creative or config.creative_plan or config.ai_palette or config.caption_accent_color)
    ):
        resolved_style = replace(resolved_style, caption_style_mode=CaptionStyleMode.DYNAMIC)

    behavior = resolve_style_behavior(resolved_style)
    resolved = replace(
        config,
        style=resolved_style,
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
