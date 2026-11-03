"""Video-wide creative visual styling plan and provenance (Layer 3 Creative Direction).

Owns video-level creative visual identity (palette, shadow intent, edge treatment,
backing treatment, emphasis policy, contrast policy, and provenance).
Does not perform layout geometry or pixel rendering.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, TYPE_CHECKING

from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import StyleConfig, VideoInfo
from magic_hour_subtitles._3_creative.style.style_behavior import resolve_style_behavior

if TYPE_CHECKING:
    from magic_hour_subtitles._1_understanding.content_profile import ContentStyleProfile
    from magic_hour_subtitles._3_creative.palette.palette_registry import PaletteSelection


VISUAL_STYLE_PLAN_SCHEMA_VERSION = "visual-style-plan.v1"


@dataclass(frozen=True)
class ColorPalette:
    """Video-wide palette colors."""

    primary: str
    accent: str
    secondary: str = ""
    muted: str = ""
    glow_rgb: tuple[int, int, int] = (255, 255, 255)


@dataclass(frozen=True)
class ShadowSpecification:
    """Shadow styling directives."""

    offset_x: int
    offset_y: int
    blur_radius: float
    color_rgba: tuple[int, int, int, int]


@dataclass(frozen=True)
class EdgeTreatmentSpecification:
    """Edge definition directives (stroke, optical core blur)."""

    treatment: str = "none"  # "none" | "stroke" | "optical_core_glow"
    width_px: int = 0
    color_rgba: tuple[int, int, int, int] = (0, 0, 0, 255)
    core_alpha: int = 0
    core_blur_px: float = 0.0


@dataclass(frozen=True)
class BackingSpecification:
    """Background and glow separation directives."""

    white_glow_enabled: bool = False
    white_glow_alpha: int = 55
    white_glow_highlight_alpha: int = 75
    white_glow_blur_ratio: float = 0.08
    white_glow_color: tuple[int, int, int] = (255, 255, 255)
    black_glow_enabled: bool = False
    black_glow_alpha: int = 215
    black_glow_blur_ratio: float = 0.08
    backplate_enabled: bool = False
    backplate_color: str = "#000000"
    backplate_alpha: int = 0
    backplate_padding_ratio: float = 0.10
    backplate_radius_ratio: float = 0.08


@dataclass(frozen=True)
class EmphasisAppearancePolicy:
    """Policy mapping semantic word roles to visual appearance."""

    hero_role: str = "accent"
    numeric_role: str = "accent"
    keyword_role: str = "primary"
    important_role: str = "accent"


@dataclass(frozen=True)
class ContrastPolicy:
    """Contract describing permitted readability adaptations post-layout."""

    mode: str = "safety_only"
    target_contrast_ratio: float = 4.5
    allow_shadow_strengthening: bool = True
    allow_edge_strengthening: bool = True
    allow_backing: bool = False
    allow_foreground_flip: bool = False
    temporal_hysteresis_frames: int = 15


@dataclass(frozen=True)
class VisualStyleProvenance:
    """Audit trail for every visual styling choice."""

    source: str  # "dynamic_style_default" | "caption_style_preset" | "content_style_profile" | "palette_registry" | "compatibility_default"
    preset_name: str | None = None
    palette_id: str | None = None
    reasons: tuple[str, ...] = ()
    candidate_scores: dict[str, float] = field(default_factory=dict)
    evidence_confidence: float = 1.0
    fallback_reason: str = "none"


@dataclass(frozen=True)
class VisualStylePlan:
    """Immutable Layer 3 video-wide visual styling contract."""

    schema_version: str
    palette: ColorPalette
    shadow: ShadowSpecification
    edge: EdgeTreatmentSpecification
    backing: BackingSpecification
    emphasis: EmphasisAppearancePolicy
    contrast_policy: ContrastPolicy
    provenance: VisualStyleProvenance

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def resolve_visual_style_plan(
    video_info: VideoInfo,
    style: StyleConfig,
    *,
    content_style_profile: Any = None,
    caption_style_preset: Any = None,
    preset_source: str | None = None,
    palette_selection: Any = None,
    category: str | None = None,
    video_chromatic_profile: Any = None,
    visual_intelligence: bool = True,
    is_script_emphasis: bool = False,
) -> VisualStylePlan:
    """Resolve explicit, immutable video-wide visual styling with complete provenance.

    In Stage 3, deterministically scores canonical palettes against semantic category,
    content style profile, and video-wide chromatic evidence.
    """
    font_size = style.font_size
    if font_size <= 0:
        ratio = 0.043 if video_info.height > video_info.width else 0.060
        font_size = max(1, round(video_info.height * ratio))

    behavior = resolve_style_behavior(style)

    # 1. Palette & Provenance Resolution
    if palette_selection is not None:
        palette_id = getattr(palette_selection.palette_id, "value", str(palette_selection.palette_id))
        palette = ColorPalette(
            primary=palette_selection.primary,
            accent=palette_selection.accent,
            secondary=palette_selection.primary,
            muted=palette_selection.primary,
            glow_rgb=palette_selection.glow_rgb,
        )
        provenance = VisualStyleProvenance(
            source="palette_registry",
            palette_id=palette_id,
            reasons=palette_selection.reason_codes,
        )
    elif caption_style_preset is not None and preset_source == "normal-mode":
        palette = ColorPalette(
            primary=style.font_color or "#FFFFFF",
            accent=style.highlight_color or "#FFFFFF",
            secondary=style.font_color or "#FFFFFF",
            muted=style.font_color or "#FFFFFF",
            glow_rgb=style.white_glow_color or (255, 255, 255),
        )
        provenance = VisualStyleProvenance(
            source="caption_style_preset",
            preset_name="normal_subtitle",
            reasons=("normal_mode_safe", "preset:normal_subtitle"),
        )
    elif style.caption_style_mode in (CaptionStyleMode.EDITORIAL, CaptionStyleMode.POLISHED):
        palette = ColorPalette(
            primary=style.font_color or "#FFFFFF",
            accent=style.highlight_color or "#FFD700",
            secondary=style.font_color or "#FFFFFF",
            muted=style.font_color or "#FFFFFF",
            glow_rgb=style.white_glow_color or (255, 255, 255),
        )
        provenance = VisualStyleProvenance(
            source="compatibility_default",
            # Informational only; plans saved before the mode rename carry
            # "version:v1"/"version:v2" here and "style_v3_default" as source.
            reasons=(f"mode:{style.caption_style_mode.value}",),
        )
    elif (
        caption_style_preset is not None
        and getattr(getattr(caption_style_preset, "name", None), "value", None) == "tech-premium"
    ):
        # The tech treatment uses one persistent accent for specifications and
        # product names; background sampling must not wash it back to white.
        accent = caption_style_preset.hero_color
        palette = ColorPalette(
            primary=style.font_color or "#FFFFFF",
            accent=accent,
            secondary=accent,
            muted="#94A3B8",
            glow_rgb=tuple(int(accent[index:index + 2], 16) for index in (1, 3, 5)),
        )
        provenance = VisualStyleProvenance(
            source="caption_style_preset",
            preset_name="tech-premium",
            reasons=("preset:tech-premium", "stable_technical_accent"),
        )
    elif visual_intelligence and (category is not None or content_style_profile is not None or video_chromatic_profile is not None):
        # Stage 3 Deterministic Canonical Palette Scoring
        from magic_hour_subtitles._3_creative.palette.palette_registry import score_palette_candidates
        scoring_result = score_palette_candidates(
            category=category,
            profile=content_style_profile,
            chroma=video_chromatic_profile,
            is_script_emphasis=is_script_emphasis,
        )
        cpal = scoring_result.selected_palette
        palette = ColorPalette(
            primary=cpal.primary,
            accent=cpal.accent,
            secondary=cpal.secondary,
            muted=cpal.muted,
            glow_rgb=cpal.glow_rgb,
        )
        provenance = VisualStyleProvenance(
            source="palette_registry",
            palette_id=cpal.palette_id.value,
            reasons=scoring_result.winning_reasons,
            candidate_scores=scoring_result.candidate_scores,
            evidence_confidence=scoring_result.evidence_confidence,
        )
    elif caption_style_preset is not None:
        if hasattr(caption_style_preset, "name"):
            preset_name = getattr(caption_style_preset.name, "value", str(caption_style_preset.name))
        else:
            preset_name = getattr(caption_style_preset, "value", str(caption_style_preset))
        palette = ColorPalette(
            primary=style.font_color or "#FFFFFF",
            accent=getattr(caption_style_preset, "hero_color", style.highlight_color or "#FFF9EF"),
            secondary=style.font_color or "#FFFFFF",
            muted=style.font_color or "#FFFFFF",
            glow_rgb=style.white_glow_color or (255, 255, 255),
        )
        provenance = VisualStyleProvenance(
            source="caption_style_preset",
            preset_name=preset_name,
            reasons=(f"preset:{preset_name}", f"source:{preset_source or 'preset'}"),
        )
    else:
        # Dynamic style default.
        palette = ColorPalette(
            primary=style.font_color or "#FFFFFF",
            accent=style.highlight_color or "#FFFFFF",
            secondary=style.font_color or "#FFFFFF",
            muted=style.font_color or "#FFFFFF",
            glow_rgb=style.white_glow_color or (255, 255, 255),
        )
        cat_reason = f"category:{category}" if category else "category:unknown"
        provenance = VisualStyleProvenance(
            source="dynamic_style_default",
            reasons=("dynamic_optical_defaults", cat_reason),
        )

    # 2. Shadow Resolution. A preset with authored readability owns its
    # shadow exactly, including none (alpha 0); otherwise 0 means unset.
    from .caption_style_presets import caption_style_preset_named
    authored = caption_style_preset_named(provenance.preset_name)
    shadow_offset = style.shadow_offset if style.shadow_offset > 0 else max(1, round(font_size * 0.04))
    if authored is not None and authored.authored_readability:
        shadow_offset, shadow_blur, shadow_alpha = style.shadow_offset, style.shadow_blur, style.shadow_alpha
    elif behavior.is_dynamic:
        shadow_blur = style.shadow_blur if style.shadow_blur > 0 else round(font_size * 0.06, 2)
        shadow_alpha = style.shadow_alpha if style.shadow_alpha > 0 else 160
    elif behavior.is_editorial:
        shadow_blur = style.shadow_blur
        shadow_alpha = 140
    else:
        shadow_blur = style.shadow_blur
        shadow_alpha = style.shadow_alpha

    shadow = ShadowSpecification(
        offset_x=shadow_offset,
        offset_y=shadow_offset,
        blur_radius=shadow_blur,
        color_rgba=(0, 0, 0, shadow_alpha),
    )

    # 3. Edge Treatment Resolution
    # Dynamic mode uses optical core glow as the active edge treatment.
    effective_outline_width = 0 if (behavior.is_dynamic and style.outline_width == 5) else style.outline_width
    if effective_outline_width > 0 and getattr(style, "outline_alpha", 255) > 0:
        edge = EdgeTreatmentSpecification(
            treatment="stroke",
            width_px=effective_outline_width,
            color_rgba=(0, 0, 0, getattr(style, "outline_alpha", 255)),
            core_alpha=0,
            core_blur_px=0.0,
        )
    else:
        core_blur = max(1.0, round(font_size * getattr(style, "optical_core_glow_blur_ratio", 0.035), 2))
        edge = EdgeTreatmentSpecification(
            treatment="optical_core_glow",
            width_px=0,
            color_rgba=(0, 0, 0, 0),
            core_alpha=getattr(style, "optical_core_glow_alpha", 220),
            core_blur_px=core_blur,
        )

    # 4. Backing Resolution
    white_glow_enabled = bool(style.white_glow_enabled)
    backing = BackingSpecification(
        white_glow_enabled=white_glow_enabled,
        white_glow_alpha=style.white_glow_alpha,
        white_glow_highlight_alpha=style.white_glow_highlight_alpha,
        white_glow_blur_ratio=style.white_glow_blur_ratio,
        white_glow_color=palette.glow_rgb,
        black_glow_enabled=getattr(style, "black_glow_enabled", True),
        black_glow_alpha=getattr(style, "black_glow_alpha", 215),
        black_glow_blur_ratio=getattr(style, "black_glow_blur_ratio", 0.08),
        backplate_enabled=bool(style.backplate_enabled),
        backplate_color=style.backplate_color,
        backplate_alpha=style.backplate_alpha,
        backplate_padding_ratio=style.backplate_padding_ratio,
        backplate_radius_ratio=style.backplate_radius_ratio,
    )

    # 5. Emphasis & Contrast Policy
    emphasis = EmphasisAppearancePolicy(
        hero_role="accent",
        numeric_role="accent",
        keyword_role="primary",
        important_role="accent",
    )

    # The preset declares its readability device (CaptionStylePreset
    # large_display, no_edge_stroke, authored_readability).
    from .caption_style_presets import caption_style_preset_named
    preset = caption_style_preset_named(provenance.preset_name)
    large_display = bool(preset and preset.large_display)
    no_edge = large_display or bool(preset and preset.no_edge_stroke)
    if no_edge:
        edge = replace(edge, treatment="stroke", width_px=0,
                       color_rgba=(0, 0, 0, 0), core_alpha=0)
    authored_support = bool(preset and preset.authored_readability)
    contrast_policy = ContrastPolicy(
        mode="large_display" if large_display else "safety_only",
        target_contrast_ratio=3. if large_display else 4.5,
        allow_shadow_strengthening=not authored_support,
        allow_edge_strengthening=not (no_edge or large_display or authored_support),
        # Tier 3 emergency backing: enabled for extreme bright / blown-out backgrounds
        # (mean_luma >= 225 or worst_luma >= 245). Activates a subtle dark backplate
        # to restore readability when Tier 0-2 adaptations are insufficient.
        allow_backing=not (large_display or authored_support),
        allow_foreground_flip=False,
    )

    return VisualStylePlan(
        schema_version=VISUAL_STYLE_PLAN_SCHEMA_VERSION,
        palette=palette,
        shadow=shadow,
        edge=edge,
        backing=backing,
        emphasis=emphasis,
        contrast_policy=contrast_policy,
        provenance=provenance,
    )


def apply_visual_style_plan_to_style(style: StyleConfig, plan: VisualStylePlan) -> StyleConfig:
    """Synchronize a StyleConfig object with a resolved VisualStylePlan."""
    return replace(
        style,
        font_color=plan.palette.primary,
        highlight_color=plan.palette.accent,
        white_glow_color=plan.palette.glow_rgb,
        shadow_offset=plan.shadow.offset_x,
        shadow_blur=plan.shadow.blur_radius,
        shadow_alpha=plan.shadow.color_rgba[3],
        white_glow_enabled=plan.backing.white_glow_enabled,
        white_glow_alpha=plan.backing.white_glow_alpha,
        white_glow_highlight_alpha=plan.backing.white_glow_highlight_alpha,
        white_glow_blur_ratio=plan.backing.white_glow_blur_ratio,
        black_glow_enabled=plan.backing.black_glow_enabled,
        black_glow_alpha=plan.backing.black_glow_alpha,
        black_glow_blur_ratio=plan.backing.black_glow_blur_ratio,
        optical_core_glow_enabled=(plan.edge.treatment == "optical_core_glow"),
        optical_core_glow_alpha=plan.edge.core_alpha,
        optical_core_glow_blur_ratio=(
            plan.edge.core_blur_px / style.font_size
            if style.font_size > 0 and plan.edge.core_blur_px > 0
            else 0.035
        ),
        backplate_enabled=plan.backing.backplate_enabled,
        backplate_color=plan.backing.backplate_color,
        backplate_alpha=plan.backing.backplate_alpha,
        backplate_padding_ratio=plan.backing.backplate_padding_ratio,
        backplate_radius_ratio=plan.backing.backplate_radius_ratio,
        visual_style_plan=plan,
    )
