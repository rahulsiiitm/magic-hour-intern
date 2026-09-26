"""Typography and visual style configuration for Magic Hour Subtitles.

Keeps visual styling decisions (fonts, colors, scales, animations, strokes)
separate from transcript and semantic analysis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from src.core.models import CaptionPlan, CaptionStyle, FontRole, StyleConfig, Tone, VideoInfo
from .style_resolver import CaptionStyleMode, select_caption_style_mode
from .style_profiles import (
    CaptionBehaviorPolicy,
    EditorialAllowance,
    EmphasisIntensity,
    MotionIntensity,
    StyleProfile,
)
from ..typography.font_profiles import resolve_font_profile
from ..typography.typography import FONTS_DIR, FontPair, resolve_font_pair


DEFAULT_NORMAL_FONT = "Inter/static/Inter_24pt-Medium.ttf"
DEFAULT_EDITORIAL_FONT = "Allura/Allura-Regular.ttf"
DEFAULT_EDITORIAL_NORMAL_FONT = "Montserrat/static/Montserrat-Bold.ttf"
# Deprecated constant alias.
DEFAULT_V1_NORMAL_FONT = DEFAULT_EDITORIAL_NORMAL_FONT


TONE_STYLES: dict[Tone, CaptionStyle] = {
    Tone.NEUTRAL: CaptionStyle(
        font_color="#FFFFFF", active_color="#FFD166", keyword_color="#FFE29A",
        keyword_scale=1.09, active_scale=1.15, combined_scale=1.20,
    ),
    Tone.EXCITED: CaptionStyle(
        font_color="#FFFFFF", active_color="#FF6B4A", keyword_color="#FF8A65",
        outline_width_delta=1, keyword_scale=1.12, active_scale=1.17,
        combined_scale=1.21,
    ),
    Tone.SERIOUS: CaptionStyle(
        font_color="#FFFFFF", active_color="#4DD0E1", keyword_color="#80DEEA",
        outline_width_delta=2, keyword_scale=1.07, active_scale=1.08,
        combined_scale=1.12,
    ),
    Tone.QUESTION: CaptionStyle(
        font_color="#FFFFFF", active_color="#B8FF5A", keyword_color="#45E6E6",
        outline_width_delta=1, keyword_scale=1.09, active_scale=1.13,
        combined_scale=1.18, active_y_offset_frac=-0.04,
    ),
}


@dataclass(frozen=True)
class EditorialStyleDefinition:
    """Centralized parameters for the editorial style family."""

    normal_font_name: str = DEFAULT_EDITORIAL_NORMAL_FONT
    editorial_font_name: str = DEFAULT_EDITORIAL_FONT

    font_color: str = "#FFFFFF"
    keyword_color: str = "#FFFFFF"
    active_color: str = "#FFFFFF"

    normal_scale: float = 1.00
    editorial_scale: float = 1.14
    active_scale_delta: float = 0.05

    outline_width_frac: float = 0.04
    shadow_offset_frac: float = 0.035
    outline_color: str = "#141414"
    shadow_color: str = "#000000"
    shadow_alpha: int = 140

    editorial_word_limit: int = 1


EDITORIAL_STYLE_DEFAULTS = EditorialStyleDefinition()


@dataclass(frozen=True)
class PolishedStyleDefinition:
    """Restrained paired-typography style defaults."""

    font_pair: str = "modern_editorial"
    font_color: str = "#FFFFFF"
    active_color: str = "#FFFFFF"
    outline_color: str = "#141414"
    shadow_color: str = "#000000"
    editorial_word_limit: int = 1
    font_size_ratio: float = 0.047
    portrait_font_size_ratio: float = 0.037
    active_scale_delta: float = 0.025
    outline_width_frac: float = 0.028
    shadow_offset_frac: float = 0.025
    shadow_blur_frac: float = 0.035
    shadow_alpha: int = 115
    word_spacing: float = 0.92
    line_gap_frac: float = 0.18


POLISHED_STYLE_DEFAULTS = PolishedStyleDefinition()


@dataclass(frozen=True)
class DynamicStyleDefinition:
    font_pair: str = "veed_script"
    landscape_caption_width_ratio: float = 0.42
    highlight_scale_multiplier: float = 1.12
    font_size_ratio: float = 0.060
    portrait_font_size_ratio: float = 0.043
    primary_tracking_em: float = -0.025
    highlight_tracking_em: float = 0.0
    word_spacing: float = 0.90
    line_gap_frac: float = 0.16
    font_color: str = "#FFFFFF"
    outline_width: int = 0
    shadow_offset_frac: float = 0.04
    shadow_blur_frac: float = 0.06
    shadow_alpha: int = 155
    normal_reveal_scale: float = 0.98
    highlight_reveal_scale: float = 0.97
    word_reveal_delay_ms: int = 130
    white_glow_enabled: bool = True
    white_glow_alpha: int = 55
    white_glow_highlight_alpha: int = 75
    white_glow_blur_ratio: float = 0.08
    speech_anchored_reveal: bool = True
    perceptual_word_offset_ms: int = 30
    caption_enter_enabled: bool = True
    caption_enter_duration_ms: int = 200
    caption_enter_scale_start: float = 0.96
    caption_enter_y_offset_ratio: float = 0.015
    word_reveal_duration_ms: int = 120
    highlight_reveal_duration_ms: int = 160
    opening_fade_duration_ms: int = 600


DYNAMIC_STYLE_DEFAULTS = DynamicStyleDefinition()

# Deprecated source compatibility aliases.
StyleV1Definition = EditorialStyleDefinition
StyleV2Definition = PolishedStyleDefinition
StyleV3Definition = DynamicStyleDefinition
MAGIC_HOUR_STYLE_V1 = EDITORIAL_STYLE_DEFAULTS
MAGIC_HOUR_STYLE_V2 = POLISHED_STYLE_DEFAULTS
MAGIC_HOUR_STYLE_V3 = DYNAMIC_STYLE_DEFAULTS


def apply_style_profile(style: StyleConfig, profile: StyleProfile | None) -> StyleConfig:
    """Apply declarative family overrides to an already resolved style."""
    if profile is None:
        return style
    multiplier = (
        DYNAMIC_STYLE_DEFAULTS.highlight_scale_multiplier
        if select_caption_style_mode(style) is CaptionStyleMode.DYNAMIC
        else 1.0
    )
    font_profile = resolve_font_profile(profile.font_category)
    overrides = {
        "font_pair": font_profile.as_font_pair(
            highlight_multiplier=multiplier,
        ),
    }
    if profile.white_glow_highlight_alpha is not None:
        overrides["white_glow_highlight_alpha"] = profile.white_glow_highlight_alpha
    return resolve_style_fonts(replace(style, **overrides))


def apply_caption_behavior_defaults(
    style: StyleConfig,
    policy: CaptionBehaviorPolicy | None,
) -> StyleConfig:
    """Apply category defaults only where StyleConfig still requests defaults."""
    if policy is None:
        return style
    if (
        policy.motion_intensity is MotionIntensity.LOW
        and style.caption_enter_enabled is None
    ):
        return replace(style, caption_enter_enabled=False)
    return style


def apply_caption_behavior_to_style(
    style: StyleConfig,
    policy: CaptionBehaviorPolicy | None,
    *,
    editorial_limit_is_manual: bool = False,
) -> StyleConfig:
    """Apply resolved behavior limits without expanding a user's choices."""
    if policy is None or editorial_limit_is_manual:
        return style
    if policy.editorial_allowance is EditorialAllowance.NONE:
        return replace(style, editorial_word_limit=0)
    if policy.editorial_allowance is EditorialAllowance.RARE:
        return replace(style, editorial_word_limit=min(style.editorial_word_limit, 1))
    return style


def apply_caption_behavior_to_plans(
    plans: list[CaptionPlan],
    policy: CaptionBehaviorPolicy | None,
) -> list[CaptionPlan]:
    """Bound generated emphasis and micro-motion on the original scale."""
    if policy is None:
        return plans

    keyword_cap = {
        EmphasisIntensity.NORMAL: 1.06,
        EmphasisIntensity.MODERATE: 1.09,
        EmphasisIntensity.STRONG: float("inf"),
    }[policy.keyword_emphasis]
    active_cap, combined_cap, y_offset_cap = {
        MotionIntensity.LOW: (1.08, 1.10, 0.0),
        MotionIntensity.MODERATE: (1.13, 1.17, 0.03),
        MotionIntensity.HIGH: (float("inf"), float("inf"), float("inf")),
    }[policy.motion_intensity]

    resolved: list[CaptionPlan] = []
    for plan in plans:
        caption_style = plan.style
        y_offset = caption_style.active_y_offset_frac
        if y_offset_cap != float("inf"):
            y_offset = max(-y_offset_cap, min(y_offset_cap, y_offset))
        resolved.append(replace(
            plan,
            style=replace(
                caption_style,
                keyword_scale=min(caption_style.keyword_scale, keyword_cap),
                active_scale=min(caption_style.active_scale, active_cap),
                combined_scale=min(caption_style.combined_scale, combined_cap),
                active_y_offset_frac=y_offset,
            ),
        ))
    return resolved


def resolve_dynamic_style(
    video: VideoInfo,
    base_style: StyleConfig,
    *,
    word_reveal_delay_ms: int | None = None,
    white_glow_enabled: bool | None = None,
    speech_anchored_reveal: bool | None = None,
    perceptual_word_offset_ms: int | None = None,
    caption_enter_enabled: bool | None = None,
    caption_enter_duration_ms: int | None = None,
    caption_enter_scale_start: float | None = None,
    caption_enter_y_offset_ratio: float | None = None,
    word_reveal_duration_ms: int | None = None,
    highlight_reveal_duration_ms: int | None = None,
) -> StyleConfig:
    definition = DYNAMIC_STYLE_DEFAULTS
    ratio = definition.portrait_font_size_ratio if video.height > video.width else definition.font_size_ratio
    size = max(1, round(video.height * ratio))
    if base_style.font_size > 0:
        size = min(size, base_style.font_size)
    def selected(name, override):
        value = override if override is not None else getattr(base_style, name)
        return getattr(definition, name) if value is None else value

    return resolve_style_fonts(replace(
        base_style, style_v3=True, style_v2=False, style_v1=False, font_size=size,
        word_reveal_delay_ms=selected("word_reveal_delay_ms", word_reveal_delay_ms),
        white_glow_enabled=selected("white_glow_enabled", white_glow_enabled),
        white_glow_alpha=definition.white_glow_alpha,
        white_glow_highlight_alpha=definition.white_glow_highlight_alpha,
        white_glow_blur_ratio=definition.white_glow_blur_ratio,
        speech_anchored_reveal=selected("speech_anchored_reveal", speech_anchored_reveal),
        perceptual_word_offset_ms=selected("perceptual_word_offset_ms", perceptual_word_offset_ms),
        caption_enter_enabled=selected("caption_enter_enabled", caption_enter_enabled),
        caption_enter_duration_ms=selected("caption_enter_duration_ms", caption_enter_duration_ms),
        caption_enter_scale_start=selected("caption_enter_scale_start", caption_enter_scale_start),
        caption_enter_y_offset_ratio=selected("caption_enter_y_offset_ratio", caption_enter_y_offset_ratio),
        word_reveal_duration_ms=selected("word_reveal_duration_ms", word_reveal_duration_ms),
        highlight_reveal_duration_ms=selected("highlight_reveal_duration_ms", highlight_reveal_duration_ms),
        opening_fade_duration_ms=selected("opening_fade_duration_ms", None),
        font_pair=base_style.font_pair if base_style.font_pair is not None else definition.font_pair,
        font_color=definition.font_color, highlight_color=definition.font_color,
        highlight_size=0, editorial_word_limit=1, active_scale_delta=0.0,
        primary_tracking_em=definition.primary_tracking_em,
        highlight_tracking_em=definition.highlight_tracking_em,
        outline_width=0, shadow_color="#000000",
        shadow_offset=max(1, round(size * definition.shadow_offset_frac)),
        shadow_blur=round(size * definition.shadow_blur_frac, 2),
        shadow_alpha=definition.shadow_alpha,
    ))


def resolve_polished_style(video: VideoInfo, base_style: StyleConfig) -> StyleConfig:
    """Resolve polished optical sizing and contrast without mutating settings."""
    definition = POLISHED_STYLE_DEFAULTS
    ratio = (definition.portrait_font_size_ratio
             if video.height > video.width else definition.font_size_ratio)
    size = max(1, round(video.height * ratio))
    if base_style.font_size > 0:
        size = min(size, base_style.font_size)
    return resolve_style_fonts(replace(
        base_style, font_size=size, style_v1=False, style_v2=True,
        font_pair=(base_style.font_pair if base_style.font_pair is not None else definition.font_pair),
        font_color=definition.font_color, highlight_color=definition.active_color,
        outline_color=definition.outline_color, shadow_color=definition.shadow_color,
        highlight_size=0, active_scale_delta=definition.active_scale_delta,
        editorial_word_limit=definition.editorial_word_limit,
        outline_width=max(1, min(3, round(size * definition.outline_width_frac))),
        shadow_offset=max(1, min(3, round(size * definition.shadow_offset_frac))),
        shadow_blur=round(size * definition.shadow_blur_frac, 2),
        shadow_alpha=definition.shadow_alpha,
    ))


def resolve_style_config(video: VideoInfo, base_style: StyleConfig) -> StyleConfig:
    """Resolve the active version's declarative values in one place."""

    mode = select_caption_style_mode(base_style)
    if mode is CaptionStyleMode.DYNAMIC:
        return resolve_dynamic_style(video, base_style)
    if mode is CaptionStyleMode.POLISHED:
        return resolve_polished_style(video, base_style)
    if mode is CaptionStyleMode.EDITORIAL:
        return resolve_editorial_style(video, base_style)
    return resolve_style_fonts(base_style)


def resolve_style_fonts(style: StyleConfig) -> StyleConfig:
    """Adapt a pair to font metrics consumed by layout/rendering, preserving legacy inputs.

    The path fields remain compatibility outputs for existing consumers; for
    paired typography the registry, not those fields, is the source of truth.
    """
    mode = select_caption_style_mode(style)
    if mode in {CaptionStyleMode.EDITORIAL, CaptionStyleMode.POLISHED}:
        style = replace(
            style,
            word_reveal_delay_ms=0 if style.word_reveal_delay_ms is None else style.word_reveal_delay_ms,
            white_glow_enabled=False if style.white_glow_enabled is None else style.white_glow_enabled,
            speech_anchored_reveal=False if style.speech_anchored_reveal is None else style.speech_anchored_reveal,
            caption_enter_enabled=False if style.caption_enter_enabled is None else style.caption_enter_enabled,
        )
    pair = style.font_pair
    if pair is None and mode is CaptionStyleMode.DYNAMIC:
        pair = DYNAMIC_STYLE_DEFAULTS.font_pair
    if pair is None and mode is CaptionStyleMode.POLISHED:
        pair = POLISHED_STYLE_DEFAULTS.font_pair
    if pair is None:
        return style
    typography = resolve_font_pair(pair)
    return replace(
        style, font_pair=pair,
        font_path=str(typography.primary_font.path),
        editorial_font_path=str(typography.highlight_font.path),
        normal_scale=typography.primary_scale,
        editorial_scale=typography.highlight_scale * (
            DYNAMIC_STYLE_DEFAULTS.highlight_scale_multiplier
            if mode is CaptionStyleMode.DYNAMIC
            else 1.0
        ),
        primary_baseline_shift_em=(
            typography.pair.primary_baseline_shift_em
            if typography.pair.primary_baseline_shift_em is not None
            else typography.primary_font.baseline_shift_em
        ),
        highlight_baseline_shift_em=(
            typography.pair.highlight_baseline_shift_em
            if typography.pair.highlight_baseline_shift_em is not None
            else typography.highlight_font.baseline_shift_em
        ),
    )


def style_metadata(style: StyleConfig) -> dict:
    """Keep the style payload JSON-safe for both presets and explicit pairs."""
    values = vars(style).copy()
    if isinstance(style.font_pair, FontPair):
        values["font_pair"] = asdict(style.font_pair)
    return values


def get_bundled_font_path(font_name: str) -> Path:
    """Resolve a font in the bundled fonts directory with fallback."""
    candidate = FONTS_DIR / font_name
    if candidate.is_file():
        return candidate
    matches = list(FONTS_DIR.glob(f"**/{font_name}"))
    if matches:
        return matches[0]
    if font_name in ("InstrumentSerif-Italic.ttf", "InstrumentSerif"):
        editorial_fallback = FONTS_DIR / DEFAULT_EDITORIAL_FONT
        if editorial_fallback.is_file():
            return editorial_fallback
    if "akzidenz" in font_name.lower():
        akzidenz_matches = list(FONTS_DIR.glob("**/*[Aa]kzidenz*"))
        if akzidenz_matches:
            return akzidenz_matches[0]
        return FONTS_DIR / "Inter" / "static" / "Inter_24pt-Medium.ttf"
    fallback = FONTS_DIR / DEFAULT_NORMAL_FONT
    if fallback.is_file():
        return fallback
    fallback_matches = list(FONTS_DIR.glob(f"**/{Path(DEFAULT_NORMAL_FONT).name}"))
    if fallback_matches:
        return fallback_matches[0]
    raise FileNotFoundError(
        f"Font {font_name} not found and fallback {DEFAULT_NORMAL_FONT} missing in {FONTS_DIR}"
    )


def resolve_editorial_style(
    video: VideoInfo,
    base_style: StyleConfig,
    *,
    definition: EditorialStyleDefinition = EDITORIAL_STYLE_DEFAULTS,
) -> StyleConfig:
    """Create a resolved editorial StyleConfig with responsive sizing."""
    normal_path = get_bundled_font_path(definition.normal_font_name)
    try:
        editorial_path = get_bundled_font_path(definition.editorial_font_name)
    except FileNotFoundError:
        editorial_path = normal_path

    font_size = base_style.font_size
    if font_size <= 0:
        font_size = max(1, int(video.height * 0.05))

    # Responsive, restrained outline and shadow (editorial rather than cartoon/sticker)
    outline_width = max(2, min(4, int(round(font_size * definition.outline_width_frac))))
    shadow_offset = max(2, min(4, int(round(font_size * definition.shadow_offset_frac))))

    return resolve_style_fonts(StyleConfig(
        font_path=str(normal_path),
        editorial_font_path=str(editorial_path),
        font_size=font_size,
        font_color=definition.font_color,
        highlight_color=definition.active_color,
        outline_color=definition.outline_color,
        outline_width=outline_width,
        shadow_color=definition.shadow_color,
        shadow_offset=shadow_offset,
        shadow_alpha=definition.shadow_alpha,
        uppercase=base_style.uppercase,
        highlight_size=0,
        style_v1=True,
        editorial_scale=definition.editorial_scale,
        active_scale_delta=definition.active_scale_delta,
        editorial_word_limit=definition.editorial_word_limit,
        enable_animation=base_style.enable_animation,
    ))


# Deprecated function aliases retained for external callers and historical tests.
resolve_style_v1_config = resolve_editorial_style
resolve_style_v2_config = resolve_polished_style
resolve_style_v3_config = resolve_dynamic_style



def get_word_font_role(
    plan: CaptionPlan,
    word_index: int,
    style: StyleConfig,
) -> FontRole:
    """Map a semantic caption plan candidate to a visual FontRole."""
    mode = select_caption_style_mode(style)
    if mode is CaptionStyleMode.CLASSIC:
        return FontRole.PRIMARY

    if mode is CaptionStyleMode.DYNAMIC:
        if (
            getattr(plan, "primary_span", ())
            and word_index in plan.primary_span
            and style.editorial_word_limit > 0
        ):
            if style.creative_accent_roles and (
                word_index >= len(plan.semantic_font_roles)
                or plan.semantic_font_roles[word_index] not in style.creative_accent_roles
            ):
                return FontRole.PRIMARY
            return FontRole.HIGHLIGHT
        candidate = plan.v3_hero_index
    elif mode is CaptionStyleMode.POLISHED:
        candidate = plan.confident_emphasis_index
    else:
        candidate = plan.hero_emphasis_index

    if (
        candidate is not None
        and word_index == candidate
        and style.editorial_word_limit > 0
    ):
        if style.creative_accent_roles and (
            word_index >= len(plan.semantic_font_roles)
            or plan.semantic_font_roles[word_index] not in style.creative_accent_roles
        ):
            return FontRole.PRIMARY
        return FontRole.HIGHLIGHT

    return FontRole.PRIMARY
