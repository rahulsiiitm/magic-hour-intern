"""Typography and visual style configuration for Magic Hour Subtitles.

Keeps visual styling decisions (fonts, colors, scales, animations, strokes)
separate from transcript and semantic analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .models import CaptionPlan, FontRole, StyleConfig, VideoInfo


FONTS_DIR = Path(__file__).resolve().parent / "fonts"
DEFAULT_NORMAL_FONT = "Montserrat-ExtraBold.ttf"
DEFAULT_EDITORIAL_FONT = "InstrumentSerif-Italic.ttf"


@dataclass(frozen=True)
class StyleV1Definition:
    """Centralized parameters for MAGIC_HOUR_STYLE_V1."""

    normal_font_name: str = DEFAULT_NORMAL_FONT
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


MAGIC_HOUR_STYLE_V1 = StyleV1Definition()


def get_bundled_font_path(font_name: str) -> Path:
    """Resolve a font in the bundled fonts directory with fallback."""
    candidate = FONTS_DIR / font_name
    if candidate.is_file():
        return candidate
    fallback = FONTS_DIR / DEFAULT_NORMAL_FONT
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Font {font_name} not found and fallback {DEFAULT_NORMAL_FONT} missing in {FONTS_DIR}"
    )


def resolve_style_v1_config(
    video: VideoInfo,
    base_style: StyleConfig,
    *,
    definition: StyleV1Definition = MAGIC_HOUR_STYLE_V1,
) -> StyleConfig:
    """Create a resolved StyleConfig for MAGIC_HOUR_STYLE_V1 with responsive sizing."""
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

    return StyleConfig(
        font_path=str(normal_path),
        editorial_font_path=str(editorial_path),
        font_size=font_size,
        font_color=definition.font_color,
        highlight_color=definition.active_color,
        outline_color=definition.outline_color,
        outline_width=outline_width,
        shadow_color=definition.shadow_color,
        shadow_offset=shadow_offset,
        uppercase=base_style.uppercase,
        highlight_size=0,
        style_v1=True,
        editorial_scale=definition.editorial_scale,
        active_scale_delta=definition.active_scale_delta,
        editorial_word_limit=definition.editorial_word_limit,
        enable_animation=base_style.enable_animation,
    )


def get_word_font_role(
    plan: CaptionPlan,
    word_index: int,
    style: StyleConfig,
) -> FontRole:
    """Map a semantic caption plan candidate to a visual FontRole."""
    if not style.style_v1:
        return FontRole.NORMAL

    if (
        plan.hero_emphasis_index is not None
        and word_index == plan.hero_emphasis_index
        and style.editorial_word_limit > 0
    ):
        return FontRole.EDITORIAL

    return FontRole.NORMAL
