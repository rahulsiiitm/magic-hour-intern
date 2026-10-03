"""Text measurement utilities for Layer 4 layout calculations."""

from __future__ import annotations

from typing import TYPE_CHECKING
from PIL import ImageFont
from src.core.models import RenderedWord, StyleConfig

if TYPE_CHECKING:
    from PIL.ImageFont import FreeTypeFont


def measure_text_width(text: str, font: FreeTypeFont | ImageFont.ImageFont) -> int:
    """Measure the pixel width of a string with a given font."""
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]


def measure_text_height(font: FreeTypeFont | ImageFont.ImageFont) -> int:
    """Measure the line height of a given font using standard metrics."""
    bbox = font.getbbox("Ay")
    return bbox[3] - bbox[1]


def measure_text_bounds(text: str, font: FreeTypeFont | ImageFont.ImageFont) -> tuple[int, int]:
    """Return (width, height) for a text string rendered with the specified font."""
    bbox = font.getbbox(text)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return width, height


def calculate_line_height(font: FreeTypeFont | ImageFont.ImageFont, line_gap_multiplier: float = 1.0) -> int:
    """Calculate effective line height including line spacing."""
    base_height = measure_text_height(font)
    return max(1, int(round(base_height * line_gap_multiplier)))


def calculate_shadow_padding(
    offset: tuple[int, int] = (0, 0),
    radius: int = 0,
) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) padding needed to prevent clipping shadows."""
    ox, oy = offset
    pad_left = max(0, radius - ox)
    pad_right = max(0, radius + ox)
    pad_top = max(0, radius - oy)
    pad_bottom = max(0, radius + oy)
    return pad_left, pad_top, pad_right, pad_bottom


def measure_rendered_word_bounds(style: StyleConfig, word: RenderedWord) -> tuple[int, int, int, int]:
    """Actual positioned glyph region, including prefix reveal and weight.

    Supplies neutral final-region evidence; it chooses no readability treatment.
    The complete-word slot center matches the production V3 renderer.
    """
    from math import ceil, floor
    from src._3_creative.typography.typography import measure_word

    run = measure_word(style, word.text, word.font_role, word.scale, word.resolved_font_path)
    x = word.x - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    if word.visible_characters is not None:
        run = measure_word(style, word.text[:word.visible_characters], word.font_role,
                           word.scale, word.resolved_font_path)
    y = word.y + word.y_offset
    weight = max(0, word.resolved_weight_boost)
    return (floor(x + run.bbox[0]) - weight, floor(y + run.bbox[1]) - weight,
            ceil(x + run.bbox[2]) + weight, ceil(y + run.bbox[3]) + weight)
