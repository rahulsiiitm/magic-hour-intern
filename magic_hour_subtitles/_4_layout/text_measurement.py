"""Rendered glyph-region measurement for Layer 4 readability and containment."""

from __future__ import annotations

from magic_hour_subtitles.core.models import RenderedWord, StyleConfig


def measure_rendered_word_bounds(style: StyleConfig, word: RenderedWord) -> tuple[int, int, int, int]:
    """Actual positioned glyph region, including prefix reveal and weight.

    Supplies neutral final-region evidence; it chooses no readability treatment.
    The complete-word slot center matches the production dynamic renderer.
    """
    from math import ceil, floor
    from magic_hour_subtitles._3_creative.typography.typography import measure_word

    run = measure_word(style, word.text, word.font_role, word.scale, word.resolved_font_path)
    x = word.x - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    if word.visible_characters is not None:
        run = measure_word(style, word.text[:word.visible_characters], word.font_role,
                           word.scale, word.resolved_font_path)
    y = word.y + word.y_offset
    weight = max(0, ceil(word.resolved_weight_boost))
    return (floor(x + run.bbox[0]) - weight, floor(y + run.bbox[1]) - weight,
            ceil(x + run.bbox[2]) + weight, ceil(y + run.bbox[3]) + weight)


def measure_rendered_state_bounds(style: StyleConfig, state):
    """Unclipped glyph/effect bounds of one state, or None when it is empty.

    Shared by final geometry approval and diagnostics. Decoration lines keep
    their own thickness; glyphs include font, weight, scale, offset and the
    renderer's shadow/outline/backplate support padding.
    """
    from magic_hour_subtitles._3_creative.typography.typography import shadow_padding
    effective = state.visual_style or style
    support = max(shadow_padding(effective),
                  round(effective.font_size * effective.backplate_padding_ratio)
                  if effective.backplate_enabled else 0,
                  effective.outline_width)
    bounds = [(line.x1, line.y-line.thickness/2, line.x2, line.y+line.thickness/2)
              for line in state.decoration_lines]
    for word in state.rendered_words:
        b = measure_rendered_word_bounds(effective, word)
        if effective.cutout_letters is not None:
            # Ransom-note scraps reach beyond the glyphs (CutoutLetters.bounds_em).
            dx, dy = (effective.font_size * word.scale * m for m in effective.cutout_letters.bounds_em)
            b = (b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy)
        bounds.append((b[0]-support, b[1]-support, b[2]+support, b[3]+support))
    return ((min(b[0] for b in bounds), min(b[1] for b in bounds),
             max(b[2] for b in bounds), max(b[3] for b in bounds)) if bounds else None)
