"""Measured balanced-width rows for single-face templates (tscaps-style grammar).

Each block keeps one font face and color. A selected emphasis word only grows
by the preset's relative scale. Rows follow the reference algorithm: the
greedy row count at the width budget (capped at the template's row limit),
then each split placed where the cumulative measured width is closest to an
equal share. Word objects, timing and block segmentation never change.
"""
from dataclasses import replace

from src.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..typography.typography import FONT_REGISTRY


def balanced_width_rows(widths, space, spaces_before, max_width, max_rows):
    """Row boundaries for measured word ``widths`` within ``max_width``.

    ``spaces_before[i]`` is False when token ``i`` attaches to the previous one
    and may not start a row. Returns a tuple of (start, end) index pairs.
    """
    n = len(widths)
    if n == 0:
        return ()

    def width(a, b):  # tokens a..b-1 on one row
        return sum(widths[a:b]) + space * sum(1 for i in range(a + 1, b) if spaces_before[i])

    needed, start = 1, 0
    for i in range(1, n):
        if spaces_before[i] and width(start, i + 1) > max_width:
            needed, start = needed + 1, i
    rows, start = [], 0
    for left in range(min(needed, max_rows), 1, -1):
        target = width(start, n) / left
        cuts = [k for k in range(start + 1, n) if spaces_before[k]]
        if not cuts:
            break
        cut = min(cuts, key=lambda k: (abs(width(start, k) - target), k))
        rows.append((start, cut))
        start = cut
    rows.append((start, n))
    return tuple(rows)


def compile_balanced_row_treatments(plans, template, *, style, layout, video_info):
    """Seal per-word roles and balanced rows for every block."""
    from src._4_layout.layout import LayoutEngine
    preset = template.preset
    face = str(FONT_REGISTRY[preset.primary_font].path)
    engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
    max_width = template.balanced_row_width_ratio * video_info.width
    result = []
    for plan in plans:
        key = plan.primary_span[0] if plan.primary_span else None
        roles = tuple(ResolvedWordStyle(face, preset.hero_scale if i == key else 1., preset.hero_color
                                        if i == key else style.font_color)
                      for i in range(len(plan.caption.words)))
        styled = replace(plan, resolved_word_styles=roles, resolved_lines=())
        measuring = engine._resolved_plan_engine(styled)
        tokens = measuring._dynamic_display_tokens(styled)
        # Reference words are inline blocks carrying half the word gap on each
        # side (scaled with the word), so a row's width includes its outer
        # margins and a lifted word claims a wider gap.
        widths = [measuring._dynamic_line_width([(i, plan.caption.words[i])], styled, tokens)
                  + (measuring.space_width * roles[i].scale if tokens[i].text else 0.)
                  for i in range(len(tokens))]
        rows = balanced_width_rows(widths, 0., [t.space_before for t in tokens],
                                   max_width, layout.max_lines)
        lines = tuple(ResolvedCaptionLine(a, b, face, face, 1., preset.hero_scale,
                                          style.font_color, preset.hero_color, 'center')
                      for a, b in rows)
        result.append(replace(styled, resolved_lines=lines,
                              prominence_reasons=(*plan.prominence_reasons, 'balanced-rows:resolved')))
    return result
