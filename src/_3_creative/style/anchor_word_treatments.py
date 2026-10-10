"""Small supporting words above one giant anchor word (tscaps Milo grammar).

The anchor is always the block's last word. When the block has at least two
words and the anchor has at least three characters, the anchor gets its own
face, upper case and a size that keeps its width roughly constant; the small
words shrink together to fit its width and are spread across it (CSS
``space-between``). Otherwise the block stays one plain centred row. Sizes
follow the reference CSS formulas; widths and rows are measured with the
production LayoutEngine. Word objects, timing and segmentation never change.
"""
from dataclasses import replace

from PIL import ImageFont

from src.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..typography.typography import FONT_REGISTRY

# Reference values (tscaps templates/milo/style.scss @ 9a34f7e).
SMALL_LINE_HEIGHT = 1.1
ANCHOR_LINE_HEIGHT = .95
ANCHOR_MIN_CHARS = 3
# Anchor size clamp(2em, 27em / chars, 4.5em): about 12em of width at any length.
ANCHOR_WIDTH_EM, ANCHOR_MIN_EM, ANCHOR_MAX_EM = 27., 2., 4.5
SMALL_MIN_EM = .3
# Lobster ships one weight; the reference asks for 600, so Chromium fakes bold
# by stroking outlines about 1/32 of the font size (Skia, sizes >= 36px).
SYNTHETIC_BOLD_EM = 1 / 32
# Plain blocks are one row: the reference splits into one line (maxLines 1)
# and its shrink-to-fit segment never wraps it; final geometry approval scales
# a row wider than the safe area. Its .2em column gap is the template's word
# spacing.


def anchor_scale(chars):
    return min(ANCHOR_MAX_EM, max(ANCHOR_MIN_EM, ANCHOR_WIDTH_EM / max(chars, 1)))


def small_scale(segment_chars, anchor_chars):
    """Uniform small-word size: the anchor's estimated width over the small text."""
    estimate = min(ANCHOR_MAX_EM * anchor_chars, max(ANCHOR_MIN_EM * anchor_chars, ANCHOR_WIDTH_EM))
    return min(1., max(SMALL_MIN_EM, estimate / max(segment_chars - anchor_chars, 1)))


def line_box(font_path, line_height):
    """CSS line box (ascent, descent) in em: font metrics plus half-leading."""
    ascent, descent = ImageFont.truetype(font_path, 1000).getmetrics()
    ascent, descent = ascent / 1000, descent / 1000
    half_leading = (line_height - ascent - descent) / 2
    return ascent + half_leading, descent + half_leading


def flex_rows(widths, max_width, gap=0.):
    """Greedy flex-wrap rows of item ``widths`` (index pairs)."""
    rows, start, used = [], 0, 0.
    for i, width in enumerate(widths):
        if i > start and used + gap + width > max_width:
            rows.append((start, i))
            start, used = i, width
        else:
            used += (gap if i > start else 0.) + width
    if widths:
        rows.append((start, len(widths)))
    return rows


def compile_anchor_word_treatments(plans, template, *, style, layout, video_info):
    """Seal per-word roles and rows for every block."""
    from src._4_layout.layout import LayoutEngine
    preset = template.preset
    small_face = str(FONT_REGISTRY[preset.primary_font].path)
    anchor_face = str(FONT_REGISTRY[preset.hero_font].path)
    small_box = line_box(small_face, SMALL_LINE_HEIGHT)
    anchor_box = line_box(anchor_face, ANCHOR_LINE_HEIGHT)
    engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
    def bold(scale):
        return max(0, round(style.font_size * scale * SYNTHETIC_BOLD_EM))

    result = []
    for plan in plans:
        count = len(plan.caption.words)
        plain = [ResolvedWordStyle(small_face, 1., style.font_color, weight_boost=bold(1.))] * count
        tokens = engine._resolved_plan_engine(replace(plan, resolved_word_styles=tuple(plain),
                                                      resolved_lines=()))._dynamic_display_tokens(plan)
        texts = [token.text for token in tokens]
        last = max((i for i, text in enumerate(texts) if text), default=count - 1)
        anchor_chars = len(texts[last])
        anchored = sum(1 for text in texts if text) >= 2 and anchor_chars >= ANCHOR_MIN_CHARS
        if anchored:
            small = small_scale(len(" ".join(text for text in texts if text)), anchor_chars)
            roles = tuple(ResolvedWordStyle(anchor_face, anchor_scale(anchor_chars), style.font_color,
                                            uppercase=True, blend_mode="difference")
                          if i == last else ResolvedWordStyle(small_face, small, style.font_color,
                                                               weight_boost=bold(small))
                          for i in range(count))
        else:
            roles = tuple(plain)
        styled = replace(plan, resolved_word_styles=roles, resolved_lines=())
        measuring = engine._resolved_plan_engine(styled)
        tokens = measuring._dynamic_display_tokens(styled)
        widths = [measuring._dynamic_slot_width(token.text, styled, i) for i, token in enumerate(tokens)]
        if anchored:
            # Line width is the widest nowrap item (the anchor in practice);
            # small words wrap within it with no column gap.
            supporting = list(range(last))
            width = max(widths[i] for i in (*supporting, last))
            rows = [ResolvedCaptionLine(a, b, small_face, small_face, small, small, style.font_color,
                                        style.font_color, 'justify', reveal_at_block_start=True,
                                        line_box_em=small_box)
                    for a, b in flex_rows([widths[i] for i in supporting], width)]
            rows.append(ResolvedCaptionLine(last, count, anchor_face, anchor_face, roles[last].scale,
                                            roles[last].scale, style.font_color, style.font_color,
                                            'center', reveal_at_block_start=True, line_box_em=anchor_box))
            reason = 'anchor-word:resolved'
        else:
            rows = [ResolvedCaptionLine(0, count, small_face, small_face, 1., 1., style.font_color,
                                        style.font_color, 'center', reveal_at_block_start=True,
                                        line_box_em=small_box)]
            reason = 'anchor-word:plain'
        result.append(replace(styled, resolved_lines=tuple(rows), primary_span=(),
                              prominence_reasons=(*plan.prominence_reasons, reason)))
    return result

