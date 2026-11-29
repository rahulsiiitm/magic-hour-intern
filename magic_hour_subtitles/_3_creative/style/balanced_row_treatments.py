"""Measured balanced-width rows for single-face templates (tscaps-style grammar).

Each block keeps one font face and color. A selected emphasis word only grows
by the preset's relative scale. Rows follow the reference algorithm: the
greedy row count at the width budget (capped at the template's row limit),
then each split placed where the cumulative measured width is closest to an
equal share. Word objects, timing and block segmentation never change.
"""
from dataclasses import replace

from magic_hour_subtitles.core.models import ResolvedCaptionLine, ResolvedWordStyle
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


def has_lone_word_row(rows, token_count, alone_ok):
    """True when a block of three or more tokens puts one word alone on a row.

    Indices in ``alone_ok`` (the accent word) may stand alone.
    """
    return token_count >= 3 and any(b - a < 2 and a not in alone_ok for a, b in rows)


def best_valid_split(cuts, token_count, max_rows, valid, row_width):
    """The split passing ``valid`` with the fewest rows, then the narrowest widest row.

    ``cuts`` are the token indices that may start a row. Returns None when no
    split of two to ``max_rows`` rows passes.
    """
    from itertools import combinations
    splits = [tuple(zip((0, *c), (*c, token_count))) for n in range(1, max_rows)
              for c in combinations(cuts, n)]
    return min((r for r in splits if valid(r)),
               key=lambda r: (len(r), max(row_width(a, b) for a, b in r)), default=None)


def _without_lone_words(rows, widths, spaces_before, max_width, max_rows, accent):
    """``rows``, or the closest split with no lone body word.

    A split may be as wide as ``max_width`` or as the block's widest balanced
    row, whichever is wider, so the block never grows. The accent word may
    stand alone. When no such split fits, the balanced rows are kept.
    """
    alone_ok = {accent} if accent is not None else set()
    if not has_lone_word_row(rows, len(widths), alone_ok):
        return rows

    def width(a, b):
        return sum(widths[a:b])
    limit = max(max_width, *(width(a, b) for a, b in rows))

    def valid(split):
        return (all(width(a, b) <= limit for a, b in split)
                and not has_lone_word_row(split, len(widths), alone_ok))
    cuts = [k for k in range(1, len(widths)) if spaces_before[k]]
    return best_valid_split(cuts, len(widths), max_rows, valid, width) or rows


def _measured_tokens(measuring, plan, roles):
    """Measured token widths (with the reference's inline-block margins)."""
    tokens = measuring._dynamic_display_tokens(plan)
    # Reference words are inline blocks carrying half the word gap on each
    # side (scaled with the word), so a row's width includes its outer
    # margins and a lifted word claims a wider gap.
    widths = [measuring._dynamic_line_width([(i, plan.caption.words[i])], plan, tokens)
              + (measuring.space_width * roles[i].scale if tokens[i].text else 0.)
              for i in range(len(tokens))]
    return tokens, widths


def _row_lines(rows, face, preset, style):
    return tuple(ResolvedCaptionLine(a, b, face, face, 1., preset.hero_scale,
                                     style.font_color, preset.hero_color, 'center')
                 for a, b in rows)


def compile_balanced_row_treatments(plans, template, *, style, layout, video_info):
    """Seal per-word roles and balanced rows for every block."""
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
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
        tokens, widths = _measured_tokens(engine._resolved_plan_engine(styled), styled, roles)
        spaces = [t.space_before for t in tokens]
        rows = balanced_width_rows(widths, 0., spaces, max_width, layout.max_lines)
        if template.avoid_lone_word_rows:
            rows = _without_lone_words(rows, widths, spaces, max_width, layout.max_lines, key)
        result.append(replace(styled, resolved_lines=_row_lines(rows, face, preset, style),
                              prominence_reasons=(*plan.prominence_reasons, 'balanced-rows:resolved')))
    return result


# Narrower budgets tried after the measured face-side pocket itself, as
# fractions of frame width; only those narrower than the pocket are tried.
FACE_SIDE_ROW_WIDTH_RATIOS = (.45, .42, .38)


def _rewrap(plan, engine, budget, max_rows, face, preset, style):
    """The same balanced split at a narrower budget, or None if unreadable.

    Rejects rows wider than the budget (a single long word) and orphan
    rows: in a block of three or more words every row keeps two words.
    """
    roles = plan.resolved_word_styles
    unwrapped = replace(plan, resolved_lines=())
    tokens, widths = _measured_tokens(engine._resolved_plan_engine(unwrapped), unwrapped, roles)
    spaces = [t.space_before for t in tokens]
    rows = balanced_width_rows(widths, 0., spaces, budget, max_rows)
    words = sum(1 for t in tokens if t.text)
    for a, b in rows:
        if sum(widths[a:b]) > budget:
            return None
        if words >= 3 and sum(1 for t in tokens[a:b] if t.text) < 2:
            return None
    return replace(plan, resolved_lines=_row_lines(rows, face, preset, style))


def fit_face_side_rows(plans, planner, analyses, template, engine, *, style, layout, video_info):
    """Re-wrap each Sara block inside its held shot's face envelope.

    Use the planner's measured side pockets and fit test. A failing block keeps
    its authored rows and the shared safe fallback without displacing fitting
    neighbours. Font, roles, glow and timing never change. Each block records
    its measured decision in a ``sara-face-side:`` reason.
    """
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from ..typography.typography import shadow_padding
    preset = template.preset
    face = str(FONT_REGISTRY[preset.primary_font].path)
    rows_engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
    effect = 2 * shadow_padding(style)
    result = list(plans)
    epochs = planner.fixed_face_side_epochs(plans, analyses)
    # A fixed shot hold decides side and rows once for the whole shot.
    blocks = epochs if planner.shot_hold == 'fixed' else (
        ([i], [context]) for indices, contexts in epochs for i, context in zip(indices, contexts))
    for indices, group in blocks:
        original = {i: engine.measure_dynamic_caption(plans[i]) for i in indices}
        maximum = lambda sizes: (max(w for w, _ in sizes.values()), max(h for _, h in sizes.values()))
        reliable = all(c['face_reliable'] and c['side'] for c in group)
        ambiguous = any(c['speaker_ambiguous'] for c in group)
        chosen, sizes, side, pocket = None, original, '-', 0
        decision = 'no-reliable-face' if not reliable else 'ambiguous-speaker' if ambiguous else 'no-readable-wrap-fits'
        # Facing side first, then the pocket behind the held face.
        for which in (('facing', 'opposite') if reliable and not ambiguous else ()):
            sided = planner.face_side_group(group, which)
            if sided is None:
                continue
            pocket = int(sided[0]['width'])
            if planner.fixed_face_side_fits(group, maximum(original), which):
                chosen, side, decision = {i: plans[i] for i in indices}, sided[0]['side'], f'authored-rows:{which}'
                break
            widths = [pocket] + [r * video_info.width for r in FACE_SIDE_ROW_WIDTH_RATIOS
                                 if r * video_info.width < pocket]
            for width in widths:
                budget = width - effect
                wrapped = {i: _rewrap(plans[i], rows_engine, budget, layout.max_lines, face, preset, style)
                           for i in indices} if budget > 0 else {}
                if not wrapped or any(p is None for p in wrapped.values()):
                    continue
                measured = {i: engine.measure_dynamic_caption(p) for i, p in wrapped.items()}
                if planner.fixed_face_side_fits(group, maximum(measured), which):
                    chosen, sizes, side = wrapped, measured, sided[0]['side']
                    decision = f'wrapped@{round(width / video_info.width, 3)}w:{which}'
                    break
            if chosen:
                break
        evidence = next((c['speaker_evidence'] for c in group if c['speaker_evidence']), '-')
        for i in indices:
            plan = chosen[i] if chosen else plans[i]
            (ow, oh), (nw, nh) = original[i], sizes[i]
            note = (f"sara-face-side:{decision};face={'reliable' if reliable else 'unreliable'};"
                    f"speaker={evidence};side={side};pocket={pocket};"
                    f"rows={len(plans[i].resolved_lines)}->{len(plan.resolved_lines)};"
                    f"box={ow}x{oh}->{nw}x{nh}")
            result[i] = replace(plan, prominence_reasons=(*plan.prominence_reasons, note))
    return result
