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

from magic_hour_subtitles.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..typography.typography import FONT_REGISTRY

# Reference values (tscaps templates/milo/style.scss @ 9a34f7e).
SMALL_LINE_HEIGHT = 1.1
ANCHOR_LINE_HEIGHT = .95
ANCHOR_MIN_CHARS = 3
# Anchor size clamp(2em, 27em / chars, 4.5em): about 12em of width at any length.
ANCHOR_WIDTH_EM, ANCHOR_MIN_EM, ANCHOR_MAX_EM = 27., 2., 4.5
SMALL_MIN_EM = .3
# Lobster ships one weight; the reference asks for 600, so Chromium fakes bold
# (Skia): the outline is stroked with a total width of 1/24 of the font size
# at 9px, easing to 1/32 at 36px and above, i.e. half of that on each side.
SYNTHETIC_BOLD_KEYS = ((9., 1 / 24), (36., 1 / 32))
# Small words shrunk below .7em are unreadable at phone size (audited on the
# landscape benchmark windows; revision 3 applies it in portrait too, where
# the reference's .3em floor left top-line words about 1% of the frame tall).
# They keep .7em and wrap into balanced rows within the anchor width instead.
SMALL_READABLE_MIN_EM = .7
# Plain blocks are one row: the reference splits into one line (maxLines 1)
# and its shrink-to-fit segment never wraps it; final geometry approval scales
# a row wider than the safe area. Its .2em column gap is the template's word
# spacing.


def synthetic_bold(size):
    """Per-side fill stroke (px) Chromium adds to fake bold at ``size`` px."""
    (low, low_ratio), (high, high_ratio) = SYNTHETIC_BOLD_KEYS
    t = min(1., max(0., (size - low) / (high - low)))
    return round(size * (low_ratio + t * (high_ratio - low_ratio)) / 2, 2)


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


def compile_anchor_word_treatments(plans, template, *, style, layout, video_info,
                                   composition_scale=1.):
    """Seal per-word roles and rows for every block.

    ``composition_scale`` uniformly scales a whole composition (landscape
    face-side fitting); 1 is the reference size.
    """
    from .balanced_row_treatments import balanced_width_rows
    landscape = video_info.width > video_info.height
    k = composition_scale
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    preset = template.preset
    small_face = str(FONT_REGISTRY[preset.primary_font].path)
    anchor_face = str(FONT_REGISTRY[preset.hero_font].path)
    small_box = line_box(small_face, SMALL_LINE_HEIGHT)
    anchor_box = line_box(anchor_face, ANCHOR_LINE_HEIGHT)
    engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
    def bold(scale):
        return synthetic_bold(style.font_size * scale)

    result = []
    for plan in plans:
        count = len(plan.caption.words)
        plan = replace(plan, prominence_reasons=tuple(r for r in plan.prominence_reasons
                                                      if not r.startswith('anchor-word:')))
        plain = [ResolvedWordStyle(small_face, k, style.font_color, weight_boost=bold(k))] * count
        tokens = engine._resolved_plan_engine(replace(plan, resolved_word_styles=tuple(plain),
                                                      resolved_lines=()))._dynamic_display_tokens(plan)
        texts = [token.text for token in tokens]
        last = max((i for i, text in enumerate(texts) if text), default=count - 1)
        anchor_chars = len(texts[last])
        anchored = sum(1 for text in texts if text) >= 2 and anchor_chars >= ANCHOR_MIN_CHARS
        reasons = []
        if anchored:
            small = small_scale(len(" ".join(text for text in texts if text)), anchor_chars)
            balanced = small < SMALL_READABLE_MIN_EM
            if balanced:
                small, reasons = SMALL_READABLE_MIN_EM, ['anchor-word:min-small']
            small *= k
            roles = tuple(ResolvedWordStyle(anchor_face, anchor_scale(anchor_chars) * k, style.font_color,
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
            small_widths = [widths[i] for i in supporting]
            spans = (balanced_width_rows(small_widths, 0., [True] * len(small_widths), width, len(small_widths))
                     if balanced else flex_rows(small_widths, width))
            rows = [ResolvedCaptionLine(a, b, small_face, small_face, small, small, style.font_color,
                                        style.font_color, 'justify', reveal_at_block_start=True,
                                        line_box_em=small_box)
                    for a, b in spans]
            rows.append(ResolvedCaptionLine(last, count, anchor_face, anchor_face, roles[last].scale,
                                            roles[last].scale, style.font_color, style.font_color,
                                            'center', reveal_at_block_start=True, line_box_em=anchor_box))
            reason = 'anchor-word:resolved'
        else:
            rows = [ResolvedCaptionLine(0, count, small_face, small_face, k, k, style.font_color,
                                        style.font_color, 'center', reveal_at_block_start=True,
                                        line_box_em=small_box)]
            reason = 'anchor-word:plain'
        if k != 1.:
            reasons.append(f'anchor-word:composition-scale:{k:g}')
        from magic_hour_subtitles._4_layout.resolved_caption_fit import minimum_readable_font_size
        floor_scale = minimum_readable_font_size(video_info)/style.font_size
        word_styles = list(styled.resolved_word_styles)
        for j,row in enumerate(rows):
            visible = [i for i in row.indices if tokens[i].text]
            if len(visible)==1 and word_styles[visible[0]].scale < floor_scale:
                i=visible[0]
                word_styles[i]=replace(word_styles[i],scale=floor_scale,weight_boost=bold(floor_scale))
                rows[j]=replace(row,primary_scale=floor_scale,keyword_scale=floor_scale)
                reasons.append('anchor-word:single-line-minimum')
        styled=replace(styled,resolved_word_styles=tuple(word_styles))
        result.append(replace(styled, resolved_lines=tuple(rows), primary_span=(),
                              prominence_reasons=(*plan.prominence_reasons, reason, *reasons)))
    return result


# Landscape face-side composition (Milo revision 2). Whole-composition scales
# tried, largest first, before an epoch keeps the reference reading line.
LANDSCAPE_FACE_SIDE_SCALES = (1., .9, .8)


def entrance_padding(plan, style, breathing):
    """(left, top, right, bottom) px the milo_entrance motion adds to a block.

    Breathing points slide small words 1.5em (their size) left and the last
    word 1.5em (its size) right; ordinary blocks rise .1em from below.
    """
    from math import ceil
    roles = plan.resolved_word_styles
    if not roles:
        return 0, 0, 0, 0
    px = [style.font_size * role.scale for role in roles]
    last = max((i for i, w in enumerate(plan.caption.words) if w.text.strip()), default=len(px) - 1)
    if breathing:
        small = max((px[i] for i in range(len(px)) if i != last), default=0.)
        return ceil(1.5 * small), 0, ceil(1.5 * px[last]), 0
    return 0, 0, 0, ceil(.1 * max(px))


def _breathing_points(plans):
    """Same rule as keyframe sampling: first block, or a 1 s speech gap."""
    from ..motion.keyframe_motion import BREATHING_GAP_S
    result, previous = [], None
    for plan in plans:
        words = plan.caption.words
        result.append(previous is None or (bool(words) and words[0].start - previous >= BREATHING_GAP_S))
        if words:
            previous = words[-1].end
    return result


def _face_side_epochs(placements):
    """Index groups sharing one face-side tracking epoch (reason chain)."""
    groups = []
    for i, p in enumerate(placements):
        if not groups or not (p.change_reason or '').startswith('stable-face-side'):
            groups.append([])
        groups[-1].append(i)
    return groups


def _single_confident_face(analyses, start, end):
    """No active-speaker evidence exists; only one confident face is unambiguous."""
    frames = [f for f in analyses if start <= f.timestamp < end]
    counts = [sum(d.confidence >= .7 for d in f.face_directions) for f in frames]
    return bool(counts) and max(counts) <= 1


# A white difference-blended anchor shows 255 - B, so its contrast against the
# backdrop is |255 - 2B|: mid-grey walls (B ~ 96..159) make it vanish.
DIFFERENCE_POOR_CONTRAST = 64


def anchor_poor_contrast(plan, placement, style, video_info, analyses, start, end):
    """Median fraction of the anchor row whose difference contrast is poor."""
    import numpy as np
    roles = plan.resolved_word_styles
    if not roles or not any(r.blend_mode == 'difference' for r in roles):
        return 0.
    p = placement
    row = min(p.height, round(ANCHOR_LINE_HEIGHT * style.font_size * max(r.scale for r in roles)))
    vw, vh = video_info.width, video_info.height
    fractions = []
    for f in analyses:
        gray = getattr(f, 'gray_map', None)
        if not (start <= f.timestamp < end) or not isinstance(gray, np.ndarray) or not gray.size:
            continue
        mh, mw = gray.shape[:2]
        x1 = max(0, int(p.x * mw / vw))
        x2 = min(mw, max(x1 + 1, round((p.x + p.width) * mw / vw)))
        y1 = max(0, int((p.y + p.height - row) * mh / vh))
        y2 = min(mh, max(y1 + 1, round((p.y + p.height) * mh / vh)))
        crop = gray[y1:y2, x1:x2].astype(np.float32)
        if crop.size:
            fractions.append(float((np.abs(255 - 2 * crop) < DIFFERENCE_POOR_CONTRAST).mean()))
    return float(np.median(fractions)) if fractions else 0.


def plan_anchor_word_face_side(plans, template, *, style, layout, video_info, analyses,
                               occupancy_track, safe_area, reading_line, measure):
    """Landscape: the whole Milo composition beside the speaker, else the reading line.

    Reuses Redline's fixed-composition face-side planner (shot epochs, face
    clearance, occupancy exclusions, motion reservation). An epoch goes beside
    the face only when every block in it fits there - at the reference size or
    a uniformly scaled composition - with exactly one confident face visible;
    otherwise it keeps the revision 1 reading-line placement (``reading_line``
    are those plans, index-aligned).
    """
    from ..placement.placement import PlacementPlanner
    breathing = _breathing_points(plans)
    out_plans, out_placements = list(plans), list(reading_line)
    reasons = ['milo:reading-line'] * len(plans)
    decided = set()
    for k in LANDSCAPE_FACE_SIDE_SCALES:
        scaled = plans if k == 1. else compile_anchor_word_treatments(
            plans, template, style=style, layout=layout, video_info=video_info, composition_scale=k)
        sizes = [measure(p) for p in scaled]
        pads = [entrance_padding(p, style, b) for p, b in zip(scaled, breathing)]
        runs = {}
        # Entrance travel is reserved on the face side only: text right of
        # the face needs room for the small words sliding in from the left,
        # text left of it for the anchor sliding in from the right. Travel
        # toward the frame edge is clipped by the frame, as in the reference.
        for side, keep in (('FACE_RIGHT', (0, 1, 3)), ('FACE_LEFT', (1, 2, 3))):
            directional = [tuple(v if j in keep else 0 for j, v in enumerate(pad)) for pad in pads]

            def motion_padding(width, height, directional=directional):
                # An epoch's largest block reserves the largest motion it covers.
                covered = [pad for size, pad in zip(sizes, directional)
                           if size[0] <= width and size[1] <= height]
                return tuple(max(values) for values in zip(*covered)) if covered else (0, 0, 0, 0)

            planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                                       face_side_only=True, safe_area=safe_area, motion_padding=motion_padding,
                                       font_size=style.font_size)
            runs[side] = planner.plan_fixed_face_side(scaled, analyses, sizes)
        # Each run is valid only for its own side.
        face = [right if right.placement.name == 'FACE_RIGHT' else
                left if left.placement.name == 'FACE_LEFT' else
                right if not right.placement.name.startswith('FACE_') else
                left if not left.placement.name.startswith('FACE_') else
                replace(right, placement=replace(right.placement, name='rejected'))
                for right, left in zip(runs['FACE_RIGHT'], runs['FACE_LEFT'])]
        for group in _face_side_epochs(face):
            if decided & set(group):
                continue
            why = next((('no-reliable-face' if not face[i].person_present else
                         'does-not-fit-beside-face' if not face[i].placement.name.startswith('FACE_') else
                         'degraded' if face[i].degraded else 'multiple-faces')
                        for i in group if not (face[i].placement.name.startswith('FACE_') and not face[i].degraded
                        and _single_confident_face(analyses, face[i].display_start, face[i].display_end))), None)
            if why is None and any(
                    anchor_poor_contrast(scaled[i], face[i].placement, style, video_info, analyses,
                                         face[i].display_start, face[i].display_end)
                    > max(.4, anchor_poor_contrast(plans[i], reading_line[i].placement, style, video_info,
                                                   analyses, face[i].display_start, face[i].display_end) + .15)
                    for i in group):
                # Never trade a readable anchor for face-side placement.
                why = 'anchor-contrast'
            if why is not None:
                for i in group:
                    reasons[i] = f'milo:reading-line:{why}'
                continue
            for i in group:
                out_plans[i], out_placements[i] = scaled[i], face[i]
                reasons[i] = f'milo:face-side:{k:g}'
            decided |= set(group)
    for i, reason in enumerate(reasons):
        out_plans[i] = replace(out_plans[i], prominence_reasons=(*out_plans[i].prominence_reasons, reason))
        out_placements[i] = replace(out_placements[i], caption_plan=out_plans[i])
    return out_plans, out_placements
