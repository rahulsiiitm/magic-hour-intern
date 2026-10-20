"""Small supporting words around one giant anchor word (tscaps Milo grammar).

The anchor is the block's most meaningful word (the shared content ranking,
``rank_content_keywords``), not the reference's positional last word, which
put fillers such as "that" or "the" in giant type. Support words before it
sit above, words after it below, so reading order is kept. A block without a
content word of at least three characters stays one plain centred row. The
anchor gets its own face, upper case and a size that keeps its width roughly
constant and the reference's difference blend (the video shows through it).
Where the inverted picture would not read, the readability pass draws that
anchor solid white instead. Sizes follow the
reference CSS formulas; widths and rows are measured with the production
LayoutEngine. Word objects, timing and segmentation never change.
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
# Revision 4 keeps support at its authored phone-readable size. Wider runs
# wrap above the anchor instead of shrinking or spreading into airy gaps.
SMALL_READABLE_MIN_EM = 1.
# A block without an anchor (filler only) is one row of Lobster at this size,
# so it does not read as stray small print between giant anchors.
PLAIN_BLOCK_EM = 1.5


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


# Conjunctions, relatives and pronoun contractions the shared filler list does
# not cover; a giant "WHETHER" or "YOU'RE" reads as noise. Milo-local so final
# templates keep their picks.
ANCHOR_EXCLUDED_WORDS = frozenset({"whether", "while", "unless", "though", "whose", "whom",
                                   "whatever", "whenever", "wherever", "whichever",
                                   "you're", "you've", "you'll", "you'd", "we've", "we'll", "we'd",
                                   "i've", "i'll", "they've", "they'll", "he's", "she's", "he'd",
                                   "she'd", "what's", "who's", "let's"})


def anchor_index(plan, texts):
    """The block's most meaningful visible word of at least three characters, or None.

    A speech-selected primary word wins when it is a content word; otherwise
    the shared lexical content ranking decides. Filler-only blocks have none.
    """
    from ..planning.caption_analysis import normalize_word, rank_content_keywords
    ranked = [i for i in rank_content_keywords(plan.caption)
              if i < len(texts) and len(texts[i]) >= ANCHOR_MIN_CHARS
              and normalize_word(plan.caption.words[i].text).replace("’", "'") not in ANCHOR_EXCLUDED_WORDS]
    primary = [i for i in plan.primary_span if i in ranked]
    return primary[0] if primary else (ranked[0] if ranked else None)


def compile_anchor_word_treatments(plans, template, *, style, layout, video_info,
                                   anchor_factor=1.):
    """Seal per-word roles and rows for every block.

    ``anchor_factor`` shrinks only the anchor word (landscape face-side
    fitting), never below ``ANCHOR_MIN_SUPPORT_RATIO`` x its support; the
    support words always keep their authored phone-readable size.
    """
    from .balanced_row_treatments import balanced_width_rows
    landscape = video_info.width > video_info.height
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
        plain = [ResolvedWordStyle(small_face, 1., style.font_color, weight_boost=bold(1.))] * count
        tokens = engine._resolved_plan_engine(replace(plan, resolved_word_styles=tuple(plain),
                                                      resolved_lines=()))._dynamic_display_tokens(plan)
        texts = [token.text for token in tokens]
        anchor_at = anchor_index(plan, texts)
        anchor_chars = len(texts[anchor_at]) if anchor_at is not None else 0
        anchored = anchor_at is not None and sum(1 for text in texts if text) >= 2
        reasons = []
        if anchored:
            small = small_scale(len(" ".join(text for text in texts if text)), anchor_chars)
            balanced = small < SMALL_READABLE_MIN_EM
            if balanced:
                small, reasons = SMALL_READABLE_MIN_EM, ['anchor-word:min-small']
            big = max(anchor_scale(anchor_chars) * anchor_factor,
                      min(anchor_scale(anchor_chars), ANCHOR_MIN_SUPPORT_RATIO * small))
            # The anchor keeps the reference's difference blend; the local
            # readability pass turns it solid white only where the inverted
            # picture would not read (readability.resolve_difference_blend_readability).
            roles = tuple(ResolvedWordStyle(anchor_face, big, style.font_color,
                                            uppercase=True, blend_mode="difference")
                          if i == anchor_at else ResolvedWordStyle(small_face, small, style.font_color,
                                                               weight_boost=bold(small))
                          for i in range(count))
        else:
            roles = tuple(ResolvedWordStyle(small_face, PLAIN_BLOCK_EM, style.font_color,
                                            weight_boost=bold(PLAIN_BLOCK_EM)) for _ in range(count))
        styled = replace(plan, resolved_word_styles=roles, resolved_lines=())
        measuring = engine._resolved_plan_engine(styled)
        tokens = measuring._dynamic_display_tokens(styled)
        widths = [measuring._dynamic_slot_width(token.text, styled, i) for i, token in enumerate(tokens)]
        if anchored:
            # Resolve the anchor's existing canvas fit before composing support.
            # Otherwise final containment shrinks both rows together, undoing
            # the readable support floor. The visible anchor retains the same
            # canvas-width footprint; only support grows and reflows beneath it.
            from ..typography.typography import shadow_padding
            available = max(1., engine.area_width - 2 * shadow_padding(style))
            if widths[anchor_at] > available:
                anchor = replace(roles[anchor_at], scale=roles[anchor_at].scale * available / widths[anchor_at] * .98)
                roles = tuple(anchor if i == anchor_at else role for i, role in enumerate(roles))
                styled = replace(styled, resolved_word_styles=roles)
                measuring = engine._resolved_plan_engine(styled)
                widths = [measuring._dynamic_slot_width(token.text, styled, i) for i, token in enumerate(tokens)]
                reasons.append('anchor-word:canvas-fit')
            # Support wraps with natural word gaps within the anchor width:
            # words before the anchor above it, words after it below.
            width = max(widths)
            gap = style.font_size * small * .217 * .9 * template.composition.word_spacing_multiplier

            def support_rows(start, stop):
                small_widths = widths[start:stop]
                if not small_widths:
                    return []
                spans = (balanced_width_rows(small_widths, gap, [True] * len(small_widths), width,
                                             len(small_widths))
                         if balanced else flex_rows(small_widths, width, gap))
                return [ResolvedCaptionLine(start + a, start + b, small_face, small_face, small, small,
                                            style.font_color, style.font_color, 'center',
                                            reveal_at_block_start=True, line_box_em=small_box)
                        for a, b in spans]

            # Trailing tokens with no visible text stay on the anchor row.
            anchor_end = count if not any(texts[anchor_at + 1:]) else anchor_at + 1
            rows = [*support_rows(0, anchor_at),
                    ResolvedCaptionLine(anchor_at, anchor_end, anchor_face, anchor_face,
                                        roles[anchor_at].scale, roles[anchor_at].scale,
                                        style.font_color, style.font_color, 'center',
                                        reveal_at_block_start=True, line_box_em=anchor_box),
                    *support_rows(anchor_end, count)]
            reason = 'anchor-word:resolved'
        else:
            from ..typography.typography import shadow_padding
            available = max(1., engine.area_width - 2 * shadow_padding(style))
            gap = style.font_size * PLAIN_BLOCK_EM * .217 * .9 * template.composition.word_spacing_multiplier
            line = sum(widths) + gap * max(0, sum(1 for t in texts if t) - 1)
            plain_scale = PLAIN_BLOCK_EM * min(1., available / max(1., line) * .98)
            if plain_scale < PLAIN_BLOCK_EM:
                roles = tuple(replace(r, scale=plain_scale, weight_boost=bold(plain_scale)) for r in roles)
                styled = replace(styled, resolved_word_styles=roles)
            rows = [ResolvedCaptionLine(0, count, small_face, small_face, roles[0].scale, roles[0].scale,
                                        style.font_color, style.font_color,
                                        'center', reveal_at_block_start=True,
                                        line_box_em=small_box)]
            reason = 'anchor-word:plain'
        if anchor_factor != 1.:
            reasons.append(f'anchor-word:anchor-scale:{anchor_factor:g}')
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


# Face-side fitting shrinks only the anchor, largest first; support keeps its
# authored size. The anchor never drops below twice the support.
LANDSCAPE_FACE_SIDE_SCALES = (1., .85, .72, .6)
ANCHOR_MIN_SUPPORT_RATIO = 2.


def entrance_padding(plan, style, breathing):
    """The opacity-only entrance adds no travel or scale footprint."""
    return 0, 0, 0, 0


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


def plan_anchor_word_face_side(plans, template, *, style, layout, video_info, analyses,
                               occupancy_track, safe_area, reading_line, measure):
    """Landscape: the whole Milo composition beside the speaker, else the reading line.

    Reuses Redline's fixed-composition face-side planner (shot epochs, face
    clearance, occupancy exclusions, motion reservation). An epoch goes beside
    the face only when every block in it fits there - support at its authored
    size, the anchor at most shrunk to ``LANDSCAPE_FACE_SIDE_SCALES`` - with
    exactly one confident face visible; otherwise it keeps the reading-line
    placement (``reading_line``, index-aligned).
    """
    from ..placement.placement import PlacementPlanner
    breathing = _breathing_points(plans)
    out_plans, out_placements = list(plans), list(reading_line)
    reasons = ['milo:reading-line'] * len(plans)
    decided = set()
    for k in LANDSCAPE_FACE_SIDE_SCALES:
        scaled = plans if k == 1. else compile_anchor_word_treatments(
            plans, template, style=style, layout=layout, video_info=video_info, anchor_factor=k)
        sizes = [measure(p) for p in scaled]
        pads = [entrance_padding(p, style, b) for p, b in zip(scaled, breathing)]
        runs = {}
        # Both side candidates share the opacity-only motion footprint.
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
