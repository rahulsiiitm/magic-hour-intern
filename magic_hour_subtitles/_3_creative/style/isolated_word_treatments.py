"""Small left-aligned lines around one isolated big word (tscaps Ezra grammar).

The isolated word is the latest meaningful word (never the first; the shared
content ranking without filler such as "that" or "than") with at least four
letters that stays on screen at least 0.8 s - from its onset to the block's
display end, gap-free hold included - or, when none does, 0.6 s. It stands
alone on the second line in the big face, sized from its own measured width to
span 86% of the frame width within 1.2-2.1 em; the words before it form the
first line and the words after it a third line, which ends where the big word
ends when it is narrower. Without a qualifying word the block is one line.
Small lines wrap within 88% of the frame width (and before the widest platform
right inset in portrait). Every row is left-aligned on
the segment's left edge, with each word's .08em inline-block margin as an
indent. Word objects, timing and segmentation never change.
"""
import re
from dataclasses import replace

from PIL import ImageFont

from magic_hour_subtitles.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..typography.typography import FONT_REGISTRY
from magic_hour_subtitles.core.caption_rows import flex_rows
from ..typography.typography import line_box

# Reference values (tscaps templates/ezra template.json and style.scss @ 9a34f7e).
TEXT_COLOR = "#FFFFFF"
MIN_LETTERS = 4
MIN_SECONDS_ON_SCREEN, FALLBACK_MIN_SECONDS_ON_SCREEN = .8, .6
WORD_MARGIN_EM = .08          # Each side of every inline-block word.
LINE_SPACING_EM = .1          # Margin above and below the big line.
SMALL_LINE_HEIGHT = 1.1
# Big word: clamp(1.2em, .86 x 100cqw / line width em, 2.1em).
BIG_MIN_EM, BIG_MAX_EM, BIG_FRAME_FRACTION = 1.2, 2.1, .86
SEGMENT_MAX_WIDTH = .88       # max-width: 88cqw; small lines wrap inside it.
SEGMENT_LEFT = .06            # horizontalOffset: the segment's left edge.
_LETTER = re.compile(r"[^\W_]")


def isolated_word_index(texts, starts, leaves_screen_at, eligible=None):
    """Index of the word lifted onto its own line, or None (one line).

    Plain float comparison, as the reference: a word shown exactly 0.8 s by
    the clock can fall a rounding error short and not qualify.
    """
    for minimum in (MIN_SECONDS_ON_SCREEN, FALLBACK_MIN_SECONDS_ON_SCREEN):
        for i in range(len(texts) - 1, 0, -1):
            if (len(_LETTER.findall(texts[i])) >= MIN_LETTERS
                    and (eligible is None or i in eligible)
                    and leaves_screen_at - starts[i] >= minimum):
                return i
    return None


def meaningful_indices(plan):
    """Content words of the block (shared ranking plus the anchor-word exclusions)."""
    from ..planning.caption_analysis import normalize_word, rank_content_keywords
    from ..planning.caption_analysis import ANCHOR_EXCLUDED_WORDS
    return {i for i in rank_content_keywords(plan.caption)
            if normalize_word(plan.caption.words[i].text).replace("’", "'") not in ANCHOR_EXCLUDED_WORDS}


def cap_height_em(font_path):
    """Cap height in em (text-box-trim: cap)."""
    return -ImageFont.truetype(font_path, 1000).getbbox("H", anchor="ls")[1] / 1000


def ink_descent_em(font, text):
    """Depth of ``text``'s ink below the baseline in em (``font`` at size 1000)."""
    return max(0., font.getbbox(text, anchor="ls")[3] / 1000)


def compile_isolated_word_treatments(plans, template, *, style, layout, video_info, wrap_ratio=None):
    """Seal per-word roles and left-aligned rows for every (held) block.

    ``wrap_ratio`` narrows the small lines' wrap width (fraction of frame
    width) for landscape face-side pockets; sizes never change.
    """
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    preset = template.preset
    small_face = str(FONT_REGISTRY[preset.primary_font].path)
    big_face = str(FONT_REGISTRY[preset.hero_font].path)
    small_box = line_box(small_face, SMALL_LINE_HEIGHT)
    big_cap = cap_height_em(big_face)
    big_metrics = ImageFont.truetype(big_face, 1000)
    engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
    size = style.font_size
    margin = WORD_MARGIN_EM * size
    # Rows also stop at the widest platform right inset (portrait action rail),
    # which is narrower than 88cqw in portrait; landscape keeps the reference.
    from .platform_presets import resolve_platform_safe_area
    right_inset = resolve_platform_safe_area(None, video_info.width, video_info.height).right
    wrap_width = min(SEGMENT_MAX_WIDTH, 1. - right_inset - SEGMENT_LEFT) * video_info.width
    if wrap_ratio is not None:
        wrap_width = min(wrap_width, wrap_ratio * video_info.width)

    result = []
    for plan in plans:
        words = plan.caption.words
        count = len(words)
        plan = replace(plan, prominence_reasons=tuple(r for r in plan.prominence_reasons
                                                      if not r.startswith('isolated-word:')))
        plain = (ResolvedWordStyle(small_face, 1., TEXT_COLOR),) * count
        texts = [t.text for t in engine._resolved_plan_engine(
            replace(plan, resolved_word_styles=plain, resolved_lines=()))._dynamic_display_tokens(plan)]
        leaves = plan.hold_until if plan.hold_until is not None else plan.caption.end
        big = isolated_word_index(texts, [w.start for w in words], leaves, meaningful_indices(plan))
        if big is not None:
            # Line width em is scale-free: the word's box (text plus both margins).
            width_em = big_metrics.getlength(texts[big]) / 1000 + 2 * WORD_MARGIN_EM
            big_px = min(BIG_MAX_EM * size, max(BIG_MIN_EM * size,
                                                BIG_FRAME_FRACTION * video_info.width / width_em))
            roles = tuple(ResolvedWordStyle(big_face, big_px / size, TEXT_COLOR) if i == big else plain[i]
                          for i in range(count))
        else:
            roles = plain
        styled = replace(plan, resolved_word_styles=roles, resolved_lines=(),
                         primary_span=() if big is None else (big,))
        measuring = engine._resolved_plan_engine(styled)
        tokens = measuring._dynamic_display_tokens(styled)
        widths = [measuring._dynamic_slot_width(token.text, styled, i) + 2 * margin if i != big else 0.
                  for i, token in enumerate(tokens)]

        def small_rows(first, end, gap_after=0., indent_em=WORD_MARGIN_EM):
            # Words are inline blocks with their margins; rows wrap greedily.
            spans = flex_rows(widths[first:end], wrap_width) if end > first else []
            return [ResolvedCaptionLine(first + a, first + b, small_face, small_face, 1., 1., TEXT_COLOR,
                                        TEXT_COLOR, 'left', line_box_em=small_box, indent_em=indent_em,
                                        gap_after_em=gap_after if k == len(spans) - 1 else 0.)
                    for k, (a, b) in enumerate(spans)]

        if big is None:
            rows, reason = small_rows(0, count), 'isolated-word:single-line'
        else:
            scale = roles[big].scale
            rows = small_rows(0, big, LINE_SPACING_EM)
            # Trimmed to cap height above the baseline; below it the box keeps
            # the word's own descenders and comma so the next line clears them.
            big_box = (big_cap, ink_descent_em(big_metrics, tokens[big].text))
            rows.append(ResolvedCaptionLine(big, big + 1, big_face, big_face, scale, scale, TEXT_COLOR,
                                            TEXT_COLOR, 'left', line_box_em=big_box,
                                            indent_em=WORD_MARGIN_EM * scale,
                                            gap_after_em=LINE_SPACING_EM if big + 1 < count else 0.))
            if big + 1 < count:
                # The third line ends where the big word's box ends when narrower
                # (a wrapped line fills the segment width, so it never shifts).
                big_box_px = scale * size * (big_metrics.getlength(tokens[big].text) / 1000
                                             + 2 * WORD_MARGIN_EM)
                after = sum(widths[big + 1:])
                shift = max(0., big_box_px - after) if after <= wrap_width else 0.
                rows += small_rows(big + 1, count, indent_em=WORD_MARGIN_EM + shift / size)
            reason = 'isolated-word:resolved'
        reasons = (reason,) if wrap_ratio is None else (reason, f'isolated-word:wrap:{wrap_ratio:g}')
        result.append(replace(styled, resolved_lines=tuple(rows),
                              prominence_reasons=(*plan.prominence_reasons, *reasons)))
    return result


# Landscape face-side composition (Ezra revision 2): small-line wrap widths
# tried, widest first (None is the reference 88cqw), before an epoch keeps the
# revision 1 bottom-left reading line. Type sizes never change.
LANDSCAPE_FACE_SIDE_WRAPS = (None, .40, .34, .28)


def _entrance_padding(width, height):
    """Opacity-only reveals need no motion reservation."""
    return 0, 0, 0, 0


def plan_isolated_word_face_side(plans, template, *, style, layout, video_info, analyses,
                                 occupancy_track, safe_area, reading_line, measure):
    """Landscape: the whole Ezra composition beside the speaker, else the reading line.

    Same evidence policy as Milo revision 2 (shared fixed-composition planner:
    shot epochs, face clearance, occupancy exclusions, motion reservation; one
    confident face only). An epoch goes beside the face when every block in it
    fits there at one wrap width; otherwise it keeps the revision 1 bottom-left
    reading line (``reading_line``, index-aligned).
    """
    from ..placement.placement import PlacementPlanner
    from ..placement.placement import face_side_epochs, single_confident_face
    out_plans, out_placements = list(plans), list(reading_line)
    reasons = ['ezra:reading-line'] * len(plans)
    decided = set()
    for wrap in LANDSCAPE_FACE_SIDE_WRAPS:
        wrapped = plans if wrap is None else compile_isolated_word_treatments(
            plans, template, style=style, layout=layout, video_info=video_info, wrap_ratio=wrap)
        sizes = [measure(p) for p in wrapped]

        def motion_padding(width, height):
            return _entrance_padding(width, height)

        planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                                   face_side_only=True, safe_area=safe_area, motion_padding=motion_padding,
                                   font_size=style.font_size)
        face = planner.plan_fixed_face_side(wrapped, analyses, sizes)
        for group in face_side_epochs(face):
            if decided & set(group):
                continue
            why = next((('no-reliable-face' if not face[i].person_present else
                         'does-not-fit-beside-face' if not face[i].placement.name.startswith('FACE_') else
                         'degraded' if face[i].degraded else 'multiple-faces')
                        for i in group if not (face[i].placement.name.startswith('FACE_') and not face[i].degraded
                        and single_confident_face(analyses, face[i].display_start, face[i].display_end))), None)
            if why is not None:
                for i in group:
                    reasons[i] = f'ezra:reading-line:{why}'
                continue
            # The planner verified the epoch's largest box beside the face and
            # centres each block in it; left-aligned rows instead share that
            # box's top-left corner, so line starts never jump within an epoch.
            left = min(face[i].placement.x for i in group)
            top = min(face[i].placement.y for i in group)
            for i in group:
                anchored = replace(face[i].placement, x=left, y=top)
                out_plans[i], out_placements[i] = wrapped[i], replace(face[i], placement=anchored)
                reasons[i] = 'ezra:face-side' + ('' if wrap is None else f':wrap={wrap:g}')
            decided |= set(group)
    for i, reason in enumerate(reasons):
        out_plans[i] = replace(out_plans[i], prominence_reasons=(*out_plans[i].prominence_reasons, reason))
        out_placements[i] = replace(out_placements[i], caption_plan=out_plans[i])
    return out_plans, out_placements
