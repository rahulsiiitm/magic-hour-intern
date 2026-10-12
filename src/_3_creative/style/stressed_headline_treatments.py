"""Pastor grammar: one or two huge stressed headline words over quiet support.

The headline is the block's sealed acoustic phrase winner (Redline's
``apply_redline_phrase_stress``), optionally joined by one adjacent content
word ("BAD HABITS"). It sits on its own upper row in the hero face; every other
word follows beneath it, in spoken order, as small lower-case support. Word
objects, timestamps and reveal onsets are unchanged: only roles and rows are
resolved here, and Layer 4 measures them.
"""
from dataclasses import replace

from src.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.phrase_prominence import clean_token, STOPWORDS
from .redline_treatments import select_hero_blocks

# Relative to the support size (style.font_size).
HEADLINE_SCALE = 3.4
HERO_HEADLINE_SCALE = 3.9
SUPPORT_SCALE = 1.
# Breathing room between the headline row and the support beneath it.
HEADLINE_GAP_EM = .3
# A companion joins the headline only while both stay short enough to be huge.
MAX_HEADLINE_CHARS = 14
# Headline sizes tried, largest first, before the whole block shrinks.
HEADLINE_FIT_STEPS = (1., .85, .72, .6, .5)


def _content_word(text):
    token = clean_token(text)
    return len(token) >= 3 and token.isalpha() and token not in STOPWORDS


def headline_indices(plan):
    """The stressed word plus at most one adjacent content word, in order."""
    key = plan.v3_hero_index if plan.primary_span else None
    words = plan.caption.words
    if key is None or not 0 <= key < len(words):
        return ()
    if not _content_word(words[key].text):
        return (key,)
    for neighbour in (key - 1, key + 1):
        if (0 <= neighbour < len(words) and _content_word(words[neighbour].text)
                and len(clean_token(words[key].text)) + len(clean_token(words[neighbour].text))
                <= MAX_HEADLINE_CHARS):
            return tuple(sorted((key, neighbour)))
    return (key,)


def compile_stressed_headline_treatments(plans, template, *, style=None, layout=None, video_info=None):
    palette = resolve_palette(template.palette_id)
    body = str(FONT_REGISTRY[template.preset.primary_font].path)
    hero = str(FONT_REGISTRY[template.preset.hero_font].path)
    heroes = set(select_hero_blocks(plans, template))
    result = []
    for i, plan in enumerate(plans):
        headline = headline_indices(plan)
        intensity = 'HERO' if headline and i in heroes else 'ACCENT' if headline else 'BASE'
        scale = HERO_HEADLINE_SCALE if intensity == 'HERO' else HEADLINE_SCALE
        count = len(plan.caption.words)
        roles = tuple(ResolvedWordStyle(hero, scale, palette.accent, uppercase=True) if k in headline
                      else ResolvedWordStyle(body, SUPPORT_SCALE, palette.primary, lowercase=True)
                      for k in range(count))
        support = tuple(k for k in range(count) if k not in headline)
        rows = tuple(row for row in (headline, support) if row)
        lines = tuple(ResolvedCaptionLine(
            row[0], row[-1] + 1, body, hero, SUPPORT_SCALE, scale, palette.primary, palette.accent,
            'center', word_indices=row,
            gap_after_em=HEADLINE_GAP_EM if row is headline and support else 0.) for row in rows)
        reason = 'pastor:' + intensity.lower()
        result.append(replace(plan, resolved_lines=lines, resolved_word_styles=roles,
            primary_span=headline, design_intensity=intensity,
            design_composition='stressed_headline' if headline else 'quiet_support',
            prominence_reasons=plan.prominence_reasons if reason in plan.prominence_reasons
            else (*plan.prominence_reasons, reason)))
    if style is not None and layout is not None and video_info is not None:
        result = [fit_stressed_headline_block(p, video_info, style, layout, template.composition)
                  for p in result]
    return result


def _scale_headline(plan, factor):
    """The same block with only its headline words' authored size reduced."""
    headline = set(plan.primary_span)
    return replace(plan,
        resolved_word_styles=tuple(replace(w, scale=w.scale * factor) if k in headline else w
                                   for k, w in enumerate(plan.resolved_word_styles)),
        resolved_lines=tuple(replace(line, keyword_scale=line.keyword_scale * factor)
                             for line in plan.resolved_lines))


def _wrap_support(plan, video, style, layout, composition, max_width):
    """Split a too-wide support row into two balanced rows (spoken order kept)."""
    from src._4_layout.layout import LayoutEngine
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    area = min(engine.area_width, max_width) if max_width is not None else engine.area_width
    support = plan.resolved_lines[-1]
    words = support.indices
    if engine.measure_dynamic_caption(plan)[0] <= area or len(words) < 2 or (
            len(plan.resolved_lines) >= layout.max_lines):
        return plan
    def split(cut):
        rows = (words[:cut], words[cut:])
        return replace(plan, resolved_lines=(*plan.resolved_lines[:-1], *(
            replace(support, word_start=row[0], word_end=row[-1] + 1, word_indices=row)
            for row in rows)))
    best = min((split(cut) for cut in range(1, len(words))),
               key=lambda candidate: engine.measure_dynamic_caption(candidate)[0])
    # Only wrap when support, not the headline, is what is too wide.
    return best if engine.measure_dynamic_caption(best)[0] < engine.measure_dynamic_caption(plan)[0] else plan


def fit_stressed_headline_block(plan, video, style, layout, composition, max_width=None, max_height=None):
    """Wrap wide support, shrink a wide headline on its own, then fit the block.

    Support wraps into at most two balanced rows beneath the headline, and
    keeps its size while a smaller headline is enough. The final step shrinks
    every role together.
    """
    from src._4_layout.resolved_caption_fit import fit_resolved_caption
    if plan.resolved_lines and plan.resolved_lines[-1].indices != tuple(plan.primary_span):
        plan = _wrap_support(plan, video, style, layout, composition, max_width)
    fitted = plan
    for factor in (HEADLINE_FIT_STEPS if plan.primary_span else (1.,)):
        fitted = fit_resolved_caption(_scale_headline(plan, factor) if factor != 1. else plan,
                                      video, style, layout, composition,
                                      max_width=max_width, max_height=max_height)
        support = [w.scale for k, w in enumerate(fitted.resolved_word_styles) if k not in plan.primary_span]
        if all(scale >= SUPPORT_SCALE * .999 for scale in support):
            return fitted
    return fitted


# Optional thin stroke in the headline color, as a fraction of the support size.
STROKE_WIDTH_RATIO = .05


def apply_headline_stroke(style, template):
    """Pastor's optional thin stroke in the template's headline yellow."""
    if not template.stressed_headline_grammar:
        raise ValueError("The headline stroke requires the pastor template")
    return replace(style, outline_width=max(2, round(style.font_size * STROKE_WIDTH_RATIO)),
                   outline_color=resolve_palette(template.palette_id).accent, outline_alpha=255)


# Landscape face-side widths (fraction of frame width), widest first.
LANDSCAPE_FACE_SIDE_WIDTHS = (.45, .40, .34)
# Beside the face, support keeps at least this share of its authored size and
# the headline stays at least twice the support.
FACE_SIDE_MIN_SUPPORT = .9


def _face_pushed(reading_line):
    """Blocks the top reading line moved (or still holds) off a face."""
    pushed, holding = [], False
    for placement in reading_line:
        reason = placement.change_reason or ''
        holding = reason.startswith('face-occlusion') or (holding and reason == 'stable-offset-line')
        pushed.append(holding)
    return pushed


def _legible(fitted, authored):
    head = set(authored.primary_span)
    support = [w.scale for k, w in enumerate(fitted.resolved_word_styles) if k not in head]
    big = [w.scale for k, w in enumerate(fitted.resolved_word_styles) if k in head]
    return (all(s >= SUPPORT_SCALE * FACE_SIDE_MIN_SUPPORT for s in support)
            and all(b >= 2 * max(support, default=0.) for b in big))


def plan_stressed_headline_face_side(plans, template, *, style, layout, video_info, analyses,
                                     occupancy_track, safe_area, reading_line, measure):
    """Landscape: beside the speaker when a face blocks the top reading line.

    Only shot epochs whose top-line blocks were pushed off a face move. The
    shared fixed-composition planner (shot epochs, facing side else opposite
    side, face clearance, occupancy exclusions, motion reservation) places the
    epoch when every block in it, refitted to one width, fits beside the single
    confident face and stays legible. Otherwise the epoch keeps the reading
    line (``reading_line``, index-aligned).
    """
    from ..motion.keyframe_motion import motion_extent, resolve_motion_preset
    from ..placement.placement import PlacementPlanner
    from .anchor_word_treatments import _face_side_epochs, _single_confident_face
    pushed = _face_pushed(reading_line)
    extent = motion_extent(resolve_motion_preset(template.keyframe_motion))
    # Headline motion is in em of the headline itself.
    em_px = style.font_size * HERO_HEADLINE_SCALE

    def motion_padding(width, height):
        return extent.padding(width, height, em_px)

    out_plans, out_placements = list(plans), list(reading_line)
    reasons = ['pastor:reading-line'] * len(plans)
    decided = set()
    for ratio in LANDSCAPE_FACE_SIDE_WIDTHS:
        fitted = [fit_stressed_headline_block(p, video_info, style, layout, template.composition,
                                              max_width=round(video_info.width * ratio)) for p in plans]
        planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                                   face_side_only=True, safe_area=safe_area, motion_padding=motion_padding)
        face = planner.plan_fixed_face_side(fitted, analyses, [measure(p) for p in fitted])
        for group in _face_side_epochs(face):
            if decided & set(group):
                continue
            if not any(pushed[i] for i in group):
                decided |= set(group)  # the top line is clear of faces here
                continue
            why = next((('no-reliable-face' if not face[i].person_present else
                         'does-not-fit-beside-face' if not face[i].placement.name.startswith('FACE_') else
                         'degraded' if face[i].degraded else 'multiple-faces')
                        for i in group if not (face[i].placement.name.startswith('FACE_') and not face[i].degraded
                        and _single_confident_face(analyses, face[i].display_start, face[i].display_end))), None)
            if why is None and not all(_legible(fitted[i], plans[i]) for i in group):
                why = 'support-too-small'
            if why is not None:
                for i in group:
                    reasons[i] = f'pastor:reading-line:{why}'
                continue
            for i in group:
                out_plans[i], out_placements[i] = fitted[i], face[i]
                reasons[i] = f'pastor:face-side:width={ratio:g}'
            decided |= set(group)
    for i, reason in enumerate(reasons):
        out_plans[i] = replace(out_plans[i], prominence_reasons=(*out_plans[i].prominence_reasons, reason))
        out_placements[i] = replace(out_placements[i], caption_plan=out_plans[i])
    return out_plans, out_placements
