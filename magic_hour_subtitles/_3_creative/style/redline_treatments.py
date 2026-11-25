"""Bounded manual Redline grammar; no genre, inference or pixel geometry."""
from dataclasses import replace
from math import floor
import re
from magic_hour_subtitles.core.models import ExpressionType, ResolvedCaptionLine, ResolvedWordStyle
from magic_hour_subtitles.core.caption_rows import group_caption_rows
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.phrase_prominence import clean_token, STOPWORDS
from ..planning.caption_analysis import rank_content_keywords, select_phrase_keywords


# Founder-batch review 2026-11-25: words ranged from 4.5% to 22.6% of the frame
# height on one video. Ordinary words keep at least this share of the template's
# base size (7.5% of height in landscape, where the base is 8.7%).
SUPPORT_FLOOR_SCALE = .86
# Landscape last resort (6.5% of height), only beside a face and only when the
# lower fallback at the full floor would cover a face.
LAST_RESORT_FLOOR_SCALE = .75
# Highlight sizes over the base size. A highlight that is its whole caption has
# no support beside it, so an ordinary one stays smaller.
ACCENT_KEY_SCALE, HERO_KEY_SCALE, LONE_ACCENT_KEY_SCALE = 1.7, 2.0, 1.35
# Columns, as shares of the frame width, tried narrowest first for a block whose
# ordinary words cannot keep their floor in the template's own column.
WIDE_COLUMN_RATIOS = (.46, .54, .62, .7)
# Columns tried, in order, to give a block a shape that fits a face-clear spot.
CLEAR_SPOT_COLUMN_RATIOS = (.38, .3, .24, .5, .62)


def _support_keeps_floor(plan, floor=SUPPORT_FLOOR_SCALE):
    key = plan.primary_span[0] if plan.primary_span else None
    return all(w.scale >= floor - 1e-6
               for i, w in enumerate(plan.resolved_word_styles) if i != key)


def _keeps_dominance(plan):
    """The highlight stays clearly larger than the words beside it."""
    key = plan.primary_span[0] if plan.primary_span else None
    scales = [w.scale for w in plan.resolved_word_styles]
    return key is None or len(scales) == 1 or scales[key] >= POCKET_KEY_DOMINANCE * max(
        v for i, v in enumerate(scales) if i != key)


def _wider_columns(composition):
    return tuple(replace(composition, caption_width_ratio=ratio) for ratio in WIDE_COLUMN_RATIOS
                 if ratio > (composition.caption_width_ratio or 1.))


def select_hero_blocks(plans, template):
    """Rare strongest accents: hero_fraction of blocks, hero_gap_seconds apart."""
    eligible = sorted((i for i, p in enumerate(plans) if p.primary_span
                       and p.hero_score >= template.hero_threshold),
                      key=lambda i: (-plans[i].hero_score, i))
    heroes = []
    for i in eligible:
        if len(heroes) >= floor(len(plans) * template.hero_fraction):
            break
        if all(abs(plans[i].caption.start-plans[j].caption.start) >= template.hero_gap_seconds
               for j in heroes):
            heroes.append(i)
    return heroes


def _select_redline_content_keywords(plans):
    """Keep acoustic beats while giving supported content words visual priority.

    Redline's speech scorer remains acoustic and is shared with other styles.
    This visual grammar adds the shared two-phrase cadence and role/passion
    priorities without certifying low-confidence words or promoting a quiet
    semantic selection to an acoustically strong hero.
    """
    def trusted(word):
        return word.alignment_score is None or word.alignment_score >= .1

    candidates = [tuple(k for k in rank_content_keywords(p.caption)
                        if trusted(p.caption.words[k]) and clean_token(p.caption.words[k].text) not in STOPWORDS)
                  for p in plans]
    preferred = {}
    for i, plan in enumerate(plans):
        if plan.primary_span and candidates[i]:
            key = plan.primary_span[0]
            preferred[i] = key if key in candidates[i] else candidates[i][0]
    selected = select_phrase_keywords([p.caption for p in plans], candidates=candidates, selected=preferred)
    result = []
    for i, plan in enumerate(plans):
        original = plan.primary_span[0] if plan.primary_span else None
        retained = original if original is not None and trusted(plan.caption.words[original]) else None
        key = selected.get(i, retained)
        if key == original:
            result.append(plan)
            continue
        result.append(replace(plan, primary_span=(key,) if key is not None else (),
            dynamic_hero_index=key, hero_emphasis_index=key, confident_emphasis_index=key,
            keyword_spans=(), keyword_indices=(), semantic_font_roles=(),
            expression_types=(ExpressionType.NONE,) * len(plan.caption.words),
            emphasis_intent=None, treatment_plan=None,
            hero_score=7. if key is not None else 0.,
            hero_reason='content-keyword' if key is not None else 'unsupported-word',
            prominence_reasons=(*plan.prominence_reasons,
                'redline:content-keyword-cadence' if key is not None else 'redline:unsupported-word')))
    return result


def compile_redline_treatments(plans, template, *, style=None, layout=None, video_info=None):
    plans = _select_redline_content_keywords(plans)
    palette = resolve_palette(template.palette_id)
    body = str(FONT_REGISTRY[template.preset.primary_font].path)
    hero = str(FONT_REGISTRY[template.preset.hero_font].path)
    heroes = select_hero_blocks(plans, template)
    result = []
    for i, plan in enumerate(plans):
        key = plan.primary_span[0] if plan.primary_span else None
        intensity = 'HERO' if i in heroes else 'ACCENT' if key is not None else 'BASE'
        count = len(plan.caption.words)
        composition = 'inline_build'
        # Quiet beats still have authored grammar. Short responses stay compact;
        # longer thoughts build a compact two-row
        # shape. Recovery after a strong beat stays inline, avoiding constant
        # spectacle without making every ordinary phrase identical.
        recovery = bool(result and result[-1].design_intensity != 'BASE')
        quiet = count <= 3 and all(clean_token(w.text) in STOPWORDS | {'yeah', 'sure', 'probably'}
                    for w in plan.caption.words)
        if intensity == 'BASE' and not recovery and not quiet:
            if count >= 4 and clean_token(plan.caption.words[0].text) in STOPWORDS:
                composition = 'support_leadin'
            elif count >= 4:
                composition = 'asymmetric_stack'
        if intensity == 'HERO':
            composition = ('isolated_hero' if count == 1 else 'support_hero_stack'
                           if key in (0, count-1) else 'hero_sandwich')
        elif intensity == 'ACCENT' and count >= 4:
            composition = 'asymmetric_stack'
        elif intensity == 'ACCENT' and count == 3:
            composition = 'support_hero_stack'
        rows = ((tuple(range(2)), tuple(range(2, count))) if composition == 'support_leadin' else
                group_caption_rows(tuple(range(count)), (key,) if key is not None else (), composition))
        # A tokenizer can emit SELF / -WORTH. Keep that spoken compound on
        # one row without changing either canonical token or its timing.
        forbidden = _compound_breaks(plan)
        rows = [list(row) for row in rows if row]
        for r in range(1, len(rows)):
            while rows[r] and rows[r][0] in forbidden:
                rows[r-1].append(rows[r].pop(0))
        rows = tuple(tuple(row) for row in rows if row)
        # Relative roles, never raw pixel sizes. Layer 4 fits their full footprint.
        support_scale = .90 if intensity == 'HERO' else 1.
        key_scale = (HERO_KEY_SCALE if intensity == 'HERO'
                     else LONE_ACCENT_KEY_SCALE if count == 1 else ACCENT_KEY_SCALE)
        # Red is reserved for budgeted strong beats, including rare heroes.
        # Quiet and recovery captions stay white; no source-derived recoloring.
        key_color = palette.accent
        base_face = body
        roles = tuple(ResolvedWordStyle(hero if k == key else base_face,
                      key_scale if k == key else .90 if composition == 'support_leadin' and k < 2 else support_scale,
                      key_color if k == key else palette.primary) for k in range(count))
        # Inline builds retain ordinary measured wrapping. Authored multi-row
        # treatments cover every speech word in order, including all support.
        # Every row is centered on the block's reading axis: alternating
        # left/right rows read as a zig-zag on a centered reading line.
        lines = tuple(ResolvedCaptionLine(row[0], row[-1]+1, base_face, hero,
                      (.90 if composition == 'support_leadin' and r == 0 else support_scale),
                      key_scale, palette.primary, key_color, 'center')
                      for r, row in enumerate(rows) if row) if composition != 'inline_build' or forbidden else ()
        result.append(replace(plan, resolved_lines=lines, resolved_word_styles=roles,
                              design_intensity=intensity, design_composition=composition,
                              prominence_reasons=(*plan.prominence_reasons, 'redline:'+intensity.lower())))
    if style is not None and layout is not None and video_info is not None:
        result = [_fit_readable_block(p, video_info, style, layout, template.composition)
                  for p in result]
    return result


def _compound_breaks(plan):
    return tuple(i for i, word in enumerate(plan.caption.words) if i and (
        re.match(r'^[-\u2010\u2011]\w', word.text.strip()) or
        re.search(r'\w[-\u2010\u2011]$', plan.caption.words[i-1].text.strip())))


def _fit_readable_block(plan, video, style, layout, composition):
    """The template's column, widened only as far as the block needs to keep
    its ordinary-word floor and a dominant highlight. In portrait the highlight
    then steps down toward its words before they shrink. Later fits cannot make
    a word larger than this step leaves it."""
    columns = (composition, *_wider_columns(composition))
    for column in columns:
        fitted = _fit_redline_block(plan, video, style, layout, column)
        if _support_keeps_floor(fitted) and _keeps_dominance(fitted):
            return fitted
    key = plan.primary_span[0] if plan.primary_span else None
    if video.height > video.width and len(plan.caption.words) > 1:
        # In the widest column: the authored rows, then every three-row split,
        # each from the full highlight down to the size of its words.
        for rows in (plan, *_three_row_options(plan, layout)):
            for factor in ((1.,) + PORTRAIT_LEVEL_KEY_STEPS if key is not None else (1.,)):
                source = rows if factor == 1. else _scale_key(rows, key, factor)
                level = _fit_redline_block(source, video, style, layout, columns[-1])
                if _support_keeps_floor(level) and _highlight_not_smaller(level):
                    return replace(level, prominence_reasons=(*level.prominence_reasons,
                        'redline:portrait-level-highlight'))
    return fitted


def _three_row_options(plan, layout):
    """``plan`` as every ordered three-row split that keeps compounds whole."""
    count = len(plan.caption.words)
    if layout.max_lines < 3 or count < 3 or not plan.resolved_word_styles:
        return ()
    blocked = set(_compound_breaks(plan))
    key = plan.primary_span[0] if plan.primary_span else None
    options = []
    for first in range(1, count - 1):
        for second in range(first + 1, count):
            if {first, second} & blocked:
                continue
            rows = []
            for start, end in ((0, first), (first, second), (second, count)):
                roles = plan.resolved_word_styles[start:end]
                support = next((w for i, w in enumerate(roles, start) if i != key), roles[0])
                peak = plan.resolved_word_styles[key] if key is not None else support
                rows.append(ResolvedCaptionLine(start, end, support.font_path, peak.font_path,
                                                support.scale, peak.scale, support.color, peak.color, 'center'))
            options.append(replace(plan, resolved_lines=tuple(rows)))
    return tuple(options)


def _highlight_not_smaller(plan):
    """A highlight told apart by colour alone: at least as large as its words."""
    key = plan.primary_span[0] if plan.primary_span else None
    return key is None or all(plan.resolved_word_styles[key].scale >= w.scale - 1e-6
                              for w in plan.resolved_word_styles)


def _fit_redline_block(plan, video, style, layout, composition, max_width=None, max_height=None,
                       floor=SUPPORT_FLOOR_SCALE):
    """Fit the full block, then recover support legibility around a fixed key.

    Role recovery remains bounded by the authored role and measured together
    with the keyword. It cannot enlarge a keyword beyond the approved canvas.
    """
    from magic_hour_subtitles._4_layout.resolved_caption_fit import fit_resolved_caption
    kwargs = dict(allow_reflow=True, max_width=max_width, max_height=max_height, forbidden_breaks=_compound_breaks(plan),
                  balance_rows=True)
    fitted = fit_resolved_caption(plan, video, style, layout, composition, **kwargs)
    if not plan.primary_span or len(plan.caption.words) == 1:
        return fitted
    key = plan.primary_span[0]
    key_scale = fitted.resolved_word_styles[key].scale
    # Keep visible hierarchy while avoiding microscopic support when one long
    # display word, rather than the support row, limits the complete block.
    contrast = 2. if plan.design_intensity == 'HERO' else 1.6
    breaks = tuple(i for i in (key, key+1) if 0 < i < len(fitted.resolved_word_styles))
    if set(breaks).intersection(kwargs['forbidden_breaks']):
        return fitted
    # Ask for the size floor first; where it cannot fit, for the contrast share.
    for target in (max(floor, key_scale / contrast), key_scale / contrast):
        roles = tuple(w if i == key else replace(w, scale=max(w.scale, min(
            plan.resolved_word_styles[i].scale, target)))
            for i, w in enumerate(fitted.resolved_word_styles))
        recovered = fit_resolved_caption(replace(fitted, resolved_word_styles=roles),
            video, style, layout, composition, required_breaks=breaks, **kwargs)
        # Never trade away the keyword merely to enlarge support.
        if recovered.resolved_word_styles[key].scale >= key_scale * .99:
            return recovered
    return fitted


# Minimum key/support scale ratio when a block is refitted into a face-side pocket.
POCKET_KEY_DOMINANCE = 1.3


# Authored key-word sizes tried, largest first, when a block must fit a face pocket.
POCKET_KEY_STEPS = (1., .85, .75, .66)
# Portrait's narrow safe width often cannot hold a highlight 1.3x its words. The
# first fit and the lower band then step the highlight further, down to the size
# of those words, instead of shrinking the whole block.
PORTRAIT_LEVEL_KEY_STEPS = (.66, .58, .52, .5, .44)


def _scale_key(plan, key, factor):
    """The same block with only its key word's authored size reduced."""
    styles = tuple(replace(w, scale=w.scale * factor) if i == key else w
                   for i, w in enumerate(plan.resolved_word_styles))
    lines = tuple(replace(line, keyword_scale=line.keyword_scale * factor)
                  if line.word_start <= key < line.word_end else line for line in plan.resolved_lines)
    return replace(plan, resolved_word_styles=styles, resolved_lines=lines)


def fit_redline_subject_pockets(plans, planner, analyses, video, style, layout, composition):
    """Fit each unchanged composition inside its held face envelope.

    Try both side pockets before fitting a safe lower band. Oversized neighbours
    do not displace blocks that fit. Ordinary words keep their size floor (the
    highlight shrinks first, then rows are added), keyword dominance and the
    readable floor; the shared planner verifies placement.
    """
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from magic_hour_subtitles._4_layout.resolved_caption_fit import minimum_readable_font_size
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    by_index = {i: context for indices, group in planner.fixed_face_side_epochs(plans, analyses)
                for i, context in zip(indices, group)}
    contexts = [by_index[i] for i in range(len(plans))]

    def fit(plan, width, height, column=composition, floor=SUPPORT_FLOOR_SCALE, accept=None, level=False):
        if width <= 0 or height <= 0:
            return None
        key = plan.primary_span[0] if plan.primary_span else None
        # A large red key word is usually what overflows a face pocket, so
        # it is reduced on its own first; support keeps its authored size.
        steps = PORTRAIT_LEVEL_KEY_STEPS if level else POCKET_KEY_STEPS
        for factor in (steps if key is not None and len(plan.caption.words) > 1 else (1.,)):
            source = plan if factor == 1. else _scale_key(plan, key, factor)
            fitted = _fit_redline_block(source, video, style, layout, column,
                                        max_width=width, max_height=height, floor=floor)
            scales = fitted.resolved_word_styles
            # Ordinary words keep their floor; the key word keeps 66% of its
            # authored size and stays clearly dominant over its support;
            # everything stays >= 4.5% of frame height.
            kept = key is None or scales[key].scale >= POCKET_KEY_STEPS[-1] * plan.resolved_word_styles[key].scale * .99
            dominant = _keeps_dominance(fitted)
            readable = all(round(style.font_size*w.scale) >= minimum_readable_font_size(video) for w in scales)
            if level:
                # Highlighted by colour: never smaller than the words beside it.
                kept = True
                dominant = _highlight_not_smaller(fitted)
            if (_support_keeps_floor(fitted, floor) and kept and dominant and readable
                    and (accept is None or accept(fitted))):
                return fitted
        return None

    def beside_face(plan, context, floor=SUPPORT_FLOOR_SCALE):
        for which in ('facing', 'opposite'):
            sided = planner.face_side_group([context], which)
            if sided is None or not context['face_reliable'] or context['speaker_ambiguous']:
                continue
            candidate = fit(plan, sided[0]['width'], sided[0]['height'], floor=floor)
            if candidate is not None and planner.fixed_face_side_fits(
                    [context], engine.measure_dynamic_caption(candidate), which):
                return candidate
        return None

    def clear_composition(source, context, first, floor):
        """``first`` or a re-wrap of ``source``, with a face-clear spot, else None."""
        if not planner.face_clear_recovery:
            return None

        def has_spot(candidate):
            return planner.face_clear_spot(context, engine.measure_dynamic_caption(candidate)) is not None

        if first is not None and has_spot(first):
            return first
        for ratio in CLEAR_SPOT_COLUMN_RATIOS:
            column = replace(composition, caption_width_ratio=ratio)
            # Each key-word step is tried until one takes a clear spot.
            candidate = fit(source, context['safe_right']-context['safe_left'],
                            context['safe_bottom']-context['safe_top'], column, floor=floor, accept=has_spot)
            if candidate is not None:
                return candidate
        return None

    def covers_a_face(candidate, context):
        _, verified, note = planner.fixed_face_side_fallback(
            [context], engine.measure_dynamic_caption(candidate))
        return not verified and 'face-overlap' in (note or '')

    result = []
    for source_plan, context in zip(plans, contexts):
        fitted = beside_face(source_plan, context)
        if fitted is not None:
            result.append(fitted)
            continue
        rejection = ('no-confident-face' if not context['side'] else
                     'ambiguous-speaker' if context['speaker_ambiguous'] else 'pocket-too-small')
        plan = replace(source_plan, prominence_reasons=(*source_plan.prominence_reasons,
                       'redline:side-rejected:'+rejection))
        band = context['fallback_band']
        degraded_reason = None
        if band is None:
            band = context['emergency_band']
            degraded_reason = 'no-face-text-safe-lower-center-band'

        def band_fit(top, bottom):
            width = context['safe_right']-context['safe_left']
            for level in ((False, True) if video.height > video.width else (False,)):
                for column in (composition, *_wider_columns(composition)):
                    found = fit(plan, width, bottom-top, column, level=level)
                    if found is not None:
                        return replace(found, prominence_reasons=(*found.prominence_reasons,
                            'redline:portrait-level-highlight')) if level else found
            return None

        fitted = band_fit(*band)
        if fitted is None:
            band = context['emergency_band']
            degraded_reason = 'readable-scale-unavailable-in-safe-band'
            fitted = band_fit(*band)
            if fitted is None:
                fitted = _fit_redline_block(plan,video,style,layout,
                    (composition, *_wider_columns(composition))[-1],
                    max_width=context['safe_right']-context['safe_left'],max_height=band[1]-band[0])
        if covers_a_face(fitted, context):
            # Full size anywhere clear, then (landscape) smaller beside the
            # face, then smaller anywhere clear.
            clear = clear_composition(source_plan, context, fitted, SUPPORT_FLOOR_SCALE)
            if clear is None and video.width > video.height:
                smaller = beside_face(source_plan, context, LAST_RESORT_FLOOR_SCALE)
                if smaller is not None:
                    result.append(replace(smaller, prominence_reasons=(*smaller.prominence_reasons,
                        'redline:last-resort-size')))
                    continue
                clear = clear_composition(source_plan, context, None, LAST_RESORT_FLOOR_SCALE)
                if clear is not None:
                    clear = replace(clear, prominence_reasons=(*clear.prominence_reasons,
                        'redline:last-resort-size'))
            if clear is not None:
                # Not 'lower-center-fit': the planner places it in the clear spot.
                result.append(replace(clear, prominence_reasons=(*clear.prominence_reasons,
                    'redline:face-clear-fit')))
                continue
        fitted = replace(fitted, prominence_reasons=(*fitted.prominence_reasons, 'redline:lower-center-fit'))
        if degraded_reason:
            fitted = replace(fitted,prominence_reasons=(*fitted.prominence_reasons,
                'redline:degraded:'+degraded_reason))
        result.append(fitted)
    return result
