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


# Rhythm: an accent that ends its block can land alone as a "punch" caption.
PUNCH_MIN_LEADIN_SECONDS = .40   # the lead-in must be readable before the punch
PUNCH_MIN_DISPLAY_SECONDS = .45  # the punch must not flash
PUNCH_PAUSE_SECONDS = .20        # a breath after the word marks a landing
PUNCH_STRESS = .55               # measured acoustic stress that marks a landing


def apply_redline_phrase_stress(plans, word_prominence):
    """Seal each spoken phrase's acoustic winner, including stressed function words.

    No lexical eligibility, repeated-word suppression, global accent budget or
    onset-spacing gate may remove a measured beat. Missing audio is explicitly
    marked by the speech scorer and uses its semantic fallback. Split a visual
    block only if it crosses a spoken phrase boundary; word objects stay intact.
    """
    from magic_hour_subtitles._2_speech.caption_chunker import spoken_phrase_ranges
    from magic_hour_subtitles.core.models import Caption, ExpressionType
    words = [w for p in plans for w in p.caption.words]
    ends = {r.stop for r in spoken_phrase_ranges(words)}
    result, offset = [], 0
    for plan, row in zip(plans, word_prominence):
        start = 0
        for stop in range(1, len(plan.caption.words) + 1):
            if offset + stop not in ends and stop != len(plan.caption.words):
                continue
            segment = row[start:stop]
            focus = next((k for k, item in enumerate(segment) if item.selected), None)
            signal = segment[focus] if focus is not None else None
            result.append(replace(plan, caption=Caption(list(plan.caption.words[start:stop])),
                primary_span=(focus,) if focus is not None else (),
                dynamic_hero_index=focus, hero_emphasis_index=focus, confident_emphasis_index=focus,
                keyword_spans=(), keyword_indices=(), semantic_font_roles=(),
                expression_types=(ExpressionType.NONE,) * (stop - start),
                emphasis_intent=None, treatment_plan=None,
                hero_score=(7. + 12. * signal.acoustic_score
                            if signal.acoustic_confidence else 7.) if signal else 0.,
                hero_reason='+'.join(signal.reasons) if signal else '',
                prominence_reasons=(*plan.prominence_reasons,
                    'redline:acoustic-primary',
                    'template:accent-selected' if signal else 'template:phrase-support',
                    *(signal.reasons if signal else ()))))
            start = stop
        offset += len(plan.caption.words)
    return result


def split_punch_words(plans, word_prominence=None):
    """Split "the power of | AMBITION" when the accent is spoken as a landing.

    Only blocks whose selected accent is their final word qualify, with at
    least two lead-in words, enough time for both parts, and either measured
    stress, a following pause or hero strength. Word objects and timestamps
    are unchanged; the lead-in simply hands over at the accent's onset.
    """
    from magic_hour_subtitles.core.models import Caption, ExpressionType
    result = []
    for i, plan in enumerate(plans):
        words = plan.caption.words
        key = plan.primary_span[0] if plan.primary_span else None
        following = plans[i + 1].caption.start if i + 1 < len(plans) else words[-1].end + .6
        row = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
        stress = getattr(row[key], "acoustic_score", .5) if key is not None and key < len(row) else .5
        if 'redline:acoustic-primary' in plan.prominence_reasons:
            # The winner's score is sealed before any display-only splitting.
            stress = (plan.hero_score - 7.) / 12. if key is not None else .5
        landing = (stress >= PUNCH_STRESS or following - words[-1].end >= PUNCH_PAUSE_SECONDS
                   or plan.hero_score >= 15.)
        if (key is None or key != len(words) - 1 or len(words) < 3 or not landing
                or words[key].start - words[0].start < PUNCH_MIN_LEADIN_SECONDS
                or following - words[key].start < PUNCH_MIN_DISPLAY_SECONDS):
            result.append(plan)
            continue
        result.append(replace(plan, caption=Caption(list(words[:key])), primary_span=(),
            dynamic_hero_index=None, hero_emphasis_index=None, confident_emphasis_index=None,
            hero_score=0., expression_types=(ExpressionType.NONE,) * key,
            prominence_reasons=(*plan.prominence_reasons, "redline:punch-leadin")))
        result.append(replace(plan, caption=Caption([words[key]]), primary_span=(0,),
            dynamic_hero_index=0, hero_emphasis_index=0, confident_emphasis_index=0,
            expression_types=(ExpressionType.NONE,),
            prominence_reasons=(*plan.prominence_reasons, "redline:punch")))
    return result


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
        key_scale = 2.6 if intensity == 'HERO' else 1.9
        # Red is reserved for budgeted strong beats, including rare heroes.
        # Quiet and recovery captions stay white; no source-derived recoloring.
        key_color = palette.accent
        base_face = body
        roles = tuple(ResolvedWordStyle(hero if k == key else base_face,
                      key_scale if k == key else .85 if composition == 'support_leadin' and k < 2 else support_scale,
                      key_color if k == key else palette.primary) for k in range(count))
        # Inline builds retain ordinary measured wrapping. Authored multi-row
        # treatments cover every speech word in order, including all support.
        # Every row is centered on the block's reading axis: alternating
        # left/right rows read as a zig-zag on a centered reading line.
        lines = tuple(ResolvedCaptionLine(row[0], row[-1]+1, base_face, hero,
                      (.85 if composition == 'support_leadin' and r == 0 else support_scale),
                      key_scale, palette.primary, key_color, 'center')
                      for r, row in enumerate(rows) if row) if composition != 'inline_build' or forbidden else ()
        result.append(replace(plan, resolved_lines=lines, resolved_word_styles=roles,
                              design_intensity=intensity, design_composition=composition,
                              prominence_reasons=(*plan.prominence_reasons, 'redline:'+intensity.lower())))
    if style is not None and layout is not None and video_info is not None:
        result = [_fit_redline_block(p, video_info, style, layout, template.composition)
                  for p in result]
    return result


def _compound_breaks(plan):
    return tuple(i for i, word in enumerate(plan.caption.words) if i and (
        re.match(r'^[-\u2010\u2011]\w', word.text.strip()) or
        re.search(r'\w[-\u2010\u2011]$', plan.caption.words[i-1].text.strip())))


def _fit_redline_block(plan, video, style, layout, composition, max_width=None, max_height=None):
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
    roles = tuple(w if i == key else replace(w, scale=max(w.scale, min(
        plan.resolved_word_styles[i].scale, key_scale / contrast)))
        for i, w in enumerate(fitted.resolved_word_styles))
    breaks = tuple(i for i in (key, key+1) if 0 < i < len(roles))
    if set(breaks).intersection(kwargs['forbidden_breaks']):
        return fitted
    recovered = fit_resolved_caption(replace(fitted, resolved_word_styles=roles),
        video, style, layout, composition, required_breaks=breaks, **kwargs)
    # Never trade away the keyword merely to enlarge support.
    return recovered if recovered.resolved_word_styles[key].scale >= key_scale * .99 else fitted


def gate_redline_occlusion(decisions, analyses):
    """Optional hero-only occlusion; never enable a rejected safety decision."""
    result = []
    for decision in decisions:
        plan = decision.caption_plan
        evidence = [f for f in analyses if plan.caption.start <= f.timestamp <= plan.caption.end
                    and f.person_confidence >= .8 and f.foreground_map is not None]
        allowed = plan.design_intensity == 'HERO' and len(evidence) >= 2
        result.append(replace(decision, enabled=False, reason='redline:foreground-fallback',
                              rejection_code='redline_confidence_gate')
                      if decision.enabled and not allowed else decision)
    return result


# Minimum key/support scale ratio when a block is refitted into a face-side pocket.
POCKET_KEY_DOMINANCE = 1.3


# Authored key-word sizes tried, largest first, when a block must fit a face pocket.
POCKET_KEY_STEPS = (1., .85, .72, .6, .5)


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
    do not displace blocks that fit. Preserve the established role-scale bounds,
    keyword dominance and readable floor; the shared planner verifies placement.
    """
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from magic_hour_subtitles._4_layout.resolved_caption_fit import minimum_readable_font_size
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    by_index = {i: context for indices, group in planner.fixed_face_side_epochs(plans, analyses)
                for i, context in zip(indices, group)}
    contexts = [by_index[i] for i in range(len(plans))]

    def fit(plan, width, height):
        if width <= 0 or height <= 0:
            return None
        key = plan.primary_span[0] if plan.primary_span else None
        # A large red key word is usually what overflows a face pocket, so
        # it is reduced on its own first; support keeps its authored size.
        for factor in (POCKET_KEY_STEPS if key is not None and len(plan.caption.words) > 1 else (1.,)):
            source = plan if factor == 1. else _scale_key(plan, key, factor)
            fitted = _fit_redline_block(source, video, style, layout, composition,
                                        max_width=width, max_height=height)
            scales = fitted.resolved_word_styles
            # Support keeps 55% of its authored size; the key word keeps 50%
            # and must stay clearly dominant over its support; everything
            # stays >= 4.5% of frame height.
            ratio = min((a.scale/b.scale for i,(a,b) in enumerate(zip(scales, plan.resolved_word_styles))
                         if i != key), default=1.)
            kept = key is None or scales[key].scale >= POCKET_KEY_STEPS[-1] * plan.resolved_word_styles[key].scale * .99
            dominant = key is None or len(scales) == 1 or scales[key].scale >= POCKET_KEY_DOMINANCE * max(
                w.scale for i, w in enumerate(scales) if i != key)
            readable = all(round(style.font_size*w.scale) >= minimum_readable_font_size(video) for w in scales)
            if ratio >= .55 and kept and dominant and readable:
                return fitted
        return None

    result = []
    for plan, context in zip(plans, contexts):
        fitted = None
        for which in ('facing', 'opposite'):
            sided = planner.face_side_group([context], which)
            if sided is None or not context['face_reliable'] or context['speaker_ambiguous']:
                continue
            candidate = fit(plan, sided[0]['width'], sided[0]['height'])
            if candidate is not None and planner.fixed_face_side_fits(
                    [context], engine.measure_dynamic_caption(candidate), which):
                fitted = candidate
                break
        if fitted is not None:
            result.append(fitted)
            continue
        rejection = ('no-confident-face' if not context['side'] else
                     'ambiguous-speaker' if context['speaker_ambiguous'] else 'pocket-too-small')
        plan = replace(plan, prominence_reasons=(*plan.prominence_reasons,
                       'redline:side-rejected:'+rejection))
        band = context['fallback_band']
        degraded_reason = None
        if band is None:
            band = context['emergency_band']
            degraded_reason = 'no-face-text-safe-lower-center-band'
        fitted = fit(plan, context['safe_right']-context['safe_left'], band[1]-band[0])
        if fitted is None:
            band = context['emergency_band']
            degraded_reason = 'readable-scale-unavailable-in-safe-band'
            fitted = fit(plan, context['safe_right']-context['safe_left'],band[1]-band[0])
            if fitted is None:
                fitted = _fit_redline_block(plan,video,style,layout,composition,
                    max_width=context['safe_right']-context['safe_left'],max_height=band[1]-band[0])
        fitted = replace(fitted, prominence_reasons=(*fitted.prominence_reasons, 'redline:lower-center-fit'))
        if degraded_reason:
            fitted = replace(fitted,prominence_reasons=(*fitted.prominence_reasons,
                'redline:degraded:'+degraded_reason))
        result.append(fitted)
    return result
