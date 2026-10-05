"""Bounded manual Redline grammar; no genre, inference or pixel geometry."""
from dataclasses import replace
from math import floor
import re
from src.core.models import ResolvedCaptionLine, ResolvedWordStyle
from src.core.caption_rows import group_caption_rows
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.phrase_prominence import (clean_token, STOPWORDS, CONTRAST_CUES,
    EMOTIONAL_CUES, TECHNICAL_CUES, is_numeric_token, is_acronym_or_model,
    generate_phrase_candidates)
from ..semantics.semantic_rules import EMPHASIS_WORDS, TONE_ALIASES


# High phrase scores can come from surrounding context. Generic narration
# should not consume the rarer hero tier solely because it is a long word.
HERO_CONTEXT_ONLY = frozenset({'represents', 'represent', 'becoming', 'becomes',
                               'specific', 'realized', 'realize', 'keep', 'keeps',
                               'kept', 'happen', 'happens', 'happened'})
GENERIC_LABELS = frozenset({'brand', 'laptop', 'feeling', 'listen'})
# Relative to the resolved base display size, not a hardcoded pixel size.
# Frame fitting remains authoritative for exceptionally long hero words.
MIN_HERO_DISPLAY_SCALE = 1.35


def select_redline_focus(plan, candidates, acoustic=()):
    """Choose the spoken information beat, never the longest word.

    The reference colors corrections, stakes and specific entities; large white
    typography also carries rhythm. Reuse existing semantic/acoustic evidence
    rather than turning all visually large words red.
    """
    words = plan.caption.words
    candidates = [k for k in candidates if clean_token(words[k].text) not in HERO_CONTEXT_ONLY]
    if not candidates:
        return None
    def priority(k):
        token = clean_token(words[k].text)
        tone_token = TONE_ALIASES.get(token, token)
        semantic = (-1 if token in GENERIC_LABELS else
                    4 if is_numeric_token(token) else
                    3 if token in CONTRAST_CUES else
                    2 if token in EMOTIONAL_CUES or token in TECHNICAL_CUES
                         or tone_token in EMPHASIS_WORDS
                         or is_acronym_or_model(words[k].text) else 0)
        evidence = getattr(acoustic[k], 'score', 0.) if k < len(acoustic) else 0.
        # End focus is a deterministic tie-break inside a selected phrase:
        # "social ANXIETY", "neural NETWORKS", rather than string length.
        return semantic, evidence, k
    return max(candidates, key=priority)


def recover_redline_focus(plans, word_prominence=None):
    """Evaluate the complete spoken phrase before applying the video budget.

    A generic preselected span must not hide a more meaningful word elsewhere
    in the same phrase. Existing lexical/structural/acoustic evidence supplies
    eligibility; selection remains deterministic and category-independent.
    """
    from ..planning.caption_analysis import V3_HERO_REJECT
    result = []
    for i, plan in enumerate(plans):
        acoustic = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
        candidates = [k for k, w in enumerate(plan.caption.words)
                      if clean_token(w.text) not in STOPWORDS | V3_HERO_REJECT | HERO_CONTEXT_ONLY
                      and clean_token(w.text) not in {"right", "clearly", "wow", "usually"}]
        focus = select_redline_focus(plan, candidates, acoustic)
        evidence = generate_phrase_candidates(plan.caption.words, acoustic)
        score = max((e.base_score + (2 if len(e.span)>1 else 0)
                     for e in evidence if focus in e.span), default=0.)
        token = clean_token(plan.caption.words[focus].text) if focus is not None else ''
        if TONE_ALIASES.get(token, token) in EMPHASIS_WORDS:
            # A real stakes/claim cue outranks the length-derived score of
            # generic narration. Aliases use the shared semantic vocabulary.
            score = max(score, 8.5) + 4.
        score = max(plan.hero_score, score)
        if token in GENERIC_LABELS:
            # Phrase length/acoustic stress alone cannot turn a generic label
            # into a stakes beat. Keep it white; meaningful neighboring words
            # remain eligible through the full-phrase search above.
            score = min(score, 6.)
        result.append(replace(plan, primary_span=(focus,) if focus is not None else (),
                              hero_score=score if focus is not None else 0.))
    return result


def compile_redline_treatments(plans, template, *, style=None, layout=None, video_info=None):
    palette = resolve_palette(template.palette_id)
    body = str(FONT_REGISTRY[template.preset.primary_font].path)
    hero = str(FONT_REGISTRY[template.preset.hero_font].path)
    eligible = sorted((i for i, p in enumerate(plans) if p.primary_span
                       and p.hero_score >= template.hero_threshold
                       and clean_token(p.caption.words[p.primary_span[0]].text) not in HERO_CONTEXT_ONLY),
                      key=lambda i: (-plans[i].hero_score, i))
    heroes = []
    for i in eligible:
        if len(heroes) >= floor(len(plans) * template.hero_fraction):
            break
        if all(abs(plans[i].caption.start-plans[j].caption.start) >= template.hero_gap_seconds
               for j in heroes):
            heroes.append(i)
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
        lines = tuple(ResolvedCaptionLine(row[0], row[-1]+1, base_face, hero,
                      (.85 if composition == 'support_leadin' and r == 0 else support_scale),
                      key_scale, palette.primary, key_color,
                      ('left' if r % 2 == 0 else 'right') if composition == 'asymmetric_stack' else 'center')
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


def _fit_redline_block(plan, video, style, layout, composition, max_width=None):
    """Fit the full block, then recover support legibility around a fixed key.

    Role recovery remains bounded by the authored role and measured together
    with the keyword. It cannot enlarge a keyword beyond the approved canvas.
    """
    from src._4_layout.resolved_caption_fit import fit_resolved_caption
    kwargs = dict(allow_reflow=True, max_width=max_width, forbidden_breaks=_compound_breaks(plan),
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


def fit_redline_subject_pockets(plans, planner, analyses, video, style, layout, composition):
    """Resolve legible rows inside existing face-side space before placement.

    The canonical fitter measures all glyphs and preserves speech/order. A
    pocket may not force support below 55% of its authored scale or 24px.
    HERO additionally retains a minimum display scale, trying the existing
    opposite-side pocket before conventional safe placement. No placement
    safety gate is relaxed; finalized replay retains the approved result.
    """
    from ..typography.typography import shadow_padding
    analyses = sorted(analyses,key=lambda f:f.timestamp)
    timestamps = [f.timestamp for f in analyses]
    result = []
    for i, plan in enumerate(plans):
        end = plans[i+1].caption.start if i+1<len(plans) else video.duration
        frames = planner._sample_visible_frames(plan.caption.start,end,analyses,timestamps)
        widths = [planner.subject_width_limit(frames)]
        key = plan.primary_span[0] if plan.primary_span else None
        hero = plan.design_intensity == 'HERO' and key is not None
        if hero:
            widths.append(planner.subject_width_limit(frames, facing_side_only=False))
        chosen = plan
        accepted = False
        for width in dict.fromkeys(widths):
            if width is None:
                continue
            width -= 2*shadow_padding(style)
            fitted = _fit_redline_block(plan,video,style,layout,composition,max_width=width)
            ratio = min((a.scale/b.scale for a,b in zip(fitted.resolved_word_styles,
                        plan.resolved_word_styles)), default=1.)
            readable = all(style.font_size*w.scale >= 24 for w in fitted.resolved_word_styles)
            floor = min(MIN_HERO_DISPLAY_SCALE, plan.resolved_word_styles[key].scale) if hero else 0.
            if ratio < .55 or not readable or (hero and fitted.resolved_word_styles[key].scale < floor):
                continue
            # Opposite-side width is an option only when it actually yields an
            # existing face-safe candidate. Occupancy/scoring still run later.
            if hero:
                from src._4_layout.layout import LayoutEngine
                size = LayoutEngine(video,style,layout,composition_policy=composition).measure_dynamic_caption(fitted)
                if not planner._subject_candidates(size, frames):
                    continue
            chosen = fitted
            accepted = True
            break
        if hero and not accepted and 'redline:hero-size-safe-fallback' not in plan.prominence_reasons:
            chosen = replace(plan, prominence_reasons=(*plan.prominence_reasons,
                                                       'redline:hero-size-safe-fallback'))
        result.append(chosen)
    return result
