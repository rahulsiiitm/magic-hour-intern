"""Bounded handwritten body / rare script-beat grammar, before finalization."""
from dataclasses import dataclass, replace
from math import floor
import re
from typing import NamedTuple
from collections import Counter

from src.core.models import ExpressionType, ResolvedCaptionLine, ResolvedWordStyle
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.phrase_prominence import (
    clean_token, STOPWORDS, EMOTIONAL_CUES, CONTRAST_CUES, TECHNICAL_CUES,
    generate_phrase_candidates, is_numeric_token,
)
from ..semantics.semantic_rules import EMPHASIS_WORDS, TONE_ALIASES
from ..semantics.creative_profile import EMOTIONAL_WORDS
from ..planning.caption_analysis import V3_HERO_REJECT, WEAK_EMPHASIS_WORDS
from ..planning.caption_treatment_director import _extract_numeric_spec


class _RankedFocus(NamedTuple):
    score: float
    span: tuple[int, ...]
    reasons: tuple[str, ...]
    semantic_score: float
    structural_score: float
    acoustic_score: float
    hero_eligible: bool
    semantic_span: tuple[int, ...]


@dataclass(frozen=True)
class _MeaningfulSpan:
    """Transient ranking evidence, never a second plan or rendering contract."""
    span: tuple[int, ...]
    semantic_score: float
    structural_score: float
    hero_eligible: bool
    reasons: tuple[str, ...]


def _semantic_cue(token):
    return (token in EMOTIONAL_CUES or token in CONTRAST_CUES
            or TONE_ALIASES.get(token,token) in EMPHASIS_WORDS)


def _meaningful_spans(plan, topics=()):
    words = plan.caption.words
    tokens = [clean_token(w.text) for w in words]
    excluded = STOPWORDS | WEAK_EMPHASIS_WORDS | V3_HERO_REJECT
    content = [k for k,t in enumerate(tokens) if t not in excluded]
    contextual = any(_semantic_cue(t) or t in TECHNICAL_CUES for t in tokens)
    spans = []
    # Shared extraction runs WITHOUT combined prominence: acoustic-selected
    # token metadata must not manufacture semantic phrase eligibility.
    for c in generate_phrase_candidates(words):
        if (not 1 < len(c.span) <= 3
            or any(words[k].text.endswith((',', ':', ';', '.', '!', '?')) for k in c.span[:-1])):
            continue
        if c.pattern in ('idiom_action','quantified_comparative',
                         'numeric_magnitude_2','numeric_magnitude_3',
                         'hardware_model_2','hardware_model_3'):
            spans.append(_MeaningfulSpan(c.span,12.,3.,len(c.span)<=2,
                ('structural-unit',c.pattern)))
        elif c.pattern.startswith('content_compound') and c.base_score >= 10.:
            spans.append(_MeaningfulSpan(c.span,10.5,2.,False,
                ('domain-meaning',*c.reasons)))
    # Preserve written lexical compounds and split canonical hyphen tokens.
    # This is syntax, not a list of favored concepts; speech is never rewritten.
    for k,w in enumerate(words):
        if re.search(r'\w[-\u2013]\w',w.text):
            spans.append(_MeaningfulSpan((k,),11.,2.,False,('lexical-compound',)))
        if k+1<len(words) and words[k+1].text.lstrip().startswith(('-', '\u2013')):
            spans.append(_MeaningfulSpan((k,k+1),11.,2.,False,('split-lexical-compound',)))
        if k+1>=len(words):
            continue
        # Bounded productive verb+particle grammar. It establishes an action
        # unit, not inferred emotional stakes; it cannot alone earn script HERO.
        if (not words[k].text.endswith((',', ':', ';', '.', '!', '?'))
            and tokens[k].endswith(('ed','ing')) and len(tokens[k])>4
            and tokens[k+1] in {'away','back','out','off','up','down','through','apart','over'}):
            spans.append(_MeaningfulSpan((k,k+1),11.,2.,False,('verb-particle-unit',)))
        # Mid-clause proper-name pairs retain their full spelling, including
        # words otherwise suppressed in isolation. No generic adjacent-noun boost.
        raw=[x.text.strip('.,!?:;"\'()[]{}') for x in words[k:k+2]]
        if (k>0 and tokens[k] not in excluded and all(len(t)>=3 and t.istitle() for t in raw)
            and not words[k].text.endswith(('.', '!', '?'))):
            spans.append(_MeaningfulSpan((k,k+1),10.,2.,False,('named-unit',)))
    quantity, matched = _extract_numeric_spec(' '.join(w.text for w in words))
    if quantity is not None:
        length=min(len(matched.split()),2,len(words)-quantity)
        spans.append(_MeaningfulSpan(tuple(range(quantity,quantity+length)),11.,3.,False,
            ('quantity-specification',)))
    for k,t in enumerate(tokens):
        if t in excluded:
            continue
        # A comma-delimited terminal question tail is discourse, unless the
        # token itself carries explicit semantic stakes/contrast evidence.
        tag = k==len(words)-1 and k>0 and words[k-1].text.endswith(',') and words[k].text.endswith('?')
        strong = _semantic_cue(t)
        contrast = (ExpressionType.CONTRAST_REVEAL in plan.expression_types
                    and k<len(plan.expression_types)
                    and plan.expression_types[k]==ExpressionType.CONTENT_KEYWORD)
        recurring = t in topics and len(content)>=2 and contextual and not tag
        emotional = t in EMOTIONAL_WORDS
        technical = (t in TECHNICAL_CUES or t.removesuffix('s') in TECHNICAL_CUES) and t in topics
        if not (strong or contrast or recurring or emotional or technical or is_numeric_token(t)):
            continue
        semantic = 12. if strong else 11. if is_numeric_token(t) else 10. if contrast or emotional or recurring or technical else 0.
        structural = 1. if contrast or recurring else 0.
        reason = ('explicit-semantic-cue' if strong else 'contrast-target' if contrast else
                  'contextual-topic' if recurring else 'emotional-concept' if emotional else
                  'domain-term' if technical else 'quantity')
        # Negation makes a correction/continuity cue meaningful without borrowing
        # an inherited combined phrase score. It does not rewrite visual scope.
        if strong and any(x in {'not','no','never'} for x in tokens[max(0,k-2):k]):
            structural += 2.
        spans.append(_MeaningfulSpan((k,),semantic,structural,strong,(reason,)))
    return spans


def _focus_candidates(plan, acoustic, topics=()):
    """Meaningful spans first; pure acoustic corroboration second; tiers last."""
    result = []
    for c in _meaningful_spans(plan,topics):
        # Read the dedicated field, never the semantic/acoustic/phrase aggregate.
        signal = max((getattr(acoustic[k],'acoustic_score',0.) for k in c.span
                      if k<len(acoustic)),default=0.)
        acoustic_bonus = 2. if signal>=.53 else 0.
        cadence = 1. if c.span[-1]==len(plan.caption.words)-1 else 0.
        score = c.semantic_score+c.structural_score+cadence+acoustic_bonus
        visual = c.span
        # A recognized idiom with an explicit focal cue can keep its full
        # semantic context while exposing only that cue. Lexical/domain/action
        # units stay intact: their component tokens do not carry the same meaning.
        if 'idiom_action' in c.reasons:
            focal = [k for k in c.span if _semantic_cue(clean_token(plan.caption.words[k].text))]
            if focal:
                visual = (focal[-1],)
        hero_eligible = c.hero_eligible or ('idiom_action' in c.reasons and len(visual)<=2)
        if not hero_eligible:
            score = min(score,14.)
        evidence = (*c.reasons,
            'semantic-phrase:'+ ' '.join(plan.caption.words[k].text for k in c.span),
            f'semantic-score:{c.semantic_score:g}',
            f'structural-score:{c.structural_score+cadence:g}',
            f'acoustic-score:{signal:.3f}',
            *(('acoustic-support',) if acoustic_bonus else ()))
        result.append(_RankedFocus(score,visual,evidence,c.semantic_score,
                                   c.structural_score+cadence,signal,hero_eligible,c.span))
    return result


def compile_handwritten_treatments(plans, template, *, word_prominence=None,
                                   style=None, layout=None, video_info=None):
    palette = resolve_palette(template.palette_id)
    body = str(FONT_REGISTRY[template.preset.primary_font].path)
    script = str(FONT_REGISTRY[template.preset.hero_font].path)
    frequency = Counter(t for p in plans for t in {clean_token(w.text) for w in p.caption.words})
    topics = {t for t,n in frequency.items() if n >= 2 and t not in STOPWORDS | V3_HERO_REJECT}
    candidates = []
    for i, plan in enumerate(plans):
        acoustic = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
        choices = _focus_candidates(plan, acoustic, topics)
        candidates.append(max(choices, key=lambda c: (c.score,c.semantic_score,c.structural_score,c.span[-1])) if choices else None)
    selected, heroes = set(), set()
    eligible = sorted((i for i, c in enumerate(candidates) if c and c[0] >= template.emphasis_threshold),
                      key=lambda i: (-candidates[i].score,-candidates[i].semantic_score,
                                     -candidates[i].structural_score,i))
    for i in eligible:
        if len(selected) >= floor(len(plans)*template.emphasis_fraction):
            break
        if any(abs(i-j) <= 1 or abs(plans[i].caption.start-plans[j].caption.start)
               < template.emphasis_gap_seconds for j in selected):
            continue
        selected.add(i)
        if (candidates[i].hero_eligible and candidates[i][0] >= template.hero_threshold
            and len(heroes) < floor(len(plans)*template.hero_fraction)
            and all(abs(i-j)>1 and abs(plans[i].caption.start-plans[j].caption.start)
                    >= template.hero_gap_seconds for j in heroes)):
            heroes.add(i)
    result = []
    for i, plan in enumerate(plans):
        span = candidates[i][1] if i in selected else ()
        intensity = 'HERO' if i in heroes else 'ACCENT' if span else 'BASE'
        count = len(plan.caption.words)
        key = span[0] if span else None
        composition, rows = 'clean_inline', ()
        if span and intensity == 'HERO':
            if len(span) == count:
                composition = 'isolated_handwritten'
            elif key == 0:
                composition = 'handwritten_above_support'
            elif span[-1] == count-1:
                composition = 'handwritten_below_support'
            else:
                composition = 'handwritten_between_support'
            rows = tuple(row for row in (tuple(range(key)), span,
                         tuple(range(span[-1]+1, count))) if row)
        elif span and count >= 4:
            composition = 'clean_focal_rows'
            rows = tuple(row for row in (tuple(range(key)), tuple(range(key,count))) if row)
        body_scale = .95 if intensity == 'HERO' else 1.
        focus_scale = 2.3 * 1.08 if intensity == 'HERO' else 1.45
        focus_face = script if intensity == 'HERO' else body
        roles = tuple(ResolvedWordStyle(focus_face if k in span else body,
                      focus_scale if k in span else body_scale,
                      palette.accent if k in span else palette.primary) for k in range(count))
        lines = tuple(ResolvedCaptionLine(row[0], row[-1]+1, body, focus_face,
                      body_scale, focus_scale, palette.primary, palette.accent, 'center') for row in rows)
        compiled = replace(plan, primary_span=span, v3_hero_index=key,
            hero_emphasis_index=key, confident_emphasis_index=key,
            keyword_spans=(), keyword_indices=(), semantic_font_roles=(),
            expression_types=(ExpressionType.NONE,)*count, emphasis_intent=None, treatment_plan=None,
            hero_score=candidates[i][0] if candidates[i] else 0.,
            resolved_lines=lines, resolved_word_styles=roles,
            design_intensity=intensity, design_composition=composition,
            prominence_reasons=(*plan.prominence_reasons, 'handwritten:'+intensity.lower(),
                               *(candidates[i][2] if span else ())))
        if style is not None and layout is not None and video_info is not None:
            from src._4_layout.resolved_caption_fit import fit_resolved_caption
            required = tuple(b for b in (key, span[-1]+1 if span else None)
                             if b is not None and 0 < b < count) if intensity == 'HERO' else ()
            forbidden = tuple(range(span[0]+1,span[-1]+1)) if span else ()
            compiled = fit_resolved_caption(compiled,video_info,style,layout,template.composition,
                allow_reflow=True,required_breaks=required,forbidden_breaks=forbidden,balance_rows=True)
        result.append(compiled)
    return result


def fit_handwritten_subject_pockets(plans, planner, analyses, video, style, layout, composition):
    """Reflow measured complete groups near a face without sacrificing hierarchy.

    Uses the existing candidate/measurement path. If legible script cannot fit,
    keep the authored group for ordinary safe placement rather than shrinking
    it into body text. All decisions precede finalization.
    """
    from src._4_layout.resolved_caption_fit import fit_resolved_caption
    from src._4_layout.layout import LayoutEngine
    from ..typography.typography import shadow_padding
    frames = sorted(analyses,key=lambda f:f.timestamp)
    timestamps = [f.timestamp for f in frames]
    result = []
    for i,plan in enumerate(plans):
        end = plans[i+1].caption.start if i+1<len(plans) else video.duration
        sampled = planner._sample_visible_frames(plan.caption.start,end,frames,timestamps)
        widths = [planner.subject_width_limit(sampled),
                  planner.subject_width_limit(sampled,facing_side_only=False)]
        chosen = plan
        count = len(plan.caption.words)
        hero = plan.design_intensity == 'HERO'
        span = plan.primary_span
        breaks = tuple(b for b in (span[0],span[-1]+1) if 0<b<count) if hero and span else ()
        forbidden = tuple(range(span[0]+1,span[-1]+1)) if span else ()
        for width in dict.fromkeys(widths):
            if width is None:
                continue
            fitted = fit_resolved_caption(plan,video,style,layout,composition,
                max_width=max(1,width-2*shadow_padding(style)),allow_reflow=True,
                required_breaks=breaks,forbidden_breaks=forbidden,balance_rows=True)
            ratio = min((a.scale/b.scale for a,b in zip(fitted.resolved_word_styles,plan.resolved_word_styles)),default=1.)
            from src._4_layout.resolved_caption_fit import minimum_readable_font_size
            if ratio < .75 or any(round(style.font_size*w.scale) < minimum_readable_font_size(video)
                                 for w in fitted.resolved_word_styles):
                continue
            if hero and any(fitted.resolved_word_styles[k].scale < min(2.,plan.resolved_word_styles[k].scale) for k in span):
                continue
            size = LayoutEngine(video,style,layout,composition_policy=composition).measure_dynamic_caption(fitted)
            if not planner._subject_candidates(size,sampled):
                continue
            chosen = fitted
            break
        result.append(chosen)
    return result
