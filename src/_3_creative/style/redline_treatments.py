"""Bounded manual Redline grammar; no genre, inference or pixel geometry."""
from dataclasses import replace
from math import floor
from src.core.models import ResolvedCaptionLine, ResolvedWordStyle
from src.core.caption_rows import group_caption_rows
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.phrase_prominence import clean_token


# High phrase scores can come from surrounding context. Generic narration
# should not consume the rarer hero tier solely because it is a long word.
HERO_CONTEXT_ONLY = frozenset({'represents', 'represent', 'becoming', 'becomes',
                               'specific', 'realized', 'realize'})


def compile_redline_treatments(plans, template):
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
        if intensity == 'HERO':
            composition = ('isolated_hero' if count == 1 else 'support_hero_stack'
                           if key in (0, count-1) else 'hero_sandwich')
        elif intensity == 'ACCENT' and count >= 4:
            composition = 'asymmetric_stack'
        elif intensity == 'ACCENT' and count == 3:
            composition = 'support_hero_stack'
        rows = group_caption_rows(tuple(range(count)), (key,) if key is not None else (), composition)
        # Relative roles, never raw pixel sizes. Layer 4 fits their full footprint.
        support_scale = .58 if intensity == 'HERO' else .85 if intensity == 'ACCENT' else 1.
        key_scale = 3.1 if intensity == 'HERO' else 1.75
        # Hero scale itself carries emphasis; red remains selective. Quantified
        # hero claims retain red, while other major beats land in white.
        key_color = (palette.primary if intensity == 'HERO' and key is not None
                     and not any(ch.isdigit() for ch in plan.caption.words[key].text)
                     else palette.accent)
        roles = tuple(ResolvedWordStyle(hero if k == key else body,
                      key_scale if k == key else support_scale,
                      key_color if k == key else palette.primary) for k in range(count))
        # Inline builds retain ordinary measured wrapping. Authored multi-row
        # treatments cover every speech word in order, including all support.
        lines = tuple(ResolvedCaptionLine(row[0], row[-1]+1, body, hero,
                      support_scale, key_scale, palette.primary, key_color,
                      ('left' if r % 2 == 0 else 'right') if composition == 'asymmetric_stack' else 'center')
                      for r, row in enumerate(rows) if row) if composition != 'inline_build' else ()
        result.append(replace(plan, resolved_lines=lines, resolved_word_styles=roles,
                              design_intensity=intensity, design_composition=composition,
                              prominence_reasons=(*plan.prominence_reasons, 'redline:'+intensity.lower())))
    return result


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
