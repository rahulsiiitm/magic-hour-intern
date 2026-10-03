"""Manual handwritten/display contrast, compiled before measured execution."""
from dataclasses import replace
from math import floor

from src.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.phrase_prominence import clean_token


def compile_handwritten_treatments(plans, template):
    palette = resolve_palette(template.palette_id)
    support = str(FONT_REGISTRY[template.preset.primary_font].path)
    display = str(FONT_REGISTRY[template.preset.hero_font].path)
    # Phrase scores include context: generic connective narration should not
    # spend the rare large-word budget merely because it is a long token.
    contextual = {'represents', 'represent', 'becoming', 'becomes', 'specific', 'realized', 'realize'}
    eligible = sorted((i for i, p in enumerate(plans) if p.primary_span
                       and p.hero_score >= template.hero_threshold
                       and clean_token(p.caption.words[p.primary_span[0]].text) not in contextual),
                      key=lambda i: (-plans[i].hero_score, i))
    heroes = []
    for i in eligible:
        if len(heroes) >= floor(len(plans) * template.hero_fraction):
            break
        if all(abs(i-j) > 1 and abs(plans[i].caption.start-plans[j].caption.start)
               >= template.hero_gap_seconds for j in heroes):
            heroes.append(i)
    result = []
    for i, plan in enumerate(plans):
        key = plan.primary_span[0] if plan.primary_span else None
        count = len(plan.caption.words)
        intensity = 'HERO' if i in heroes else 'ACCENT' if key is not None else 'BASE'
        composition = 'support_phrase'
        rows = ()
        if key is not None:
            if count == 1:
                composition = 'isolated_hero'
            elif count <= 2:
                composition = 'support_beside_hero'
            elif key == count-1:
                composition = 'support_above_hero'
                rows = (tuple(range(key)), (key,))
            elif key == 0:
                composition = 'hero_leading_support'
                rows = ((key,), tuple(range(1, count)))
            elif intensity == 'HERO':
                composition = 'support_hero_support'
                rows = (tuple(range(key)), (key,), tuple(range(key+1, count)))
            else:
                composition = 'two_line_support_hero'
                rows = (tuple(range(key)), tuple(range(key, count)))
        # Authored relative roles, not absolute font sizes. The full accumulated
        # phrase is measured once; fitting may reduce it, never inflate it.
        support_scale = .78 if key is not None else .95
        key_scale = 3.25 if intensity == 'HERO' else 2.1
        roles = tuple(ResolvedWordStyle(display if k == key else support,
                      key_scale if k == key else support_scale,
                      palette.accent if k == key else palette.primary) for k in range(count))
        lines = tuple(ResolvedCaptionLine(row[0], row[-1]+1, support, display,
                      support_scale, key_scale, palette.primary, palette.accent, 'left')
                      for row in rows if row)
        result.append(replace(plan, resolved_lines=lines, resolved_word_styles=roles,
                              design_intensity=intensity, design_composition=composition,
                              prominence_reasons=(*plan.prominence_reasons,
                                                  'handwritten:'+intensity.lower())))
    return result
