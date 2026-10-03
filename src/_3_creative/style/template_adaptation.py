"""Deterministic manual adaptation before measurement and plan finalization."""
from dataclasses import replace
from math import floor

from src.core.models import ExpressionType
from ..planning.caption_analysis import V3_HERO_REJECT
from ..semantics.phrase_prominence import resolve_phrase_prominence, clean_token, STOPWORDS
from ..palette.palette_registry import resolve_palette


def apply_template_execution_settings(style, layout, template):
    """Resolve reusable palette/layout controls, never source-derived styling."""
    if template.palette_id is not None:
        palette = resolve_palette(template.palette_id)
        style = replace(style, font_color=palette.primary, highlight_color=palette.accent,
                        white_glow_color=palette.glow_rgb)
    if template.accent_active_only:
        style = replace(style, normal_scale=1.,
                        active_scale_delta=0., creative_accent_roles=(),
                        accent_active_only=True, opening_fade_duration_ms=0,
                        black_glow_enabled=False, optical_core_glow_enabled=False)
    if template.max_lines is not None:
        layout = replace(layout, max_lines=min(layout.max_lines, template.max_lines))
    return style, layout


def adapt_template_plans(plans, template, word_prominence=None):
    """Reuse semantic evidence with a video-wide calm emphasis budget.

    Ranking is category-neutral. Selection cannot change speech or timing.
    The strongest eligible phrases win; accents never occupy adjacent blocks.
    """
    if template.emphasis_threshold is None:
        return list(plans)
    ranked = resolve_phrase_prominence(plans, category=None, word_prominence=word_prominence,
        primary_threshold=template.emphasis_threshold, keyword_threshold=float("inf"))
    budget = floor(len(plans) * template.emphasis_fraction)
    eligible = sorted((i for i, p in enumerate(ranked) if p.primary_span
                       and p.hero_score >= template.emphasis_threshold),
                      key=lambda i: (-ranked[i].hero_score, i))
    selected = {}
    for i in eligible:
        if len(selected) >= budget:
            break
        if any(abs(i-j) <= 1 or abs(ranked[i].caption.start-ranked[j].caption.start)
               < template.emphasis_gap_seconds for j in selected):
            continue
        candidates = [k for k in ranked[i].primary_span
                      if clean_token(ranked[i].caption.words[k].text) not in STOPWORDS | V3_HERO_REJECT
                      and clean_token(ranked[i].caption.words[k].text) not in {"right", "clearly", "wow", "usually"}]
        if candidates:
            # Existing acoustic prominence breaks ties within a semantic span.
            scores = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
            selected[i] = max(candidates, key=lambda k: (
                getattr(scores[k], "score", 0.) if k < len(scores) else 0.,
                len(clean_token(ranked[i].caption.words[k].text)), -k))
    return [replace(p, primary_span=(selected[i],) if i in selected else (),
        keyword_spans=(), keyword_indices=(),
        v3_hero_index=selected.get(i), hero_emphasis_index=selected.get(i),
        confident_emphasis_index=selected.get(i), semantic_font_roles=(),
        expression_types=(ExpressionType.NONE,) * len(p.caption.words),
        emphasis_intent=None, treatment_plan=None,
        prominence_reasons=(*p.prominence_reasons,
            "template:accent-selected" if i in selected else "template:quiet-budget"))
        for i, p in enumerate(ranked)]
