"""Bounded fitting of authored rows using the canonical layout measurement."""
from dataclasses import replace
from itertools import combinations
from src.core.models import ResolvedCaptionLine


def fit_resolved_caption(plan, video, style, layout, composition, *, allow_reflow=False, max_width=None):
    """Fit one complete mixed-role block, preserving its relative hierarchy.

    No positioning or rendering occurs here. The measured cap is resolved
    before placement; final ink/effect containment still requires approval.
    """
    from .layout import LayoutEngine
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    if max_width is not None:
        engine.area_width = min(engine.area_width, max(1, int(max_width)))
    result = plan
    def fit_factor(candidate):
        width, height = engine.measure_dynamic_caption(candidate)
        return min(1., engine.area_width / max(1., width),
                   (video.height - 2 * layout.margin_y) / max(1., height))
    # Preserve authored grammar when it fits. Re-group complete ordered runs
    # before shrinking long support rows into unreadable miniature text.
    if allow_reflow and plan.resolved_word_styles and fit_factor(plan) < .88:
        from .._3_creative.typography.display_text import format_display_tokens
        tokens = format_display_tokens([w.text for w in plan.caption.words])
        n = len(tokens)
        boundaries = [i for i in range(1, n) if tokens[i].space_before]
        current_depth = len(plan.resolved_lines) or 1
        best_score = fit_factor(plan)
        for depth in range(2, min(layout.max_lines, n) + 1):
            for cuts in combinations(boundaries, depth - 1):
                limits = (0, *cuts, n)
                rows = []
                for start, end in zip(limits, limits[1:]):
                    role = plan.resolved_word_styles[start]
                    authored = next((row for row in plan.resolved_lines if start in row.indices), None)
                    rows.append(replace(authored, word_start=start, word_end=end) if authored else
                        ResolvedCaptionLine(start, end, role.font_path, role.font_path,
                                            role.scale, role.scale, role.color, role.color, 'center'))
                candidate = replace(plan, resolved_lines=tuple(rows))
                # Additional rows must buy real legibility; fewer rows win ties.
                score = fit_factor(candidate) - .035 * max(0, depth - current_depth)
                if score > best_score + .01:
                    best_score, result = score, candidate
    for _ in range(4):
        width, height = engine.measure_dynamic_caption(result)
        factor = min(1., engine.area_width / max(1., width),
                     (video.height - 2 * layout.margin_y) / max(1., height))
        if factor >= 1.:
            break
        factor *= .99  # account for integer glyph and support-edge rounding
        result = replace(result,
            resolved_lines=tuple(replace(row, primary_scale=row.primary_scale * factor,
                                         keyword_scale=row.keyword_scale * factor)
                                 for row in result.resolved_lines),
            resolved_word_styles=tuple(replace(word, scale=word.scale * factor)
                                      for word in result.resolved_word_styles))
    return result
