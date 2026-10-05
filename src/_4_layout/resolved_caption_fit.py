"""Bounded fitting of authored rows using the canonical layout measurement."""
from dataclasses import replace


def fit_resolved_caption(plan, video, style, layout, composition):
    """Fit one complete mixed-role block, preserving its relative hierarchy.

    No positioning or rendering occurs here. The measured cap is resolved
    before placement; final ink/effect containment still requires approval.
    """
    from .layout import LayoutEngine
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    result = plan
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
