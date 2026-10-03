"""Uniform manual stack identity; no semantic emphasis or genre selection."""
from dataclasses import replace

from src.core.models import ExpressionType
from src._4_layout.balanced_stack import measure_balanced_stack


def compile_stacked_treatments(plans, template, style, layout, video):
    from ..typography.typography import FONT_REGISTRY
    if style.font_path != str(FONT_REGISTRY[template.preset.primary_font].path):
        raise ValueError("Stack planning requires template-authoritative resolved typography")
    result = []
    for plan in plans:
        neutral = replace(plan,primary_span=(),keyword_spans=(),keyword_indices=(),
                          v3_hero_index=None,hero_emphasis_index=None,
                          confident_emphasis_index=None,semantic_font_roles=(),
                          expression_types=(ExpressionType.NONE,)*len(plan.caption.words),
                          emphasis_intent=None,treatment_plan=None,
                          resolved_lines=(),resolved_word_styles=())
        lines,roles = measure_balanced_stack(neutral,video,style,layout,template.composition,
                                            scale=3.4,max_height_ratio=.46 if video.height>video.width else .54)
        result.append(replace(neutral,resolved_lines=lines,resolved_word_styles=roles,
                              design_intensity='',design_composition='balanced_stack',
                              prominence_reasons=(*plan.prominence_reasons,'stack:resolved')))
    return result
