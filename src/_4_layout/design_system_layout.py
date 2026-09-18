"""Compile editorial intent with the existing LayoutEngine and glyph metrics."""
from __future__ import annotations

from dataclasses import replace

from src.core.models import (CaptionPlan, LayoutConfig, Placement, ResolvedCaptionLine,
                             ResolvedWordStyle, StyleConfig, VideoInfo)
from src._3_creative.design_systems.contracts import (
    CompositionIntent as C, CreativePolicy, EditorialBeat, EvaluationRegion, VisualRole as R,
)
from src._3_creative.typography.typography import FONT_REGISTRY, FontPair
from src._3_creative.style.styles import resolve_style_fonts
from .layout import LayoutEngine


def design_style(policy: CreativePolicy, video: VideoInfo) -> StyleConfig:
    typography = policy.design_system.typography
    # Same pixel density across formats; role ratios remain untouched by fitting.
    return resolve_style_fonts(StyleConfig(
        font_pair=FontPair(policy.design_system.id, policy.design_system.family,
                           typography.body_font, typography.hero_font),
        font_size=max(12, round(video.height*.12)), style_v3=True,
        font_color=policy.palette.primary, highlight_color=policy.palette.accent,
        uppercase=True, outline_width=0, shadow_offset=1, shadow_blur=1.,
        shadow_color='#000000', white_glow_enabled=False,
        enable_animation=False, caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=0, highlight_reveal_duration_ms=0,
        highlight_reveal_scale_start=1., opening_fade_duration_ms=0,
        perceptual_word_offset_ms=0, word_reveal_delay_ms=0,
    ))


def _rows(beat: EditorialBeat) -> tuple[tuple[int, ...], ...]:
    words = beat.segment_words
    heroes = [p.word_index for p in beat.presentation if p.role in (R.HERO, R.MEGA)]
    intent = beat.composition
    if intent is C.VERTICAL_BUILD:
        return tuple((i,) for i in words)
    if intent in (C.SUPPORT_HERO_STACK, C.HERO_SANDWICH) and heroes:
        return tuple(row for row in (tuple(i for i in words if i < heroes[0]),
                                    tuple(i for i in words if heroes[0] <= i <= heroes[-1]),
                                    tuple(i for i in words if i > heroes[-1])) if row)
    if intent is C.ASYMMETRIC_STACK:
        split = words.index(heroes[0]) if heroes and heroes[0] != words[0] else max(1, len(words)//2)
        return words[:split], words[split:]
    return (words,)


def compile_beat_layout(plan: CaptionPlan, beat: EditorialBeat, policy: CreativePolicy,
                        video: VideoInfo, layout: LayoutConfig):
    """Fit complete phrase slots once; progressive states never move the anchor."""
    style = design_style(policy, video)
    typography = policy.design_system.typography
    presentations = {p.word_index: p for p in beat.presentation}
    word_styles = tuple(ResolvedWordStyle(
        str(FONT_REGISTRY[typography.hero_font if i in presentations and presentations[i].role in (R.HERO, R.MEGA)
                          else typography.body_font].path),
        typography.scale(presentations[i].role) if i in presentations else 1.,
        policy.palette.accent if i in presentations and presentations[i].accent else policy.palette.primary,
    ) for i in range(len(plan.caption.words)))
    rows = _rows(beat)
    resolved = tuple(ResolvedCaptionLine(row[0], row[-1]+1, style.font_path,
                         style.editorial_font_path, 1., 1., policy.palette.primary,
                         policy.palette.accent,
                         'left' if beat.composition is C.ASYMMETRIC_STACK and ri%2 == 0 else
                         'right' if beat.composition is C.ASYMMETRIC_STACK else 'center')
                     for ri, row in enumerate(rows))
    # Honor supplied platform margins as well as the standard geometry safe area.
    safe_layout = replace(layout, margin_x=max(layout.margin_x, round(video.width*.08)),
                          margin_y=max(layout.margin_y, round(video.height*.12)),
                          max_lines=max(layout.max_lines, len(rows)))
    available_w = video.width - 2*safe_layout.margin_x
    available_h = video.height - 2*safe_layout.margin_y
    if min(available_w, available_h) <= 0:
        raise ValueError("Configured safe margins leave no renderable area")
    region_width = min(available_w, video.width * (.68 if beat.composition in
                       (C.COMPACT_PHRASE, C.INLINE_ACCENT) else .48))
    region_height = min(available_h, video.height*.62)
    for _ in range(32):
        engine = LayoutEngine(video, style, safe_layout, resolved_lines=resolved,
                              resolved_word_styles=word_styles)
        width, height = engine.measure_dynamic_caption(plan)
        if width <= region_width and height <= region_height:
            break
        size = int(style.font_size * min(region_width/width, region_height/height) * .97)
        if size < 10:
            raise ValueError("Editorial phrase cannot fit at a readable font size")
        style = replace(style, font_size=min(style.font_size-1, size))
    else:
        raise ValueError("Editorial geometry failed to converge")
    candidates = []
    boxes = {}
    for region in policy.allowed_placements:
        name = region.value
        x = (safe_layout.margin_x if name.endswith('left') else
             video.width-safe_layout.margin_x-width if name.endswith('right') else (video.width-width)//2)
        y = (safe_layout.margin_y if name.startswith('upper') else (video.height-height)//2)
        placement = Placement(name, x, y, width, height)
        bbox = engine.measure_final_visual_bbox(plan, placement)
        mx, my = safe_layout.margin_x, safe_layout.margin_y
        dx = max(0, mx-bbox[0]) - max(0, bbox[2]-(video.width-mx))
        dy = max(0, my-bbox[1]) - max(0, bbox[3]-(video.height-my))
        placement = replace(placement, x=placement.x+dx, y=placement.y+dy)
        bbox = engine.measure_final_visual_bbox(plan, placement)
        if not (mx <= bbox[0] < bbox[2] <= video.width-mx and my <= bbox[1] < bbox[3] <= video.height-my):
            raise ValueError("Editorial ink violates configured frame containment")
        candidates.append(placement)
        boxes[name] = bbox
    return engine, candidates, boxes, rows
