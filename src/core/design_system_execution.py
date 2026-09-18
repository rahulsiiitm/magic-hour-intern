"""Evaluation orchestration across L3 intent and the existing L4/L5 contracts."""
from dataclasses import asdict
import json
from itertools import groupby

from src._3_creative.design_systems.contracts import PresentationMode
from src._3_creative.design_systems.resolver import resolve_beats, select_placement
from src._4_layout.design_system_layout import compile_beat_layout, design_style
from src.core.models import PlacementPlan, SubtitleState


def execute_design_system(plans, policy, video, layout, *, analyses=()):
    cuts = tuple(f.timestamp for f in analyses if f.scene_cut)
    beats = resolve_beats(plans, policy, duration=video.duration,
                          narrow=video.height > video.width, scene_cuts=cuts)
    covered = {(b.caption_index, i) for b in beats for i in b.visible_words}
    expected = {(ci, i) for ci, plan in enumerate(plans) for i in range(len(plan.caption.words))}
    if covered != expected:
        raise ValueError("DesignSystem display states lost source word coverage")
    if any(a.end > b.start + 1e-8 for a, b in zip(beats, beats[1:])):
        raise ValueError("DesignSystem states overlap across source captions")
    states, placements, records = [], [], []
    for _, group in groupby(beats, key=lambda b: b.segment_index):
        group = list(group)
        first = group[0]
        plan = plans[first.caption_index]
        engine, candidates, boxes, rows = compile_beat_layout(plan, first, policy, video, layout)
        placement, scores = select_placement(candidates, analyses, video, policy,
            start=first.start, end=group[-1].end, composition=first.composition)
        positioned = engine.position_caption_snapshot(plan, placement)
        placements.append(PlacementPlan(plan, placement, scores=scores,
            display_start=first.start, display_end=group[-1].end,
            change_reason='design-system-evaluation', candidate_anchors=tuple(p.name for p in candidates)))
        for beat in group:
            visible = [rw for i, rw in positioned if i in beat.visible_words]
            states.append(SubtitleState(visible, beat.start, beat.end,
                visual_style=engine.style,
                background_color='#000000' if policy.presentation_mode is PresentationMode.TYPOGRAPHIC_INTERSTITIAL else None))
            records.append({**asdict(beat), 'text': ' '.join(w.text for w in visible),
                'placement': placement.name, 'base_xy': [placement.x, placement.y],
                'visual_bbox': boxes[placement.name], 'rows': rows,
                'font_size': engine.style.font_size,
                'presentation_mode': policy.presentation_mode.value,
                'primary_span': plan.primary_span, 'keyword_spans': plan.keyword_spans})
    return states, placements, dict(policy=json.loads(policy.to_json()), states=records), design_style(policy, video)
