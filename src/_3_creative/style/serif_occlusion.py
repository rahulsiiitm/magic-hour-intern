"""Compile whole-headline occlusion independently of accepted placement.

Intersection with a body is intentional. Geometry is already approved and is
never moved here. Mask continuity is checked before the immutable plan is sealed.
"""
from dataclasses import replace

from src._3_creative.placement.occlusion_policy import TemporalMaskProvider, iter_dense_masks, MAX_DROPOUT_FRAMES
from .serif_subject import MIN_CONFIDENCE


def compile_headline_occlusion(states, plans, video, analyses, subject_records=None):
    fps = max(30, round(video.fps))
    provider = TemporalMaskProvider(analyses, output_width=video.width,
        output_height=video.height, mask_kind="person", min_confidence=MIN_CONFIDENCE)
    blocks = []
    for i, plan in enumerate(plans):
        if plan.design_intensity != "HEADLINE":
            continue
        end = plans[i+1].caption.start if i+1 < len(plans) else video.duration
        group = [s for s in states if plan.caption.start <= s.start < end]
        fonts = {r.primary_font_path for r in plan.resolved_lines if r.reveal_at_block_start}
        rows = tuple((s.start, tuple(j for j,w in enumerate(s.rendered_words)
                                   if w.resolved_font_path in fonts)) for s in group)
        if not rows or not any(indices for _,indices in rows):
            continue
        start, finish = group[0].start, group[-1].end
        mode = "BEHIND_SUBJECT"
        # Use exactly the execution mask clock/retention. Long gaps fail the
        # whole block; they never turn a previously approved word foreground.
        try:
            _,_,masks = iter_dense_masks(provider, [], replace(video,fps=fps,duration=finish),
                max_fps=fps, active_intervals=[(start,finish)], require_continuity=True)
            for _ in masks:
                pass
        except ValueError:
            mode = "FOREGROUND"
        if not any(
                r['start']==start and r['reason']=='approved' and r.get('occlusion_allowed',False)
                for r in (subject_records or ())):
            mode = "FOREGROUND"
        blocks.append(dict(start=start,end=finish,mode=mode,states=rows))
    return dict(behind_subject=any(b['mode']=="BEHIND_SUBJECT" for b in blocks),
        headline_blocks=tuple(blocks), frame_analyses=[replace(f,foreground_map=f.person_map,
            clutter_map=None,motion_map=None,gray_map=None,text_gray_map=None,chroma=None,face_map=None,
            face_boxes=(),product_map=None,product_boxes=()) for f in analyses],
        mask_dilate=2,mask_blur=5, headline_mask_min_confidence=MIN_CONFIDENCE,
        headline_mask_max_dropout_frames=MAX_DROPOUT_FRAMES)
