"""Bounded subject-relative resolution before the manual plan is sealed.

Only headline words and their rail move. Existing measured support slots are
retained verbatim. The saved compositor regions protect foreground support.
"""
from dataclasses import replace
from math import ceil, floor

import cv2
import numpy as np

from src.core.models import OcclusionDecision
from src._1_understanding.vision import derive_upper_person_region
from src._3_creative.placement.occlusion_policy import TemporalMaskProvider
from src._4_layout.layout import LayoutEngine, approve_execution_geometry
from src._4_layout.text_measurement import measure_rendered_word_bounds
from src._5_render.renderer import SubtitleRenderer
from .readability import _relative_luma, _color_luma, MIN_POOR_CONTRAST_FRACTION


MIN_CONFIDENCE = .75
MAX_HIDDEN_GLYPHS = .30
MAX_HIDDEN_WORD = .40


def resolve_subject_regions(states, plans, video, style, layout, analyses, composition):
    """Resolve three authored candidates, otherwise preserve the safe block.

    Returns states, existing compositor kwargs, and concise approval diagnostics.
    Neither a new canonical object nor a new renderer is introduced.
    """
    # Establish the existing safe execution first. This also ensures the
    # independent support region starts from its approved historical geometry.
    states, _ = approve_execution_geometry(states, plans, video, style, layout)
    result = list(states)
    records, regions, decisions = [], [], []
    safe = LayoutEngine(video, style, layout, composition_policy=composition).constraints.safe_area
    provider = TemporalMaskProvider(analyses, output_width=video.width,
                                   output_height=video.height, mask_kind="person")
    renderer = SubtitleRenderer(video, style)
    frames = sorted(analyses, key=lambda f: f.timestamp)
    for i, plan in enumerate(plans):
        if plan.design_intensity != "HEADLINE":
            continue
        end = plans[i+1].caption.start if i+1 < len(plans) else video.duration
        indices = [j for j,s in enumerate(states) if plan.caption.start <= s.start < end]
        if not indices:
            continue
        block = [states[j] for j in indices]
        start, finish = block[0].start, block[-1].end
        record = dict(start=start, end=finish, composition="safe", reason="insufficient-evidence")
        records.append(record)
        if not frames:
            continue
        evidence = {min(range(len(frames)), key=lambda j: abs(frames[j].timestamp-t))
                    for t in (start, finish)}
        evidence.update(j for j,f in enumerate(frames) if start <= f.timestamp <= finish)
        sampled = [frames[j] for j in sorted(evidence)]
        if (any(not np.isfinite(f.person_confidence) or f.person_confidence < MIN_CONFIDENCE for f in sampled)
                or any(start < f.timestamp <= finish and f.scene_cut for f in sampled)
                or abs(sampled[0].timestamp-start) > 1.0
                or abs(sampled[-1].timestamp-finish) > 1.0):
            continue
        if any(not isinstance(f.gray_map,np.ndarray) or f.gray_map.ndim != 2
               or not f.gray_map.size for f in sampled):
            continue
        masks = [provider.mask_at(f.timestamp) for f in sampled]
        if any(m is None for m in masks):
            continue
        # An interpolation/temporal-smoothed mask can expose the union of two
        # samples at its threshold. Gate that envelope as well, not only the
        # endpoint masks, so moving silhouettes cannot hide most of a word.
        mask_envelope=np.maximum.reduce(masks)
        # Primary person = largest connected component of the middle sample.
        mask = masks[len(masks)//2]
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask >= 128).astype('uint8'))
        if count < 2:
            continue
        person = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        px, py, pw, ph, _ = person
        head_maps = [cv2.resize(f.face_map if isinstance(f.face_map,np.ndarray) and f.face_map.any()
                              else derive_upper_person_region(f.person_map),
                              (video.width,video.height)) for f in sampled]
        full = max(block, key=lambda s: len(s.rendered_words))
        # Resolved typography roles distinguish regions even when two speech
        # words share a timestamp. Never infer region membership from clocks.
        headline_fonts = {row.primary_font_path for row in plan.resolved_lines if row.reveal_at_block_start}
        support_fonts = {row.primary_font_path for row in plan.resolved_lines if not row.reveal_at_block_start}
        if headline_fonts & support_fonts:
            continue
        headline = [w for w in full.rendered_words if w.resolved_font_path in headline_fonts]
        if not headline or not full.decoration_lines:
            continue
        bounds = [measure_rendered_word_bounds(full.visual_style or style,w) for w in headline]
        left = min(b[0] for b in bounds)
        top = min(b[1] for b in bounds)
        right = max(b[2] for b in bounds)
        bottom = max(max(b[3] for b in bounds),max(d.y+d.thickness for d in full.decoration_lines))
        width, height = right-left, bottom-top
        face_bottom = max((np.where(h > 128)[0].max() for h in head_maps if (h > 128).any()), default=py)
        # A full-width rail keeps its measured horizontal alignment. Short
        # titles can sit beside the protected head, with the rail below it.
        # This avoids interpreting a conservative head/upper-body map as a
        # reason to place every title down on the subject's chest.
        side_y=face_bottom-height+.035*video.height
        candidates = (("shoulder",px+pw/2,face_bottom+.025*video.height),
                      ("subject-left",px-width/2+.05*pw,side_y),
                      ("subject-right",px+pw+width/2-.05*pw,side_y))
        accepted = None
        for name,cx,y in candidates:
            dx = round(np.clip(cx-width/2,safe.left+8,safe.right-width-8)-left)
            dy = round(y-top)
            moved = [replace(s,rendered_words=[replace(w,x=w.x+dx,y=w.y+dy) if w.resolved_font_path in headline_fonts else w
                                              for w in s.rendered_words],
                             decoration_lines=tuple(replace(d,y=d.y+dy)
                                                    for d in s.decoration_lines)) for s in block]
            title = replace(full,rendered_words=[replace(w,x=w.x+dx,y=w.y+dy,opacity=1.) for w in headline],
                            decoration_lines=())
            shifted = [measure_rendered_word_bounds(title.visual_style or style,w) for w in title.rendered_words]
            x0 = floor(min(min(b[0] for b in shifted),min(d.x1 for d in moved[-1].decoration_lines)))-8
            x1 = ceil(max(max(b[2] for b in shifted),max(d.x2 for d in moved[-1].decoration_lines)))+8
            y0,y1 = floor(top+dy)-8,ceil(bottom+dy)+8
            support_top = min((measure_rendered_word_bounds(full.visual_style or style,w)[1]
                               for w in full.rendered_words if w.resolved_font_path not in headline_fonts), default=video.height)
            if (x0 < safe.left or x1 > safe.right or y0 < safe.top or y1 > safe.bottom
                    or y1 > min(.65*video.height,support_top-16)):
                continue
            # Measure visible actual glyph alpha, not the empty title rectangle.
            _,glyphs = renderer.render_layers(title)
            alpha = np.asarray(glyphs.getchannel('A'),dtype=float)/255
            ink = alpha.sum()
            if ink <= 0:
                continue
            hidden = []
            rejected = False
            envelope_coverage=alpha*(mask_envelope/255)
            if envelope_coverage.sum()/ink > MAX_HIDDEN_GLYPHS:
                continue
            for bx0,by0,bx1,by1 in shifted:
                sl=np.s_[max(0,floor(by0)):ceil(by1),max(0,floor(bx0)):ceil(bx1)]
                if envelope_coverage[sl].sum()/max(1,alpha[sl].sum()) > MAX_HIDDEN_WORD:
                    rejected=True; break
            if rejected:
                continue
            for f,m,h in zip(sampled,masks,head_maps):
                coverage = alpha*(m/255)
                fraction = float(coverage.sum()/ink)
                hidden.append(fraction)
                if fraction > MAX_HIDDEN_GLYPHS or (alpha*(h/255)).sum()/ink > .01:
                    rejected=True; break
                # Rail itself may not cross protected facial pixels either.
                if any(h[max(0,d.y-d.thickness):d.y+d.thickness+1,d.x1:d.x2].any()
                       for d in moved[-1].decoration_lines):
                    rejected=True; break
                if isinstance(f.product_map,np.ndarray) and f.product_map.any():
                    objects=cv2.resize(f.product_map,(video.width,video.height))
                    if (alpha*(objects/255)).sum()/ink > .02:
                        rejected=True; break
                for bx0,by0,bx1,by1 in shifted:
                    sl=np.s_[max(0,floor(by0)):ceil(by1),max(0,floor(bx0)):ceil(bx1)]
                    if coverage[sl].sum()/max(1,alpha[sl].sum()) > MAX_HIDDEN_WORD:
                        rejected=True; break
                # Evaluate the approved text color on visible pixels using the
                # existing readability math. Do not restyle quiet support to
                # rescue a new editorial position; retain the safe block instead.
                if not isinstance(f.gray_map,np.ndarray):
                    rejected=True; break
                gray=cv2.resize(f.gray_map,(video.width,video.height))
                visible=alpha*(1-m/255)
                background=_relative_luma(gray)
                foreground=_color_luma(headline[0].resolved_color or style.font_color)
                contrast=(np.maximum(background,foreground)+.05)/(np.minimum(background,foreground)+.05)
                policy=style.visual_style_plan.contrast_policy if style.visual_style_plan else None
                target=policy.target_contrast_ratio if policy else 4.5
                if (visible*(contrast<target)).sum()/max(1,visible.sum()) > MIN_POOR_CONTRAST_FRACTION:
                    rejected=True; break
            if rejected:
                continue
            approved, corrections = approve_execution_geometry(moved,[plan],video,style,layout)
            if any(c['scale'] < .999 or c['dx'] or c['dy'] for c in corrections):
                continue
            accepted=(approved,(start,finish,x0,y0,x1,y1),max(hidden),name)
            break
        if accepted is None:
            record['reason']='visibility-face-containment-or-readability'
            continue
        approved,region,hidden,name=accepted
        for j,s in zip(indices,approved):
            result[j]=s
        # The clip is applied after temporal smoothing; support is never masked.
        regions.append(region)
        decisions.append(OcclusionDecision(plan,True,hidden,hidden,'approved-subject-region'))
        record.update(composition=name,reason='approved',hidden_fraction=hidden,region=region)
    compositor = {}
    if regions:
        compositor=dict(behind_subject=True,frame_analyses=[replace(f,foreground_map=f.person_map,
                        clutter_map=None,motion_map=None,gray_map=None,chroma=None,face_map=None,
                        face_boxes=(),product_map=None,product_boxes=()) for f in frames],
                        occlusion_decisions=decisions,foreground_regions=tuple(regions),mask_dilate=2,mask_blur=5)
    return result,compositor,records
