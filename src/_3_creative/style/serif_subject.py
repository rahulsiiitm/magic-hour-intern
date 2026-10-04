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
from src._4_layout.balanced_stack import balanced_rows
from src._5_render.renderer import SubtitleRenderer
from .readability import _relative_luma, _color_luma, MIN_POOR_CONTRAST_FRACTION


MIN_CONFIDENCE = .75
MAX_HIDDEN_GLYPHS = .15
MAX_HIDDEN_WORD = .25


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
        binary_masks=[m>=128 for m in masks]
        stability=min((float((a&b).sum())/max(1,int((a|b).sum()))
                       for a,b in zip(binary_masks,binary_masks[1:])),default=1.)
        overlap_allowed=stability>=.85 and min(f.person_confidence for f in sampled)>=.9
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
        # Exclude the complete padded head/face region, not merely glyph ink
        # touching eyes. Conservative upper-person evidence is the fallback.
        pad = max(3, round(.018*video.height))
        for f,h in zip(sampled,head_maps):
            for x0,y0,x1,y1 in f.face_boxes:
                h[max(0,floor(y0*video.height)):min(video.height,ceil(y1*video.height)),
                  max(0,floor(x0*video.width)):min(video.width,ceil(x1*video.width))]=255
        head_maps = [cv2.dilate((h > 0).astype('uint8')*255,
                    np.ones((2*pad+1,2*pad+1),dtype='uint8')) for h in head_maps]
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
        # Reuse Serif's existing one/two-row grammar when a phrase cannot fit
        # either pocket. Font face, weight and scale remain exactly unchanged.
        if len(headline)>1 and len({w.y for w in headline})==1:
            widths=[b[2]-b[0] for b in bounds]
            spaces=[0.]+[max(1.,bounds[j][0]-bounds[j-1][2]) for j in range(1,len(bounds))]
            rows=balanced_rows(widths,spaces,max_rows=2)
            stride=max(b[3]-b[1] for b in bounds)+max(8,round(style.font_size*.12))
            origin=min(b[0] for b in bounds)
            offsets={}
            for row_index,row in enumerate(rows):
                cursor=origin
                for j in row:
                    word=headline[j]
                    offsets[(word.text,word.raw_start,word.raw_end)]=(round(cursor-bounds[j][0]),round(row_index*stride))
                    cursor+=widths[j]+spaces[j]
            block=[replace(s,rendered_words=[replace(w,x=w.x+offsets[(w.text,w.raw_start,w.raw_end)][0],
                    y=w.y+offsets[(w.text,w.raw_start,w.raw_end)][1]) if w.resolved_font_path in headline_fonts else w
                    for w in s.rendered_words],decoration_lines=tuple(replace(d,y=d.y+round((len(rows)-1)*stride))
                    for d in s.decoration_lines)) for s in block]
            full=max(block,key=lambda s:len(s.rendered_words))
            headline=[w for w in full.rendered_words if w.resolved_font_path in headline_fonts]
            bounds=[measure_rendered_word_bounds(full.visual_style or style,w) for w in headline]
        left = min(b[0] for b in bounds)
        top = min(b[1] for b in bounds)
        right = max(b[2] for b in bounds)
        bottom = max(max(b[3] for b in bounds),max(d.y+d.thickness for d in full.decoration_lines))
        width, height = right-left, bottom-top
        face_bottom = max((np.where(h > 128)[0].max() for h in head_maps if (h > 128).any()), default=py)
        face_top = min((np.where(h > 128)[0].min() for h in head_maps if (h > 128).any()), default=py)
        # Pockets are referenced to the protected head envelope and actual
        # free glyph rectangles, rather than the center of the torso.
        side_y=max(safe.top+8,face_top+.20*(face_bottom-face_top))
        glyph_height=max(b[3] for b in bounds)-top
        face_left=min((np.where(h>0)[1].min() for h in head_maps if (h>0).any()),default=px)
        face_right=max((np.where(h>0)[1].max()+1 for h in head_maps if (h>0).any()),default=px+pw)
        gap=.015*video.width
        candidates = (("left-pocket",face_left-gap-width/2,side_y),
                      ("right-pocket",face_right+gap+width/2,side_y),
                      ("upper-shoulder",px+pw/2,face_top-glyph_height-12),
                      ("safe-top",(safe.left+safe.right)/2,safe.top+8))
        accepted = None
        candidate_records=[]
        for name,cx,y in candidates:
            if cx-width/2 < safe.left+8 or cx+width/2 > safe.right-8 or y < safe.top+8:
                candidate_records.append(dict(composition=name,status='rejected',reason='containment'))
                continue
            # Clamping an unavailable pocket through the person creates a
            # collision. Reject it instead; only the authored top fallback fits
            # horizontally within the frame independently of the subject.
            dx = round(cx-width/2-left)
            dy = round(y-top)
            row_shift={w.y:round(right-max(b[2] for q,b in zip(headline,bounds) if q.y==w.y))
                       if name=='left-pocket' else 0 for w in headline}
            moved = [replace(s,rendered_words=[replace(w,x=w.x+dx+row_shift[w.y],y=w.y+dy) if w.resolved_font_path in headline_fonts else w
                                              for w in s.rendered_words],
                             decoration_lines=tuple(replace(d,y=d.y+dy,x1=ceil(left+dx))
                                                    for d in s.decoration_lines)) for s in block]
            title = replace(full,rendered_words=[replace(w,x=w.x+dx+row_shift[w.y],y=w.y+dy,opacity=1.) for w in headline],
                            decoration_lines=())
            shifted = [measure_rendered_word_bounds(title.visual_style or style,w) for w in title.rendered_words]
            candidate_record=dict(composition=name,bounds=tuple(shifted),status='rejected')
            candidate_records.append(candidate_record)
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
            if not overlap_allowed and envelope_coverage.sum()>0:
                continue
            # Most of the headline rectangle must be actual negative space,
            # including whitespace between words; silhouettes cannot bisect it.
            free=[]
            for bx0,by0,bx1,by1 in shifted:
                sl=np.s_[max(0,floor(by0)):ceil(by1),max(0,floor(bx0)):ceil(bx1)]
                occupied=mask_envelope[sl] > 64
                free.append(1-float(occupied.mean()) if occupied.size else 0.)
                if occupied.size and float(occupied.any(axis=0).mean()) > MAX_HIDDEN_WORD:
                    rejected=True; break
                if envelope_coverage[sl].sum()/max(1,alpha[sl].sum()) > MAX_HIDDEN_WORD:
                    rejected=True; break
            if rejected:
                continue
            if not overlap_allowed:
                # Weak masks cannot justify even a rail crossing the person.
                # A short divider stays entirely within the measured pocket.
                moved=[replace(s,decoration_lines=tuple(replace(d,x2=ceil(max(b[2] for b in shifted)))
                       for d in s.decoration_lines)) for s in moved]
                x1=ceil(max(b[2] for b in shifted))+8
            for f,m,h in zip(sampled,masks,head_maps):
                coverage = alpha*(m/255)
                fraction = float(coverage.sum()/ink)
                hidden.append(fraction)
                if fraction > MAX_HIDDEN_GLYPHS:
                    rejected=True; break
                if any(h[max(0,floor(b[1])):ceil(b[3]),max(0,floor(b[0])):ceil(b[2])].any()
                       for b in shifted):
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
            distance=min(abs(cx-px),abs(cx-(px+pw)))/video.width
            score=6*min(free)-3*max(hidden)-distance-(1. if name=='safe-top' else 0.)
            candidate_record.update(status='approved',score=score,hidden_fraction=max(hidden),free_area=min(free))
            if accepted is None or score > accepted[-1]:
                accepted=(approved,(start,finish,x0,y0,x1,y1),max(hidden),name,score)
        record['candidates']=candidate_records
        record['face_safe_boxes']=[(int(np.where(h>0)[1].min()),int(np.where(h>0)[0].min()),
                                  int(np.where(h>0)[1].max())+1,int(np.where(h>0)[0].max())+1)
                                 for h in head_maps if (h>0).any()]
        if accepted is None:
            record['reason']='visibility-face-containment-or-readability'
            continue
        approved,region,hidden,name,score=accepted
        for j,s in zip(indices,approved):
            result[j]=s
        # The clip is applied after temporal smoothing; support is never masked.
        regions.append(region)
        decisions.append(OcclusionDecision(plan,overlap_allowed,hidden,hidden,'approved-subject-region'))
        record.update(composition=name,reason='approved',hidden_fraction=hidden,region=region,score=score,
                      mask_stability=stability,occlusion_allowed=overlap_allowed)
    compositor = {}
    if regions:
        compositor=dict(behind_subject=any(d.enabled for d in decisions),frame_analyses=[replace(f,foreground_map=f.person_map,
                        clutter_map=None,motion_map=None,gray_map=None,chroma=None,face_map=None,
                        face_boxes=(),product_map=None,product_boxes=()) for f in frames],
                        occlusion_decisions=decisions,foreground_regions=tuple(regions),mask_dilate=2,mask_blur=5)
    return result,compositor,records
