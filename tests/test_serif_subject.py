"""Independent serif regions and resolved foreground execution, no models."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from test_serif_rail import context
from src.core.models import FrameAnalysis, VideoInfo
from src._3_creative.style.template_adaptation import adapt_template_plans
from src._3_creative.style.serif_subject import resolve_subject_regions
from src._4_layout.layout import LayoutEngine, approve_execution_geometry
from src._4_layout.text_measurement import measure_rendered_word_bounds
from src._5_render.compositor import _clip_foreground_regions


def fixture(dimensions=(960,540)):
    v,t,s,l,plans=context(VideoInfo(*dimensions,30,20.))
    plans=adapt_template_plans(plans,t,style=s,layout=l,video_info=v)
    states=LayoutEngine(v,s,l,composition_policy=t.composition).build_dynamic_states(plans)
    states,_=approve_execution_geometry(states,plans,v,s,l)
    # A genuine left pocket: the new policy rejects center collisions instead
    # of clamping a wide headline onto a centered subject.
    person=np.zeros((90,160),dtype='uint8');person[12:80,125:135]=255
    face=np.zeros_like(person);face[12:25,125:135]=255
    frames=[FrameAnalysis(float(time),i,160,90,person,person*0,person*0,
                         person_confidence=.95,face_map=face,gray_map=person*0+35)
            for i,time in enumerate(np.arange(0,20.1,.5))]
    return v,t,s,l,plans,states,frames


@pytest.mark.parametrize('dimensions',[(960,540),(720,1280)])
def test_subject_regions_are_deterministic_contained_and_support_is_unchanged(dimensions):
    v,t,s,l,plans,states,frames=fixture(dimensions)
    moved,compositor,records=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    again,_,records2=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    assert moved==again and records==records2
    if dimensions[0] >= dimensions[1]:
        assert compositor['foreground_regions'] and any(r['composition']!='safe' for r in records)
    else:
        # This narrow portrait fixture has no pocket for the unchanged large
        # face. Earlier code forced/clamped one; early fallback is now intended.
        assert compositor=={} and moved==states
    for old,new in zip(states,moved):
        # Display fonts distinguish the roles without changing canonical speech.
        support=lambda state:[w for w in state.rendered_words if 'Inter' in w.resolved_font_path]
        assert support(old)==support(new)
        assert (old.start,old.end)==(new.start,new.end)
        assert old.visual_style==new.visual_style and old.caption_style==new.caption_style
        assert all(replace(b,x=a.x,y=a.y)==a for a,b in zip(old.rendered_words,new.rendered_words))
        for word in new.rendered_words:
            x0,y0,x1,y1=measure_rendered_word_bounds(new.visual_style or s,word)
            assert 0<=x0<x1<=v.width and 0<=y0<y1<=v.height
    assert all(r['hidden_fraction']<=.30 for r in records if r['composition']!='safe')


@pytest.mark.parametrize('failure',['missing','confidence','occlusion','bright','cut','malformed'])
def test_failed_evidence_preserves_current_safe_execution(failure):
    v,t,s,l,plans,states,frames=fixture()
    if failure=='missing': frames=[]
    if failure=='confidence': frames=[replace(f,person_confidence=.2) for f in frames]
    if failure=='occlusion': frames=[replace(f,person_map=np.full_like(f.person_map,255),face_map=np.full_like(f.face_map,255)) for f in frames]
    if failure=='bright': frames=[replace(f,gray_map=np.full_like(f.gray_map,255)) for f in frames]
    if failure=='cut': frames=[replace(f,scene_cut=True) for f in frames]
    if failure=='malformed': frames=[replace(f,gray_map=np.empty((0,0),dtype='uint8')) for f in frames]
    result,compositor,_=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    assert result==states and compositor=={}


def test_foreground_clip_never_restores_support_and_has_exact_interval():
    mask=np.full((100,200),255,dtype='uint8')
    regions=((.1,.5,20,10,180,40),)
    assert not _clip_foreground_regions(mask,.09,regions).any()
    clipped=_clip_foreground_regions(mask,.2,regions)
    assert clipped[10:40,20:180].min()==255 and not clipped[40:].any()
    assert not _clip_foreground_regions(mask,.5,regions).any()
    with pytest.raises(ValueError): _clip_foreground_regions(mask,.2,((0,1,-1,0,200,100),))


def test_best_scored_pocket_has_strict_padded_face_exclusion():
    v,t,s,l,plans,states,frames=fixture()
    moved,_,records=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    approved=[r for r in records if r['reason']=='approved']
    assert approved
    for r in approved:
        candidates=[c for c in r['candidates'] if c['status']=='approved']
        assert r['score']==max(c['score'] for c in candidates)
        chosen=next(c for c in candidates if c['composition']==r['composition'])
        assert r['composition'] in ('left-pocket','right-pocket','upper-shoulder','safe-top')
        assert r['hidden_fraction']<=.15
        for x0,y0,x1,y1 in chosen['bounds']:
            for a,b,c,d in r['face_safe_boxes']:
                assert x1<=a or c<=x0 or y1<=b or d<=y0
    # Face boxes protect the full padded region even with an incomplete map.
    covered=[replace(f,face_boxes=((0.,0.,1.,.8),)) for f in frames]
    fallback,compositor,_=resolve_subject_regions(states,plans,v,s,l,covered,t.composition)
    assert fallback==states and not compositor


@pytest.mark.parametrize('weakness',['confidence','stability'])
def test_weak_masks_keep_a_nonoverlapping_pocket_and_short_foreground_rail(weakness):
    from src._3_creative.style.serif_occlusion import compile_headline_occlusion
    v,t,s,l,plans,states,frames=fixture()
    if weakness=='confidence':
        frames=[replace(f,person_confidence=.82) for f in frames]
    else:
        frames=[replace(f,person_map=np.roll(f.person_map,15 if i%2 else 0,axis=1))
                for i,f in enumerate(frames)]
    moved,_,records=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    approved=[r for r in records if r['reason']=='approved']
    assert approved and all(not r['occlusion_allowed'] and r['hidden_fraction']==0 for r in approved)
    execution=compile_headline_occlusion(moved,plans,v,frames,records)
    assert not execution['behind_subject']
    assert all(b['mode']=='FOREGROUND' for b in execution['headline_blocks'])


def test_rejected_placement_cannot_receive_blanket_headline_occlusion():
    from src._3_creative.style.serif_occlusion import compile_headline_occlusion
    v,t,s,l,plans,states,frames=fixture()
    records=[dict(start=state.start,reason='rejected') for state in states]
    execution=compile_headline_occlusion(states,plans,v,frames,records)
    assert all(b['mode']=='FOREGROUND' for b in execution['headline_blocks'])
    unchecked=[dict(start=state.start,reason='approved') for state in states]
    execution=compile_headline_occlusion(states,plans,v,frames,unchecked)
    assert all(b['mode']=='FOREGROUND' for b in execution['headline_blocks'])


def test_region_membership_uses_resolved_roles_not_shared_word_clocks():
    v,t,s,l,plans,states,frames=fixture()
    modified=[]
    for state in states:
        heads=[w for w in state.rendered_words if 'Cormorant' in w.resolved_font_path]
        modified.append(replace(state,rendered_words=[replace(w,raw_start=heads[0].raw_start)
                         if heads and 'Inter' in w.resolved_font_path else w for w in state.rendered_words]))
    moved,compositor,_=resolve_subject_regions(modified,plans,v,s,l,frames,t.composition)
    assert compositor
    for old,new in zip(modified,moved):
        assert [w for w in old.rendered_words if 'Inter' in w.resolved_font_path]==[w for w in new.rendered_words if 'Inter' in w.resolved_font_path]


def test_saved_execution_replays_regions_without_planning(tmp_path):
    from src._3_creative.planning.creative_plan_compiler import compile_creative_plan,finalize_creative_plan
    from src._3_creative.creative_plan_io import save_creative_plan,load_creative_plan
    from src._3_creative.creative_plan_replay import compose_creative_plan
    v,t,s,l,plans,states,frames=fixture()
    states,compositor,records=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    draft=compile_creative_plan(plans,v,style=s,layout=l,template=t)
    source=tmp_path/'source.mp4';source.write_bytes(b'identity')
    final=finalize_creative_plan(draft,states=states,plans=plans,style=s,layout=l,video_info=v,
                                source_video=source,compositor=compositor,safety={'serif_subject_regions':records})
    path=tmp_path/'plan.json';save_creative_plan(final,path);loaded=load_creative_plan(path)
    calls=[]
    with patch('src._3_creative.style.serif_subject.resolve_subject_regions',side_effect=AssertionError('replanning')):
        compose_creative_plan(loaded,source,tmp_path/'out.mp4',v,compose_fn=lambda **kwargs:calls.append(kwargs))
    assert calls[0]['states']==list(final.approved_states)
    assert calls[0]['foreground_regions']==compositor['foreground_regions']
    assert calls[0]['strict_execution']


def test_region_activation_covers_post_speech_hold_without_mutating_speech():
    from src._3_creative.placement.occlusion_policy import TemporalMaskProvider,iter_dense_masks
    v,t,s,l,plans,states,frames=fixture()
    provider=TemporalMaskProvider(frames,output_width=v.width,output_height=v.height)
    _,_,masks=iter_dense_masks(provider,[],replace(v,duration=.5),active_intervals=[(.1,.4)])
    masks=list(masks)
    assert not masks[0].any() and masks[6].any() and not masks[-1].any()


def test_real_foreground_composite_restores_person_only_over_headline(tmp_path):
    import cv2
    from PIL import Image,ImageDraw
    from src._0_media.ffmpeg import run_ffmpeg
    from src._5_render.compositor import _compose_behind_subject
    from src._5_render.export import validate_exported_video
    from src.core.models import Caption,CaptionPlan,CaptionStyle,Tone,Word,OcclusionDecision
    source=tmp_path/'source.mp4';overlay=tmp_path/'overlay.mkv';output=tmp_path/'output.mp4'
    run_ffmpeg('-y','-f','lavfi','-i','color=c=blue:s=320x240:r=15:d=0.6',
               '-c:v','libx264','-pix_fmt','yuv420p',str(source))
    image=Image.new('RGBA',(320,240));draw=ImageDraw.Draw(image)
    draw.rectangle((20,30,300,90),fill='red');draw.rectangle((20,150,300,180),fill='lime')
    png=tmp_path/'overlay.png';image.save(png)
    run_ffmpeg('-y','-loop','1','-framerate','15','-i',str(png),'-t','0.6',
               '-c:v','png','-pix_fmt','rgba',str(overlay))
    mask=np.zeros((240,320),dtype='uint8');mask[:,140:180]=255
    frame=FrameAnalysis(0.,0,320,240,mask,mask*0,mask*0,foreground_map=mask)
    plan=CaptionPlan(Caption([Word('title',0.,.6)]),Tone.NEUTRAL,(),CaptionStyle('#fff','#fff','#fff'))
    decision=OcclusionDecision(plan,True,.2,.2,'approved')
    v=VideoInfo(320,240,15,.6)
    _compose_behind_subject(source,overlay,output,tmp_path,v,[frame],[decision],0,0,False,
                            foreground_regions=((0.,.6,0,20,320,110),))
    validate_exported_video(output,v)
    cap=cv2.VideoCapture(str(output));cap.set(cv2.CAP_PROP_POS_MSEC,200);ok,pixels=cap.read();cap.release()
    assert ok
    assert pixels[60,160,0]>220 and pixels[60,160,2]<30  # restored blue person
    assert pixels[60,80,2]>220 and pixels[60,80,0]<30    # visible red background text
    assert pixels[160,160,1]>220 and pixels[160,160,0]<30 # support stays foreground
