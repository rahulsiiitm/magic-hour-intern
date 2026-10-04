"""Final glyph/rail ownership and block-level foreground continuity."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from test_headline_alpha import raster_fixture
from test_serif_subject import fixture
from src._3_creative.style.serif_occlusion import compile_headline_occlusion
from src._3_creative.placement.occlusion_policy import TemporalMaskProvider, iter_dense_masks
from src._5_render.renderer import SubtitleRenderer
from src._5_render.compositor import _clip_final_headline_raster, compose
from src.core.models import FrameAnalysis


def test_complete_headline_raster_has_glyphs_edges_and_rail_but_no_support():
    v,s,state,original,mask,region=raster_fixture()
    renderer=SubtitleRenderer(v,s)
    headline,support=renderer.render_headline_layers(state,(0,))
    clipped,_=_clip_final_headline_raster(headline,mask,np.full_like(mask,255))
    h,c=np.asarray(headline),np.asarray(clipped)
    assert (h[...,3][(mask==255)&(region>0)]>0).any()
    assert not c[...,3][mask==255].any()
    assert np.array_equal(h[mask==0],c[mask==0])
    assert h[...,3][188:193].any()  # rail shares the same completed layer
    assert not c[...,3][188:193][mask[188:193]==255].any()
    assert not h[...,3][region==0].any()
    assert np.array_equal(np.asarray(support)[region==0],np.asarray(original)[region==0])
    # After masking, only RGBA compositing is permitted, never a text draw.
    with patch.object(renderer,'render',side_effect=AssertionError('late glyph emission')):
        final=Image.alpha_composite(clipped,support)
    assert np.array_equal(np.asarray(final)[region==0],np.asarray(support)[region==0])
    assert not np.asarray(final)[...,3][(mask==255)&(region>0)].any()


def test_six_frames_retain_occlusion_through_confidence_flicker():
    v,s,state,_,mask,_=raster_fixture();v=replace(v,fps=30,duration=.2)
    frames=[FrameAnalysis(i/30,i,v.width,v.height,mask,mask*0,mask*0,person_confidence=confidence)
            for i,confidence in enumerate([.95,.95,.1,.95,.1,.95])]
    provider=TemporalMaskProvider(frames,output_width=v.width,output_height=v.height,
        mask_kind='person',min_confidence=.75,dilate=0,blur=0)
    _,_,masks=iter_dense_masks(provider,[],v,active_intervals=[(0,.2)],require_continuity=True)
    head,_=SubtitleRenderer(v,s).render_headline_layers(state,(0,))
    modes=[]
    for foreground in masks:
        clipped,_=_clip_final_headline_raster(head,foreground,np.full_like(mask,255))
        assert foreground[mask==255].min()==255
        assert not np.asarray(clipped)[...,3][mask==255].any()
        modes.append('BEHIND_SUBJECT')
    assert modes==['BEHIND_SUBJECT']*6


def test_long_dropout_cannot_turn_an_approved_block_foreground():
    v,s,state,_,mask,_=raster_fixture();v=replace(v,fps=30,duration=.2)
    frames=[FrameAnalysis(i/30,i,v.width,v.height,mask,mask*0,mask*0,person_confidence=.95 if i==0 else .1)
            for i in range(6)]
    provider=TemporalMaskProvider(frames,output_width=v.width,output_height=v.height,
        mask_kind='person',min_confidence=.75)
    _,_,masks=iter_dense_masks(provider,[],v,active_intervals=[(0,.2)],require_continuity=True)
    with pytest.raises(ValueError,match='unbounded'):
        list(masks)


def test_compilation_does_not_move_anything_and_requires_approved_pocket():
    from src._3_creative.style.serif_subject import resolve_subject_regions
    v,t,s,l,plans,states,frames=fixture()
    states,_,records=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    before=list(states)
    execution=compile_headline_occlusion(states,plans,v,frames,records)
    assert states==before
    assert execution['headline_blocks']
    assert all(b['mode']=='BEHIND_SUBJECT' for b in execution['headline_blocks'])
    unapproved=compile_headline_occlusion(states,plans,v,frames)
    assert all(b['mode']=='FOREGROUND' for b in unapproved['headline_blocks'])
    # Low-confidence evidence rejects the entire block, retaining original safe
    # positions. There is no independently switched per-frame mode.
    failed=compile_headline_occlusion(states,plans,v,[replace(f,person_confidence=.1) for f in frames])
    assert all(b['mode']=='FOREGROUND' for b in failed['headline_blocks'])
    assert not failed['behind_subject'] and states==before


def test_public_export_has_no_unmasked_keyword_pass(tmp_path):
    import cv2
    from src._0_media.ffmpeg import run_ffmpeg
    v,s,state,raster,mask,region=raster_fixture()
    source=tmp_path/'source.mp4';output=tmp_path/'output.mp4'
    run_ffmpeg('-y','-f','lavfi','-i','color=c=blue:s=640x480:r=15:d=0.6',
               '-c:v','libx264','-pix_fmt','yuv420p',str(source))
    frame=FrameAnalysis(0.,0,v.width,v.height,mask,mask*0,mask*0,person_confidence=.95)
    blocks=({'start':0.,'end':.6,'mode':'BEHIND_SUBJECT','states':((0.,(0,)),)},)
    clipping_started=False
    render=SubtitleRenderer.render
    def audited_render(renderer,state):
        assert not clipping_started, 'A later renderer pass restored headline pixels'
        return render(renderer,state)
    def audited_clip(*args):
        nonlocal clipping_started
        clipping_started=True
        return _clip_final_headline_raster(*args)
    with patch.object(SubtitleRenderer,'render',audited_render),patch('src._5_render.compositor._clip_final_headline_raster',audited_clip):
        compose(source,output,[state],v,s,behind_subject=True,headline_blocks=blocks,
                frame_analyses=[frame],mask_dilate=0,mask_blur=0,strict_execution=True)
    assert clipping_started
    cap=cv2.VideoCapture(str(output));cap.set(cv2.CAP_PROP_POS_MSEC,200);ok,pixels=cap.read();cap.release()
    assert ok
    alpha=np.asarray(raster)[...,3]
    y,x=np.argwhere((alpha>250)&(mask==255)&(region>0))[0]
    assert pixels[y,x,0]>220 and pixels[y,x,2]<30
    y,x=np.argwhere((alpha>250)&(mask==255)&(region==0))[0]
    assert pixels[y,x].min()>220


def test_block_modes_and_membership_survive_saved_plan_without_replanning(tmp_path):
    from src._3_creative.style.serif_subject import resolve_subject_regions
    from src._3_creative.planning.creative_plan_compiler import compile_creative_plan,finalize_creative_plan
    from src._3_creative.creative_plan_io import save_creative_plan,load_creative_plan
    from src._3_creative.creative_plan_replay import compose_creative_plan
    v,t,s,l,plans,states,frames=fixture()
    states,_,records=resolve_subject_regions(states,plans,v,s,l,frames,t.composition)
    execution=compile_headline_occlusion(states,plans,v,frames,records)
    draft=compile_creative_plan(plans,v,style=s,layout=l,template=t)
    source=tmp_path/'source.mp4';source.write_bytes(b'identity')
    final=finalize_creative_plan(draft,states=states,plans=plans,style=s,layout=l,
                                video_info=v,source_video=source,compositor=execution)
    path=tmp_path/'plan.json';save_creative_plan(final,path);loaded=load_creative_plan(path)
    calls=[]
    with patch('src._3_creative.style.serif_occlusion.compile_headline_occlusion',side_effect=AssertionError('recompiled occlusion')):
        compose_creative_plan(loaded,source,tmp_path/'out.mp4',v,compose_fn=lambda **kwargs:calls.append(kwargs))
    assert calls[0]['headline_blocks']==execution['headline_blocks']
    assert calls[0]['headline_mask_min_confidence']==execution['headline_mask_min_confidence']
    assert calls[0]['headline_mask_max_dropout_frames']==execution['headline_mask_max_dropout_frames']
    assert calls[0]['states']==states
