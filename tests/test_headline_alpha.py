"""Foreground masking happens after actual glyph, edge, shadow and rail raster."""
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from test_serif_rail import context
from src.core.models import (VideoInfo, RenderedWord, SubtitleState, ResolvedDecorationLine,
                             FrameAnalysis, Caption, Word, CaptionPlan, CaptionStyle, Tone, OcclusionDecision)
from src._4_layout.text_measurement import measure_rendered_word_bounds
from src._5_render.renderer import SubtitleRenderer
from src._5_render.compositor import _clip_final_headline_raster, compose


def raster_fixture():
    v,t,s,_,_=context(VideoInfo(640,480,15,.6))
    from src._3_creative.typography.typography import FONT_REGISTRY
    head=RenderedWord('KEYWORD',30,80,scale=1.3,raw_start=0.,raw_end=.6,
                      resolved_font_path=str(FONT_REGISTRY[t.preset.hero_font].path),resolved_color=s.font_color)
    support=RenderedWord('SUPPORT CAPTIONS',30,350,scale=.52,raw_start=0.,raw_end=.6,
                         resolved_font_path=str(FONT_REGISTRY[t.preset.primary_font].path),resolved_color=s.font_color)
    state=SubtitleState([head,support],0.,.6,decoration_lines=(ResolvedDecorationLine(20,600,190,2,s.font_color),))
    raster=SubtitleRenderer(v,s).render(state)
    bounds=measure_rendered_word_bounds(s,head)
    x=round((bounds[0]+bounds[2])/2)
    mask=np.zeros((v.height,v.width),dtype=np.uint8);mask[:,x-20:x+20]=255
    region=np.zeros_like(mask);region[:240]=255
    return v,s,state,raster,mask,region


def test_mask_crossing_final_keyword_glyphs_removes_all_headline_alpha():
    v,s,state,raster,mask,region=raster_fixture()
    original=np.asarray(raster)
    head,front=_clip_final_headline_raster(raster,mask,region)
    h,f=np.asarray(head),np.asarray(front)
    ink=(original[...,3]>0)&(region>0)&(mask==255)
    assert ink.any(), 'The foreground must actually cross rendered keyword/rail pixels'
    assert h[...,3][ink].max()==0
    outside=(region>0)&(mask==0)
    assert np.array_equal(h[outside],original[outside])
    assert np.array_equal(f[region==0],original[region==0])
    assert not f[...,3][region>0].any(), 'No later front layer may reintroduce headline pixels'
    combined=np.asarray(Image.alpha_composite(head,front))
    assert not combined[...,3][ink].any()
    # A fractional matte preserves glyph antialiasing with at most one rounding unit.
    feather=np.full_like(mask,128)
    soft,_=_clip_final_headline_raster(raster,feather,region)
    expected=original[...,3].astype(float)*(1-128/255)
    assert np.max(np.abs(np.asarray(soft)[...,3][region>0]-expected[region>0]))<=.5


def test_actual_export_clips_keyword_and_preserves_front_support(tmp_path):
    from src._0_media.ffmpeg import run_ffmpeg
    from src._5_render.export import validate_exported_video
    v,s,state,raster,mask,region=raster_fixture()
    source=tmp_path/'source.mp4';out=tmp_path/'captioned.mp4'
    run_ffmpeg('-y','-f','lavfi','-i','color=c=blue:s=640x480:r=15:d=0.6',
               '-c:v','libx264','-pix_fmt','yuv420p',str(source))
    frame=FrameAnalysis(0.,0,640,480,mask,mask*0,mask*0,person_confidence=1.)
    plan=CaptionPlan(Caption([Word('KEYWORD',0.,.6)]),Tone.NEUTRAL,(),CaptionStyle('#fff','#fff','#fff'))
    compositor=dict(behind_subject=True,frame_analyses=[frame],
                    occlusion_decisions=[OcclusionDecision(plan,True,.1,.1,'approved')],
                    foreground_regions=((0.,.6,0,0,640,240),),foreground_alpha_clipping=True,
                    mask_dilate=0,mask_blur=0,strict_execution=True)
    compose(source,out,[state],v,s,**compositor)
    validate_exported_video(out,v)
    cap=cv2.VideoCapture(str(out));cap.set(cv2.CAP_PROP_POS_MSEC,200);ok,pixels=cap.read();cap.release()
    assert ok
    alpha=np.asarray(raster)[...,3]
    y,x=np.argwhere((alpha>250)&(mask==255)&(region>0))[0]
    assert pixels[y,x,0]>220 and pixels[y,x,2]<30
    y,x=np.argwhere((alpha>250)&(mask==0)&(region>0))[0]
    assert pixels[y,x].min()>220
    support=(alpha>250)&(mask==255)&(region==0)
    assert support.any()
    y,x=np.argwhere(support)[0];assert pixels[y,x].min()>220
    # A historical finalized execution omits the opt-in. Its legacy style
    # capability veto and original foreground raster remain unchanged.
    old=tmp_path/'historical.mp4'
    legacy={k:value for k,value in compositor.items() if k!='foreground_alpha_clipping'}
    with patch('src._5_render.compositor._compose_headline_alpha',side_effect=AssertionError('historical execution changed')):
        compose(source,old,[state],v,s,**legacy)
    cap=cv2.VideoCapture(str(old));cap.set(cv2.CAP_PROP_POS_MSEC,200);ok,pixels=cap.read();cap.release()
    assert ok
    y,x=np.argwhere((alpha>250)&(mask==255)&(region>0))[0]
    assert pixels[y,x].min()>220


def test_operation_is_persisted_and_old_saved_execution_does_not_opt_in(tmp_path):
    from src._3_creative.planning.creative_plan_compiler import compile_creative_plan,finalize_creative_plan
    from src._3_creative.creative_plan_io import save_creative_plan,load_creative_plan
    from src._3_creative.creative_plan_replay import compose_creative_plan
    from test_serif_subject import fixture
    v,t,s,l,plans,states,frames=fixture()
    source=tmp_path/'source.mp4';source.write_bytes(b'source')
    draft=compile_creative_plan(plans,v,style=s,layout=l,template=t)
    for enabled in (False,True):
        settings={'foreground_alpha_clipping':True} if enabled else {}
        p=finalize_creative_plan(draft,states=states,plans=plans,style=s,layout=l,
                                video_info=v,source_video=source,compositor=settings)
        file=tmp_path/f'{enabled}.json';save_creative_plan(p,file);loaded=load_creative_plan(file)
        calls=[]
        with patch('src._3_creative.style.serif_subject.resolve_subject_regions',side_effect=AssertionError('placement changed')):
            compose_creative_plan(loaded,source,tmp_path/'out.mp4',v,compose_fn=lambda **kw:calls.append(kw))
        assert calls[0].get('foreground_alpha_clipping',False)==enabled
        assert calls[0]['states']==list(p.approved_states)
