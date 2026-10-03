"""Pixel compositing, execution compatibility and normal-path regressions."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from src.core.models import StyleConfig, VideoInfo, SubtitleState, RenderedWord
from src._5_render.renderer import SubtitleRenderer
from src._5_render.compositor import _text_composite_filter
from src._0_media.ffmpeg import run_ffmpeg
from src._3_creative.creative_plan_io import _execution_encode, _execution_decode


@pytest.mark.parametrize("support_alpha", [0,128])
def test_difference_executes_rgb_math_through_fractional_glyph_alpha(tmp_path,support_alpha):
    # One mask crosses dark, light and warm RGB regions. Partial alpha models
    # antialiasing/reveal; transparent pixels inside the rectangle must survive.
    background = np.zeros((16, 32, 3), dtype=np.uint8)
    for i,c in enumerate([(0,0,0),(255,255,255),(181,103,58),(95,128,140)]):
        background[:,i*8:(i+1)*8] = c
    glyphs = np.full((16,32,4),255,dtype=np.uint8)
    glyphs[:,:,3] = np.array([0,64,128,255]*8)
    support = np.zeros_like(glyphs)
    support[:,:,3] = support_alpha
    for name,a in [('source',background),('support',support),('glyphs',glyphs)]:
        Image.fromarray(a).save(tmp_path/(name+'.png'))
    run_ffmpeg('-y','-i',str(tmp_path/'source.png'),'-i',str(tmp_path/'support.png'),
               '-i',str(tmp_path/'glyphs.png'),'-filter_complex',
               _text_composite_filter('[0:v]','[1:v]','[2:v]','[vout]'),
               '-map','[vout]','-frames:v','1',str(tmp_path/'result.png'))
    actual=np.array(Image.open(tmp_path/'result.png').convert('RGB'))
    a=glyphs[:,:,3:4].astype(float)/255
    supported=background*(1-support_alpha/255)
    expected=np.rint(supported*(1-a)+(255-background)*a)
    assert np.max(np.abs(actual.astype(float)-expected)) <= 1
    assert np.max(np.abs(actual[:,::4].astype(float)-np.rint(supported[:,::4]))) <= 1
    assert np.array_equal(actual[:,3::4],255-background[:,3::4])


def test_legacy_execution_style_defaults_normal_and_normal_pixels_unchanged():
    from src._3_creative.typography.typography import FONT_REGISTRY
    for key in ('inter_bold','anton_regular','caveat_bold'):
        style=StyleConfig(font_path=str(FONT_REGISTRY[key].path),font_size=30,style_v3=True)
        encoded=_execution_encode(style,{})
        encoded['fields'].pop('text_blend_mode')
        historical=_execution_decode(encoded)
        assert historical.text_blend_mode=='normal'
        state=SubtitleState([RenderedWord('WORDS',120,90)],start=0,end=1)
        renderer=SubtitleRenderer(VideoInfo(240,160,30,1),style)
        old=SubtitleRenderer(VideoInfo(240,160,30,1),historical)
        assert renderer.render(state).tobytes()==old.render(state).tobytes()
    assert _text_composite_filter('[0:v]','[1:v]',None,'[out]') == '[0:v][1:v]overlay=0:0:eof_action=pass:repeatlast=0[out]'
    with pytest.raises(ValueError,match='text_blend_mode'):
        StyleConfig(text_blend_mode='exclusion')


def test_difference_glyph_layer_excludes_support_and_keeps_geometry():
    from src._3_creative.typography.typography import FONT_REGISTRY
    video=VideoInfo(240,160,30,1)
    style=StyleConfig(font_path=str(FONT_REGISTRY['anton_regular'].path),font_size=35,style_v3=True,
                      text_blend_mode='difference',shadow_alpha=0,outline_width=0,outline_alpha=0,
                      white_glow_enabled=False,black_glow_enabled=False,optical_core_glow_enabled=False)
    state=SubtitleState([RenderedWord('WORD',120,90,opacity=.5)],start=0,end=1)
    renderer=SubtitleRenderer(video,style)
    support,glyphs=renderer.render_layers(state)
    assert support.getbbox() is None
    assert glyphs.getbbox()==renderer.render(state).getbbox()
    alpha=np.array(glyphs)[:,:,3]
    assert alpha.max()==128 and np.any((alpha>0)&(alpha<128))
    explicit=replace(state,visual_style=replace(style,outline_width=1,outline_alpha=160))
    support,outlined=renderer.render_layers(explicit)
    assert support.getbbox() is not None
    assert outlined.tobytes()==glyphs.tobytes()


def test_local_difference_contrast_does_not_add_black_support_on_white():
    from src._3_creative.style.readability import apply_local_readability_support
    from src._3_creative.style.visual_style_plan import ContrastPolicy
    from src.core.models import FrameAnalysis
    style=StyleConfig(text_blend_mode='difference',outline_width=0,outline_alpha=0,shadow_alpha=0)
    state=SubtitleState([RenderedWord('Word',40,40)],start=0,end=.2)
    frame=FrameAnalysis(frame_index=0,timestamp=0,map_width=80,map_height=80,person_map=None,clutter_map=None,motion_map=None,gray_map=np.full((80,80),255,dtype=np.uint8))
    states,records=apply_local_readability_support([state],style,VideoInfo(80,80,30,1),[frame],[[(10,10,70,70)]],ContrastPolicy())
    assert states==[state] and records[0]['treatment']=='unchanged'
    assert records[0]['poor_contrast_fraction']==0
    frame.gray_map[:]=128
    _,records=apply_local_readability_support([state],style,VideoInfo(80,80,30,1),[frame],[[(10,10,70,70)]],ContrastPolicy())
    assert records[0]['poor_contrast_fraction']==1
    assert records[0]['treatment']=='dark_edge'


def test_only_resolved_stack_template_opts_into_difference():
    from src._3_creative.style.template_registry import TEMPLATE_CATALOG
    from src._3_creative.style.template_adaptation import apply_template_execution_settings
    from src.core.models import LayoutConfig
    for identity,spec in TEMPLATE_CATALOG.items():
        style,_=apply_template_execution_settings(StyleConfig(),LayoutConfig(),spec)
        assert style.text_blend_mode == ('difference' if identity=='stacked_condensed' else 'normal')


def test_sparse_phrase_replacement_keeps_color_and_alpha_on_same_frame(tmp_path):
    from src._5_render.compositor import _write_concat_file
    background=Image.new('RGB',(32,16),'black');background.save(tmp_path/'source.png')
    blank=Image.new('RGBA',(32,16));blank.save(tmp_path/'support.png')
    paths=[]
    for i,(y0,y1) in enumerate([(2,6),(10,14)]):
        image=np.zeros((16,32,4),np.uint8);image[y0:y1,8:24]=255
        path=tmp_path/f'g{i}.png';Image.fromarray(image).save(path);paths.append(path)
    states=[SubtitleState([],start=.1,end=.147),SubtitleState([],start=.147,end=.3)]
    _write_concat_file(tmp_path/'concat.txt',states,paths,.3)
    run_ffmpeg('-y','-f','concat','-safe','0','-i',str(tmp_path/'concat.txt'),
               '-fps_mode','vfr','-c:v','png','-pix_fmt','rgba',str(tmp_path/'glyph.mkv'))
    run_ffmpeg('-y','-loop','1','-framerate','30','-i',str(tmp_path/'source.png'),
               '-loop','1','-framerate','30','-i',str(tmp_path/'support.png'),
               '-i',str(tmp_path/'glyph.mkv'),'-filter_complex',
               _text_composite_filter('[0:v]','[1:v]','[2:v]','[out]',glyph_fps=30),
               '-map','[out]','-frames:v','9',str(tmp_path/'frame%02d.png'))
    for i in range(9):
        actual=np.array(Image.open(tmp_path/f'frame{i+1:02d}.png').convert('RGB'))
        expected=np.zeros((16,32,3),np.uint8)
        if 3<=i<5:expected[2:6,8:24]=255
        elif i>=5:expected[10:14,8:24]=255
        assert np.array_equal(actual,expected),i


def test_difference_export_is_bounded_by_approved_source_duration(tmp_path):
    from unittest.mock import patch
    from src._5_render.compositor import _compose_final
    with patch('src._5_render.compositor.run_ffmpeg') as ffmpeg:
        _compose_final(Path('source.mp4'),Path('support.mkv'),tmp_path/'out.mp4',tmp_path,
                       VideoInfo(320,240,30,.6),behind_subject=False,frame_analyses=[],
                       occlusion_decisions=[],mask_dilate=2,mask_blur=5,
                       glyph_video=Path('glyphs.mkv'))
    args=ffmpeg.call_args.args
    assert args[args.index('-t')+1]=='0.600000'
    assert 'fps=30:round=up' in args[args.index('-filter_complex')+1]
