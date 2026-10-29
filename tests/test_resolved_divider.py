"""Resolved groups/decorations remain measured, stable and replay-only."""
from dataclasses import replace
import pytest
from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, ResolvedCaptionLine, ResolvedWordStyle, ResolvedDecorationLine, SubtitleState
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset, CAPTION_STYLE_PRESETS, CaptionStylePresetName
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan, _execution_decode
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config, approve_execution_geometry
from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def fixture():
    video = VideoInfo(1280,720,30,5.)
    style,layout = resolve_visual_config(video,StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),LayoutConfig())
    style = apply_caption_style_preset(style,CAPTION_STYLE_PRESETS[CaptionStylePresetName.CLEAN_EDITORIAL])
    style = replace(style, creative_accent_roles=(), active_scale_delta=0., white_glow_enabled=False,
                    black_glow_enabled=False, optical_core_glow_enabled=False)
    plan=analyze_captions([Caption([Word('Your',.1,.4),Word('promise',.4,.8),Word('is',.8,1.),Word('powerful',1.,1.4)])])[0]
    rows=(ResolvedCaptionLine(1,2,style.editorial_font_path,style.editorial_font_path,1.8,1.8,'#FFFFFF','#FFFFFF','center',
                              word_indices=(1,),gap_after_em=5.,divider_after=True,reveal_at_block_start=True),
          ResolvedCaptionLine(0,4,style.font_path,style.font_path,.7,.7,'#FFFFFF','#FFFFFF','center',word_indices=(0,2,3)))
    roles=tuple(ResolvedWordStyle(style.editorial_font_path if i==1 else style.font_path,1.8 if i==1 else .7,'#FFFFFF',i==1) for i in range(4))
    return video,style,layout,replace(plan,resolved_lines=rows,resolved_word_styles=roles)


def test_groups_measure_complete_geometry_and_reveal_stable_divider():
    video,style,layout,plan=fixture()
    engine=LayoutEngine(video,style,layout)
    states=engine.build_dynamic_states([plan])
    assert states and all(s.decoration_lines for s in states)
    assert len({s.decoration_lines for s in states})==1
    assert states[0].rendered_words[0].text=='PROMISE'
    assert any(w.text=='Your' for w in states[0].rendered_words)
    positions={}
    for s in states:
        for w in s.rendered_words:
            assert positions.setdefault(w.raw_start,(w.x,w.y))==(w.x,w.y)
    final=max(states,key=lambda s:len(s.rendered_words))
    line=final.decoration_lines[0]
    for w in final.rendered_words:
        b=measure_rendered_word_bounds(style,w)
        assert b[3]<line.y if w.text=='PROMISE' else b[1]>line.y
    approved,records=approve_execution_geometry(states,[plan],video,style,layout)
    assert len({s.decoration_lines for s in approved})==1
    assert all(0<=d.x1<d.x2<video.width and 0<d.y<video.height for s in approved for d in s.decoration_lines)


def test_decoration_executes_only_approved_pixels():
    video,style,layout,plan=fixture()
    renderer=SubtitleRenderer(video,style)
    line=ResolvedDecorationLine(100,300,200,2,'#FFFFFF',.5)
    image=renderer.render(SubtitleState(decoration_lines=(line,)))
    assert image.getpixel((200,200))==(255,255,255,128)
    assert image.getpixel((200,190))==(0,0,0,0)
    assert image.getbbox()==(100,200,301,202)


def test_groups_divider_and_casing_roundtrip_finalized_replay(tmp_path):
    video,style,layout,plan=fixture()
    draft=compile_creative_plan([plan],video,style=style,layout=layout)
    projected,_,style=creative_plan_to_layout_input(draft,[plan],style)
    states=LayoutEngine(video,style,layout).build_dynamic_states(projected)
    states,_=approve_execution_geometry(states,projected,video,style,layout)
    source=tmp_path/'source.mp4';source.write_bytes(b'identity')
    final=finalize_creative_plan(draft,states=states,plans=projected,style=style,layout=layout,video_info=video,source_video=source)
    path=tmp_path/'plan.json';save_creative_plan(final,path);loaded=load_creative_plan(path)
    assert loaded.captions[0].words==tuple(w.text for w in plan.caption.words)
    assert loaded.captions[0].resolved_lines==plan.resolved_lines
    assert loaded.captions[0].resolved_word_styles==plan.resolved_word_styles
    assert build_states_from_creative_plan(loaded,video)==states
    renderer=SubtitleRenderer(video,style)
    for a,b in zip(states,loaded.approved_states):
        assert renderer.render(a).tobytes()==renderer.render(b).tobytes()


def test_historical_execution_defaults_to_no_divider():
    state=_execution_decode({'$type':'SubtitleState','fields':{'start':0.,'end':1.}})
    assert state.decoration_lines==()
    role=_execution_decode({'$type':'ResolvedWordStyle','fields':{'font_path':'','scale':1.,'color':'#FFFFFF'}})
    assert role.uppercase is False


def test_missing_duplicate_indices_and_invalid_divider_fail():
    video,style,layout,plan=fixture()
    bad=replace(plan,resolved_lines=(replace(plan.resolved_lines[0],word_indices=(0,1)),plan.resolved_lines[1]))
    with pytest.raises(ValueError,match='exactly once'):
        LayoutEngine(video,style,layout).measure_dynamic_caption(bad)
    with pytest.raises(ValueError):
        replace(plan.resolved_lines[0],gap_after_em=float('nan'))
    with pytest.raises(ValueError):
        ResolvedDecorationLine(300,100,200,1,'#FFFFFF')
