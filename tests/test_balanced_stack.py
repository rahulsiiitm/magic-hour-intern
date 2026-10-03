from dataclasses import replace
from pathlib import Path
from src._4_layout.balanced_stack import balanced_rows, measure_balanced_stack
from src._4_layout.caption_composition import CaptionCompositionPolicy
from src._4_layout.layout import LayoutEngine, resolve_visual_config, approve_execution_geometry
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.style.caption_style_presets import apply_caption_style_preset, CAPTION_STYLE_PRESETS, CaptionStylePresetName
from src.core.models import Caption, Word, VideoInfo, StyleConfig, LayoutConfig
from src._3_creative.motion.motion_style_plan import MotionStylePlan
from src._5_render.renderer import SubtitleRenderer


def test_ordered_measured_balance_depth_and_attached_tokens():
    widths=[50.,110.,25.,80.,120.,70.];spaces=[0.,10.,10.,10.,10.,10.]
    a=balanced_rows(widths,spaces)
    assert a == balanced_rows(widths,spaces)
    assert 2 <= len(a) <= 4 and [i for r in a for i in r] == list(range(6))
    assert balanced_rows([90.,800.,250.],[0.,10.,10.]) == ((0,),(1,),(2,))
    assert balanced_rows([20.],[0.]) == ((0,),)
    assert balanced_rows([50.,10.,60.],[0.,0.,10.])[0] == (0,1)
    # Equal character counts do not imply equal glyph widths.
    assert balanced_rows([100.,10.,10.,100.],[0.,10.,10.,10.]) != balanced_rows([55.]*4,[0.,10.,10.,10.])


def test_complete_stack_uses_same_measured_slots_and_shared_reveal(tmp_path):
    video=VideoInfo(1280,720,30.,3.)
    style,layout=resolve_visual_config(video,StyleConfig(style_v3=True),LayoutConfig(max_lines=4))
    preset=replace(CAPTION_STYLE_PRESETS[CaptionStylePresetName.REDLINE_KINETIC],primary_font='anton_regular')
    style=replace(apply_caption_style_preset(style,preset),normal_scale=1.,active_scale_delta=0.,creative_accent_roles=(),font_color='#FFFFFF',opening_fade_duration_ms=0)
    layout=replace(layout,max_lines=4)
    composition=CaptionCompositionPolicy(line_gap_multiplier=.8,whole_caption_reveal=True)
    plan=analyze_captions([Caption([Word(w,i*.3,(i+1)*.3) for i,w in enumerate(['Build','one','strong','block'])])])[0]
    lines,roles=measure_balanced_stack(plan,video,style,layout,composition,scale=3.4,max_height_ratio=.54)
    plan=replace(plan,resolved_lines=lines,resolved_word_styles=roles,primary_span=(),keyword_indices=(),v3_hero_index=None,motion_style_plan=MotionStylePlan(caption_enter_enabled=True,caption_enter_duration_ms=60,caption_enter_scale_start=1.,caption_enter_y_offset_ratio=0.,normal_reveal_scale=1.,highlight_reveal_scale=1.))
    engine=LayoutEngine(video,style,layout,composition_policy=composition)
    states=engine.build_dynamic_states([plan]);states,_=approve_execution_geometry(states,[plan],video,style,layout)
    assert states and all(len(s.rendered_words)==4 for s in states)
    assert 2 <= len(lines) <= 4
    assert len({r.scale for r in roles})==1
    assert all(len({w.opacity for w in s.rendered_words})==1 for s in states)
    assert len({tuple((w.x,w.y) for w in s.rendered_words) for s in states})==1
    assert [(w.raw_start,w.raw_end) for w in states[-1].rendered_words]==[(w.start,w.end) for w in plan.caption.words]
    # Real renderer still executes the approved geometry, with no stack logic.
    SubtitleRenderer(video,style).render(states[-1]).save(tmp_path/'stack.png')
