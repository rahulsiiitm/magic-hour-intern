"""Microtype identity, policy safety, and sealed replay contracts."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from src.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, ContentCategory
from src._3_creative.style.template_registry import resolve_production_template, TEMPLATE_CATALOG, LAUNCH_TEMPLATE_IDS
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from src._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from src._3_creative.creative_plan_replay import build_states_from_creative_plan
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src._3_creative.typography.typography import FONT_REGISTRY
from src._3_creative.placement.placement import PlacementPlanner, PlacementPreference
from src._3_creative.style.style_profiles import CaptionStability


def fixture():
    template = resolve_production_template(explicit_template='monochrome_microtype').template
    video = VideoInfo(1886,1060,30,10.)
    style, layout = resolve_visual_config(video,StyleConfig(style_v3=True),LayoutConfig(max_lines=2))
    style = apply_caption_style_preset(style,template.preset)
    style, layout = apply_template_execution_settings(style,layout,template,video)
    plans = analyze_captions([Caption([Word(t,i*2+j*.3,i*2+(j+1)*.3) for j,t in enumerate(p.split())])
        for i,p in enumerate(['This is ASUS', 'Three powerful changes', 'quiet space near the subject'])])
    return template,video,style,layout,plans


def test_identity_alias_font_casing_and_bounded_scale():
    template,video,style,layout,plans = fixture()
    assert len(LAUNCH_TEMPLATE_IDS)==7
    assert 'cinematic-minimal' not in TEMPLATE_CATALOG
    assert resolve_production_template(explicit_template='monochrome_microtype').template is template
    face=FONT_REGISTRY[template.preset.primary_font]
    assert face.family=='Inter' and face.weight==400 and face.path.name=='Inter_18pt-Regular.ttf'
    assert not style.uppercase and style.font_path==style.editorial_font_path==style.numeric_font_path
    assert 24<=style.font_size<=36 and layout.max_scale==layout.min_scale==1
    inline=resolve_production_template(explicit_template='inline_accent').template
    base,_=resolve_visual_config(video,StyleConfig(style_v3=True),LayoutConfig())
    assert style.font_size < apply_caption_style_preset(base,inline.preset).font_size*.7
    huge,_=apply_template_execution_settings(replace(style,font_size=1000),layout,template,video)
    assert huge.font_size==36
    tiny,_=apply_template_execution_settings(replace(style,font_size=1),layout,template,video)
    assert tiny.font_size==24


def test_category_neutral_no_emphasis_and_original_speech():
    template,video,style,layout,plans=fixture()
    adapted=adapt_template_plans(plans,template)
    assert [p.caption for p in adapted]==[p.caption for p in plans]
    assert all(not p.primary_span and not p.keyword_spans and p.v3_hero_index is None for p in adapted)
    a=compile_creative_plan(plans,video,style=style,layout=layout,template=template,category=ContentCategory.PRODUCT_TECH)
    b=compile_creative_plan(plans,video,style=style,layout=layout,template=template,category=ContentCategory.PODCAST_INTERVIEW)
    assert a.captions==b.captions and a.typography==b.typography


def test_monochrome_stable_execution_and_catalog_independent_replay(tmp_path):
    from types import SimpleNamespace
    from src._3_creative.style.template_adaptation import resolve_monochrome_polarity
    template,video,style,layout,plans=fixture()
    draft=compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    plans,_,style=creative_plan_to_layout_input(draft,plans,style)
    states=LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(plans)
    frames=[SimpleNamespace(timestamp=t,gray_map=np.full((90,160),220,dtype=np.uint8),map_width=160,map_height=90)
            for t in [0.,.5,1.,2.,2.5,3.,4.,4.5,5.,6.]]
    states,_=resolve_monochrome_polarity(states,plans,style,video,frames)
    assert all(w.resolved_color=='#252525' for s in states for w in s.rendered_words)
    assert any(w.text=='ASUS' for s in states for w in s.rendered_words)
    for s in states:
        for w in s.rendered_words:
            assert w.scale==1 and w.y_offset==0
            color=w.resolved_color
            assert color[1:3]==color[3:5]==color[5:7]
    source=tmp_path/'source.mp4';source.write_bytes(b'source identity')
    final=finalize_creative_plan(draft,states=states,plans=plans,style=style,layout=layout,
        video_info=video,source_video=source,composition=template.composition)
    path=tmp_path/'plan.json';save_creative_plan(final,path);loaded=load_creative_plan(path)
    assert loaded.template_id=='monochrome_microtype' and loaded.template_revision==2
    with patch('src._3_creative.style.template_registry.TEMPLATE_CATALOG',{}), patch(
        'src._3_creative.style.template_adaptation.adapt_template_plans',side_effect=AssertionError('inference')), patch(
        'src._3_creative.style.template_adaptation.resolve_monochrome_polarity',side_effect=AssertionError('polarity inference')):
        assert build_states_from_creative_plan(loaded,video)==list(final.approved_states)


def test_existing_portrait_planner_honors_contextual_preference_without_weakening_safety():
    template,_,_,layout,_=fixture()
    preference=PlacementPreference(template.preferred_regions,CaptionStability.HIGH,True,.08,template.default_placement)
    planner=PlacementPlanner(VideoInfo(720,1280,30,10),layout,production=True,preference=preference)
    metrics={name:dict(head=0.,person=0.,object_foreground=0.,clutter=0.,motion=0.)
             for name in ('middle-center','bottom-center')}
    qualities={'middle-center':.9,'bottom-center':.9}
    best=planner._safe_choice(metrics,qualities)
    assert best=='middle-center'
    assert planner._new_anchor_choice(metrics,qualities,best,apply_portrait_tiebreak=True)[0]=='middle-center'
    metrics['middle-center']['head']=1.
    assert planner._safe_choice(metrics,qualities)=='bottom-center'


def test_polarity_is_monochrome_stable_per_block_and_keeps_geometry():
    from types import SimpleNamespace
    from src._3_creative.style.template_adaptation import resolve_monochrome_polarity
    template,video,style,layout,plans=fixture()
    draft=compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    plans,_,style=creative_plan_to_layout_input(draft,plans,style)
    states=LayoutEngine(video,style,layout).build_dynamic_states(plans)
    frames=[SimpleNamespace(timestamp=t,gray_map=np.full((90,160),220,dtype=np.uint8),map_width=160,map_height=90)
            for t in [0.,.5,1.,2.,2.5,3.,4.,4.5,5.,6.]]
    adapted,records=resolve_monochrome_polarity(states,plans,style,video,frames)
    assert records and all(r['palette']=='microtype-monochrome-dark' for r in records)
    assert all(w.resolved_color=='#252525' for s in adapted for w in s.rendered_words)
    assert [(w.x,w.y,w.scale,w.text,w.raw_start) for s in states for w in s.rendered_words]==[(w.x,w.y,w.scale,w.text,w.raw_start) for s in adapted for w in s.rendered_words]
    fallback,_=resolve_monochrome_polarity(states,plans,style,video,[])
    assert all(w.resolved_color=='#D8D8D8' for s in fallback for w in s.rendered_words)
