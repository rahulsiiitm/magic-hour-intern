"""Manual serif/rail identity and the immutable measured execution boundary."""
from dataclasses import replace, asdict
from math import floor
from unittest.mock import patch
import pytest
from src.core.models import Caption, Word, VideoInfo, StyleConfig, LayoutConfig
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.style.template_registry import TEMPLATE_CATALOG, LAUNCH_TEMPLATE_IDS, resolve_production_template
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from src._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from src._3_creative.creative_plan_io import load_creative_plan, save_creative_plan
from src._3_creative.creative_plan_replay import build_states_from_creative_plan
from src._4_layout.layout import resolve_visual_config, LayoutEngine, approve_execution_geometry
from src._5_render.renderer import SubtitleRenderer
from src._3_creative.typography.typography import FONT_REGISTRY


def context(video=None):
    video=video or VideoInfo(1886,1060,30,20.)
    template=TEMPLATE_CATALOG['serif_rail']
    style,layout=resolve_visual_config(video,StyleConfig(style_v3=True),LayoutConfig())
    style=apply_caption_style_preset(style,template.preset)
    style,layout=apply_template_execution_settings(style,layout,template,video)
    phrases=['Your powerful promise','Breaking old habits','A difficult decision','Build better discipline','Never ignore emotions','Stop negative thoughts','A strong connection','Your remarkable courage']
    plans=analyze_captions([Caption([Word(w,i*2+j*.35,i*2+(j+1)*.35) for j,w in enumerate(text.split())]) for i,text in enumerate(phrases)])
    return video,template,style,layout,plans


def test_canonical_identity_alias_and_verified_fonts():
    assert len(LAUNCH_TEMPLATE_IDS)==6 and 'serif_rail' in LAUNCH_TEMPLATE_IDS
    assert 'clean-editorial' not in TEMPLATE_CATALOG
    selected=resolve_production_template(explicit_template='clean-editorial')
    assert selected.template is TEMPLATE_CATALOG['serif_rail'] and selected.version==2
    assert FONT_REGISTRY[selected.template.preset.hero_font].family=='Cormorant Garamond'
    assert FONT_REGISTRY[selected.template.preset.hero_font].weight==600
    assert FONT_REGISTRY[selected.template.preset.primary_font].family=='Inter'
    assert FONT_REGISTRY[selected.template.preset.primary_font].weight==500


def test_selection_and_adaptation_do_not_consume_category():
    assert resolve_production_template(profile=object(),explicit_template='serif_rail').template_id=='serif_rail'
    # Adaptation explicitly uses category=None, never category-specific budgets.
    video,t,s,l,plans=context()
    from src._3_creative.semantics.phrase_prominence import resolve_phrase_prominence
    with patch('src._3_creative.style.serif_treatments.resolve_phrase_prominence',wraps=resolve_phrase_prominence) as rank:
        adapt_template_plans(plans,t,style=s,layout=l,video_info=video)
    assert rank.call_args.kwargs['category'] is None


@pytest.mark.parametrize('dimensions',[(1886,1060),(720,1280)])
def test_headline_budget_roles_geometry_and_speech(dimensions):
    v,t,s,l,plans=context(VideoInfo(*dimensions,30,20.))
    speech=[asdict(p.caption) for p in plans]
    output=adapt_template_plans(plans,t,style=s,layout=l,video_info=v)
    assert output==adapt_template_plans(plans,t,style=s,layout=l,video_info=v)
    assert output==adapt_template_plans(output,t,style=s,layout=l,video_info=v)
    assert speech==[asdict(p.caption) for p in output]
    headlines=[i for i,p in enumerate(output) if p.design_intensity=='HEADLINE']
    assert 0<len(headlines)<=floor(len(plans)*t.emphasis_fraction)
    assert all(b-a>1 for a,b in zip(headlines,headlines[1:]))
    states=LayoutEngine(v,s,l,composition_policy=t.composition).build_dynamic_states(output)
    states,_=approve_execution_geometry(states,output,v,s,l)
    for p in output:
        assert sorted(k for row in p.resolved_lines for k in row.indices)==list(range(len(p.caption.words)))
        assert all(role.color==s.font_color for role in p.resolved_word_styles)
        assert not p.primary_span and not p.keyword_indices
        block=[state for state in states if p.caption.start<=state.start<p.caption.end]
        assert len({state.decoration_lines for state in block})==1
        positions={}
        for state in block:
            for w in state.rendered_words:
                assert positions.setdefault(w.raw_start,(w.x,w.y))==(w.x,w.y)
                assert w.y_offset==0
        if p.design_intensity=='HEADLINE':
            assert block[0].decoration_lines
            assert next(row for row in p.resolved_lines if row.divider_after).gap_after_em>2
            assert p.resolved_lines[0].reveal_at_block_start
            assert p.resolved_word_styles[p.resolved_lines[0].indices[0]].scale>2*p.resolved_word_styles[next(row for row in p.resolved_lines if not row.reveal_at_block_start).indices[0]].scale
        else:
            assert not block[0].decoration_lines


def test_saved_replay_has_no_reselection_and_preserves_pixels(tmp_path):
    v,t,s,l,plans=context()
    draft=compile_creative_plan(plans,v,style=s,layout=l,template=t)
    projected,_,s=creative_plan_to_layout_input(draft,plans,s)
    states=LayoutEngine(v,s,l,composition_policy=t.composition).build_dynamic_states(projected)
    states,_=approve_execution_geometry(states,projected,v,s,l)
    source=tmp_path/'source.mp4';source.write_bytes(b'source identity')
    final=finalize_creative_plan(draft,states=states,plans=projected,style=s,layout=l,video_info=v,source_video=source,composition=t.composition)
    path=tmp_path/'plan.json';save_creative_plan(final,path);loaded=load_creative_plan(path)
    assert loaded.template_id=='serif_rail' and loaded.template_revision==2
    with patch('src._3_creative.style.serif_treatments.compile_serif_treatments',side_effect=AssertionError('planning during replay')),patch('src._4_layout.layout.LayoutEngine.build_dynamic_states',side_effect=AssertionError('layout during replay')):
        replay=build_states_from_creative_plan(loaded,v)
    assert replay==states
    renderer=SubtitleRenderer(v,s)
    for a,b in zip(states[::20],replay[::20]):
        assert renderer.render(a).tobytes()==renderer.render(b).tobytes()


def test_weak_connective_headings_do_not_spend_budget():
    v,t,s,l,_=context()
    plans=analyze_captions([Caption([Word('brand',i*2,i*2+.3),Word('new',i*2+.3,i*2+.6)]) for i in range(8)])
    output=adapt_template_plans(plans,t,style=s,layout=l,video_info=v)
    assert all(p.design_composition=='support_only' for p in output)


def test_long_headline_fits_without_shrinking_support():
    v,t,s,l,_=context(VideoInfo(720,1280,30,20.))
    plans=analyze_captions([Caption([Word(w,i*2+j*.3,i*2+(j+1)*.3)
                                   for j,w in enumerate('ASUS ROG Zephyrus Duo'.split())]) for i in range(6)])
    output=adapt_template_plans(plans,t,style=s,layout=l,video_info=v)
    assert any(p.design_intensity=='HEADLINE' for p in output)
    states=LayoutEngine(v,s,l,composition_policy=t.composition).build_dynamic_states(output)
    states,_=approve_execution_geometry(states,output,v,s,l)
    assert all(w.scale*(state.visual_style or s).font_size>=24
               for state in states for w in state.rendered_words)


def test_template_bounds_existing_candidate_vocabulary():
    import numpy as np
    from src.core.models import FrameAnalysis
    from src._3_creative.placement.placement import PlacementPlanner
    v,t,s,l,plans=context()
    output=adapt_template_plans(plans,t,style=s,layout=l,video_info=v)
    engine=LayoutEngine(v,s,l,composition_policy=t.composition)
    empty=np.zeros((20,20),dtype=np.uint8)
    frames=[FrameAnalysis(0.,0,20,20,empty,empty,empty,foreground_map=empty)]
    planner=PlacementPlanner(v,l,production=True,allowed_placements=t.allowed_placements)
    placements=planner.plan(output,frames,[engine.measure_dynamic_caption(p) for p in output])
    assert t.allowed_placements==('bottom-center',)
    assert all(p.placement.name=='bottom-center' and set(p.scores)=={'bottom-center'} for p in placements)
    with pytest.raises(ValueError,match='no supported candidates'):
        PlacementPlanner(v,l,production=True,allowed_placements=('invented-anchor',)).plan(output,frames,[(400,300)]*len(output))
