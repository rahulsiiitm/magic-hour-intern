"""Authored grammar, semantic integrity, isolation and actual raster contracts."""
from dataclasses import FrozenInstanceError, asdict, replace
import json
from pathlib import Path

import numpy as np
import pytest

from src._3_creative.design_systems import (
    CINEMATIC_KINETIC_EDITORIAL as SYSTEM, build_registry, resolve_design_system,
    CompositionIntent as C, EvaluationRegion, PresentationMode, VisualRole as R,
    WordPresentation,
)
from src._3_creative.design_systems.resolver import resolve_beats, resolve_roles, select_composition, select_placement
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.placement.placement import PlacementPlanner
from src._3_creative.palette.palette_registry import PaletteId, resolve_palette
from src.core.models import Caption, FrameAnalysis, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from src.core.design_system_execution import execute_design_system
from src._5_render.renderer import SubtitleRenderer


def policy():
    return resolve_design_system(SYSTEM.id, 'motorsport_red', evaluation=True)


def plan(text='Our engines deliver power', primary=(3,), keywords=((1,),)):
    words = [Word(w, i*.4, i*.4+.25) for i,w in enumerate(text.split())]
    return replace(analyze_captions([Caption(words)])[0], primary_span=primary, keyword_spans=keywords)


def test_contracts_are_frozen_and_registry_unique():
    with pytest.raises(FrozenInstanceError):
        SYSTEM.family = 'changed'
    with pytest.raises(FrozenInstanceError):
        policy().variant_id = 'changed'
    with pytest.raises(ValueError, match='Duplicate'):
        build_registry((SYSTEM, SYSTEM))
    with pytest.raises(ValueError):
        replace(SYSTEM, variants=SYSTEM.variants*2)


@pytest.mark.parametrize('change', [dict(id='BAD'), dict(max_mega_words=2),
    dict(motion=('bounce',)*3), dict(seeded_selection=True), dict(deterministic=False),
    dict(compositions=('unknown',)), dict(allowed_placements=('top',)), dict(variants=[])])
def test_invalid_schema(change):
    with pytest.raises(ValueError):
        replace(SYSTEM, **change)


@pytest.mark.parametrize('scales', [(0,1,1.2,1.5,2), (.6,1,1.2,float('nan'),2), (1,2), [1]*5])
def test_invalid_scales(scales):
    with pytest.raises(ValueError):
        replace(SYSTEM.typography, scales=scales)


def test_registry_references_and_deterministic_serialization():
    p = policy()
    assert p.to_json() == policy().to_json()
    assert json.loads(p.to_json())['palette']['accent'] == '#FD060A'
    assert p.palette == resolve_palette(PaletteId.MOTORSPORT_RED)
    with pytest.raises(ValueError):
        replace(SYSTEM.typography, hero_font='absent')
    with pytest.raises(ValueError):
        replace(SYSTEM.typography, body_weight=400)
    for system, variant in [('missing','motorsport_red'), (SYSTEM.id,'missing')]:
        with pytest.raises(ValueError):
            resolve_design_system(system, variant, evaluation=True)
    with pytest.raises(ValueError, match='evaluation-only'):
        resolve_design_system(SYSTEM.id, 'motorsport_red')


def test_semantics_and_scale_color_independence():
    original = plan()
    before = asdict(original)
    roles = resolve_roles(original, (0,1,2,3), policy())
    assert [r.role for r in roles] == [R.SUPPORT,R.KEY,R.BODY,R.HERO]
    assert [r.accent for r in roles] == [False,True,False,False]
    mega = resolve_roles(original, (3,), policy())
    assert mega[0].role is R.MEGA and not mega[0].accent
    red_hero = resolve_roles(replace(original,keyword_spans=((3,),)),(0,1,2,3),policy())
    assert red_hero[-1].role is R.HERO and red_hero[-1].accent
    assert asdict(original) == before


@pytest.mark.parametrize('word', ['A','OUR','IS','I','FOR','ABOUT', "I'm", 'WE'])
def test_function_words_are_only_visually_deemphasized(word):
    original = plan(word+' motors', primary=(), keywords=())
    assert resolve_roles(original,(0,1),policy())[0].role is R.SUPPORT
    emphasized = replace(original,primary_span=(0,))
    assert resolve_roles(emphasized,(0,1),policy())[0].role is R.HERO


@pytest.mark.parametrize('roles,accent,narrow,expected', [
    ([R.HERO],False,False,C.SINGLE_HERO),
    ([R.BODY,R.BODY],False,False,C.COMPACT_PHRASE),
    ([R.BODY,R.KEY],True,False,C.INLINE_ACCENT),
    ([R.SUPPORT,R.HERO],False,False,C.SUPPORT_HERO_STACK),
    ([R.BODY,R.HERO,R.BODY],False,False,C.HERO_SANDWICH),
    ([R.BODY]*4,False,True,C.VERTICAL_BUILD),
    ([R.BODY,R.BODY,R.BODY,R.HERO],False,False,C.ASYMMETRIC_STACK),
])
def test_all_compositions(roles,accent,narrow,expected):
    presentations=tuple(WordPresentation(i,r,accent and i==1) for i,r in enumerate(roles))
    assert select_composition(presentations,narrow=narrow) is expected
    assert select_composition(presentations,narrow=narrow) is expected


def test_beats_timing_density_resets_and_cuts():
    original=plan('Our engines deliver power across every track today',primary=(3,),keywords=((1,),))
    before=asdict(original)
    beats=resolve_beats([original],policy(),duration=5,scene_cuts=(.9,))
    assert beats == resolve_beats([original],policy(),duration=5,scene_cuts=(.9,))
    assert all(len(b.visible_words)<=5 and b.end>b.start for b in beats)
    assert {i for b in beats for i in b.visible_words} == set(range(8))
    assert any(b.scene_cut_inside for b in beats)
    assert all(b.reset_reason != 'scene_cut' for b in beats)
    assert any(b.reset_reason == 'density_limit' for b in beats)
    for b in beats:
        assert all(original.caption.words[i].start <= b.start for i in b.visible_words)
        assert sum(p.role is R.MEGA for p in b.presentation)<=1
    assert asdict(original)==before


def test_pause_punctuation_and_silent_cut_tail():
    p=plan('Engines roar. Drivers focus',primary=(0,),keywords=())
    beats=resolve_beats([p],policy(),duration=3,scene_cuts=(1.6,))
    assert any(b.reset_reason=='punctuation' for b in beats)
    assert beats[-1].end==1.6
    p.caption.words[2].start=1.1
    p.caption.words[2].end=1.15
    beats=resolve_beats([p],policy(),duration=3)
    assert any(b.reset_reason=='pause' for b in beats)


@pytest.mark.parametrize('size', [(1280,534),(720,1280),(320,240)])
def test_render_containment_stability_determinism_and_semantic_integrity(size):
    video=VideoInfo(*size,30,3)
    original=plan()
    before=asdict(original)
    result=execute_design_system([original],policy(),video,LayoutConfig())
    states,placements,report,style=result
    again=execute_design_system([original],policy(),video,LayoutConfig())
    assert report==again[2]
    assert asdict(original)==before
    assert len({tuple(s['base_xy']) for s in report['states']})==1
    renderer=SubtitleRenderer(video,style)
    for state, other in zip(states,again[0]):
        image=renderer.render(state)
        assert image.tobytes()==renderer.render(other).tobytes()
        bbox=image.getbbox(); assert bbox
        assert 0<bbox[0]<bbox[2]<video.width and 0<bbox[1]<bbox[3]<video.height
        assert all(w.opacity==1 and w.y_offset==0 for w in state.rendered_words)
        assert not state.visual_style.enable_animation


def test_interstitial_uses_existing_renderer():
    video=VideoInfo(640,360,30,3)
    p=replace(policy(),presentation_mode=PresentationMode.TYPOGRAPHIC_INTERSTITIAL)
    states,_,_,style=execute_design_system([plan()],p,video,LayoutConfig())
    assert SubtitleRenderer(video,style).render(states[0]).getpixel((0,0))==(0,0,0,255)
    assert states[0].background_color=='#000000'


def test_ordinary_production_does_not_receive_upper_regions():
    video=VideoInfo(1280,720,30,3)
    planner=PlacementPlanner(video,LayoutConfig(),production=True)
    zeros=np.zeros((72,128),dtype=np.float32)
    frame=FrameAnalysis(.2,6,128,72,zeros,zeros,zeros)
    placements=planner.plan([plan()],[frame],[(300,80)])
    assert placements
    assert all(not name.startswith(('top','upper')) for p in placements for name in p.scores)
    config=PipelineConfig('in.mp4','out.mp4',StyleConfig(),LayoutConfig())
    assert config.design_system_evaluation is None


def test_placement_uses_visual_evidence():
    video=VideoInfo(1280,720,30,3)
    from src._4_layout.design_system_layout import compile_beat_layout
    p=plan();beat=resolve_beats([p],policy(),duration=3)[0]
    _,candidates,_,_=compile_beat_layout(p,beat,policy(),video,LayoutConfig())
    mask=np.zeros((72,128),dtype=np.float32);mask[:,:64]=1
    frame=FrameAnalysis(.2,6,128,72,mask,mask,np.zeros_like(mask),face_map=mask)
    selected,_=select_placement(candidates,[frame],video,policy(),start=0,end=2,composition=beat.composition)
    assert selected.name.endswith('right')


def test_no_reference_specific_phrases_in_runtime():
    root=Path(__file__).parents[1]/'src'/'_3_creative'/'design_systems'
    source='\n'.join(p.read_text(encoding='utf-8') for p in root.glob('*.py'))
    assert all(phrase not in source.lower() for phrase in ['daytona','sonny hayes','formula one','gambling junkie'])


def test_coalescing_preserves_coverage_without_short_intermediate_flashes():
    p=plan('A strong engine wins',primary=(2,),keywords=())
    p.caption.words[:]=[Word(w,t,t+.08) for w,t in zip(p.caption.text.split(),(0,.21,.23,.46))]
    beats=resolve_beats([p],policy(),duration=2)
    assert all(b.end-b.start>=.220-1e-8 for b in beats[:-1])
    assert {i for b in beats for i in b.visible_words}==set(range(4))
    assert all(p.caption.words[i].start<=b.start for b in beats for i in b.visible_words)


def test_pipeline_rejects_normal_evaluation():
    from src.pipeline import run_pipeline
    config=PipelineConfig('absent.mp4','out.mp4',StyleConfig(style_v3=True),LayoutConfig(),
        subtitle_mode='normal',design_system_evaluation=(SYSTEM.id,'motorsport_red'))
    with pytest.raises(ValueError,match='CREATIVE'):
        run_pipeline(config,video_info=VideoInfo(640,360,30,3))


def test_pipeline_evaluation_uses_real_layout_and_existing_compositor(monkeypatch,tmp_path):
    import src.pipeline as pipeline
    from types import SimpleNamespace
    from src._3_creative.semantics.creative_profile import VisualDensity,VisualCharacter
    source=tmp_path/'source.mp4';source.write_bytes(b'probe supplied by test')
    words=plan().caption.words
    monkeypatch.setattr(pipeline,'transcribe',lambda *a,**k:words)
    monkeypatch.setattr(pipeline,'align_words',lambda *a,**k:words)
    monkeypatch.setattr(pipeline,'analyze_word_prominence',lambda *a,**k:())
    monkeypatch.setattr(pipeline,'sample_visual_intent',lambda *a,**k:(VisualDensity.MEDIUM,VisualCharacter.NEUTRAL))
    monkeypatch.setattr(pipeline,'VisionAnalyzer',lambda *a,**k:SimpleNamespace(analyze=lambda *a:[]))
    composed=[];diagnostics=[]
    monkeypatch.setattr(pipeline,'compose',lambda **kwargs:composed.append(kwargs))
    config=PipelineConfig(source,tmp_path/'out.mp4',StyleConfig(style_v3=True),LayoutConfig(),
        design_system_evaluation=(SYSTEM.id,'motorsport_red'))
    pipeline.run_pipeline(config,video_info=VideoInfo(640,360,30,3),diagnostics_callback=diagnostics.append)
    assert composed and composed[0]['states']
    assert diagnostics[0].creative_diagnostics['planner_type']=='design-system-evaluation'
    assert not composed[0]['style'].enable_animation
    for p in diagnostics[0].caption_plans:
        assert p.caption.words


def test_missing_reference_output_scores_zero():
    from scripts.evaluate_design_system import compare_annotation
    reference=json.loads((Path(__file__).parents[1]/'benchmarks/reference_designs/cinematic_kinetic_editorial/f1_reference_annotation.json').read_text())
    report=compare_annotation(reference,[])
    assert report['metrics']['composition_agreement']['mean']==0
    assert report['metrics']['accent_role_agreement']['mean']==0
    assert report['metrics']['scale_role_agreement']['n']==85
