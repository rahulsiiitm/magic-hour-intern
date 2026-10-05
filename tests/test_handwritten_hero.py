"""Manual handwritten identity, selective hierarchy and sealed execution."""
from dataclasses import replace
from math import floor
from unittest.mock import patch
from types import SimpleNamespace
import pytest

from src.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, ContentCategory, ExpressionType
from src._3_creative.style.template_registry import resolve_production_template, TEMPLATE_CATALOG, LAUNCH_TEMPLATE_IDS
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from src._3_creative.style.handwritten_treatments import compile_handwritten_treatments, _RankedFocus
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from src._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from src._3_creative.creative_plan_replay import build_states_from_creative_plan
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src._3_creative.typography.typography import FONT_REGISTRY


def fixture():
    template = resolve_production_template(explicit_template='handwritten_hero').template
    video = VideoInfo(1886, 1060, 30, 61.)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    phrases = ['This matters in love', 'A dangerous mistake',
               'A powerful change', 'Love', 'A real risk'] * 4
    plans = analyze_captions([Caption([Word(t, i*3+j*.3, i*3+(j+1)*.3)
                             for j,t in enumerate(text.split())]) for i,text in enumerate(phrases)])
    return template, video, style, layout, plans


def test_identity_registered_faces_no_genre_routing_and_restrained_motion():
    template, _, style, layout, _ = fixture()
    assert len(LAUNCH_TEMPLATE_IDS) == 6 and template.version == 3
    assert 'tech-premium' not in TEMPLATE_CATALOG
    assert resolve_production_template(explicit_template='handwritten_hero').template is template
    support = FONT_REGISTRY[template.preset.primary_font]
    assert (support.family, support.weight, support.path.name) == ('Kalam', 400, 'Kalam-Regular.ttf')
    assert FONT_REGISTRY[template.preset.hero_font].path.name == 'DancingScript-Bold.ttf'
    assert not style.uppercase and not template.composition.hero_uppercase
    assert style.font_color == '#FFFFFF' and style.highlight_color == '#ADFF00'
    assert layout.max_lines == 3 and layout.max_scale == 1
    assert not template.motion.caption_enter_enabled
    assert template.motion.normal_reveal_scale == template.motion.highlight_reveal_scale == 1
    assert template.motion.caption_enter_y_offset_ratio == 0
    assert resolve_production_template().template_id == 'normal-subtitle'


def test_budgets_recovery_roles_and_unchanged_speech():
    template, _, _, _, plans = fixture()
    ranked = [replace(p, primary_span=(len(p.caption.words)-1,), hero_score=20.-i*.1)
              for i,p in enumerate(plans)]
    adapted = adapt_template_plans(ranked, template,
        [[SimpleNamespace(score=.8,acoustic_score=.8) for w in p.caption.words] for p in ranked])
    assert adapted == adapt_template_plans(adapted, template)
    strong = [i for i,p in enumerate(adapted) if p.design_intensity != 'BASE']
    heroes = [i for i,p in enumerate(adapted) if p.design_intensity == 'HERO']
    assert len(strong) <= floor(len(plans)*.35) and len(heroes) <= floor(len(plans)*.15)
    assert heroes and all(b-a>1 for a,b in zip(strong,strong[1:]))
    assert all(adapted[b].caption.start-adapted[a].caption.start >= 6 for a,b in zip(heroes,heroes[1:]))
    assert [p.caption for p in adapted] == [p.caption for p in plans]
    for p in adapted:
        assert len(p.resolved_word_styles) == len(p.caption.words)
        assert sum(w.color == '#ADFF00' for w in p.resolved_word_styles) <= 3
        if p.resolved_lines:
            assert [k for row in p.resolved_lines for k in range(row.word_start,row.word_end)] == list(range(len(p.caption.words)))
        if p.design_intensity == 'BASE':
            assert all(w.color == '#FFFFFF' and w.scale == 1. for w in p.resolved_word_styles)


def test_vocabulary_is_ordered_measured_and_preserves_role_casing():
    template, video, style, layout, plans = fixture()
    # Controlled prominence tests grammar capabilities, not random selection.
    selected = [replace(p, primary_span=(key,), hero_score=20.)
                for p,key in zip(plans, [2,0,1,0,2]*4)]
    adapted = compile_handwritten_treatments(selected, template,
        word_prominence=[[SimpleNamespace(score=.8,acoustic_score=.8) for w in p.caption.words] for p in selected])
    accent = replace(plans[0], caption=Caption([Word(t,j*.3,(j+1)*.3) for j,t in enumerate('more than a memory'.split())]), expression_types=(ExpressionType.NONE,)*4)
    accent_adapted = compile_handwritten_treatments([accent, *[replace(accent, caption=Caption([Word('ordinary', i*3.,i*3.+.5)]), expression_types=(ExpressionType.NONE,)) for i in range(1,4)]], template, word_prominence=[[SimpleNamespace(score=.8,acoustic_score=.8)]*4])
    assert accent_adapted[0].design_intensity == 'ACCENT'
    assert accent_adapted[0].design_composition == 'clean_focal_rows'
    assert 'handwritten_below_support' in {p.design_composition for p in adapted}
    adapted += accent_adapted
    beside = replace(selected[0], caption=Caption([Word('A',0.,.3), Word('Promise',.3,.8)]), primary_span=(1,))
    assert compile_handwritten_treatments([beside],template)[0].design_composition == 'clean_inline'
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    states = engine.build_dynamic_states(adapted)
    texts = {w.text for s in states for w in s.rendered_words}
    assert 'This' in texts and 'love' in texts
    assert all(w.y_offset == 0 for s in states for w in s.rendered_words)


def test_category_independent_compilation_and_final_replay(tmp_path):
    template, video, style, layout, plans = fixture()
    a = compile_creative_plan(plans,video,style=style,layout=layout,template=template,category=ContentCategory.PRODUCT_TECH)
    b = compile_creative_plan(plans,video,style=style,layout=layout,template=template,category=ContentCategory.PODCAST_INTERVIEW)
    assert a.captions == b.captions and a.typography == b.typography
    projected, _, style = creative_plan_to_layout_input(a, plans, style)
    states = LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(projected)
    source = tmp_path/'source.mp4'; source.write_bytes(b'identity')
    final = finalize_creative_plan(a,states=states,plans=projected,style=style,layout=layout,
                                  video_info=video,source_video=source,composition=template.composition)
    path = tmp_path/'plan.json'; save_creative_plan(final,path); loaded = load_creative_plan(path)
    assert loaded.template_id == 'handwritten_hero' and loaded.template_revision == 3
    assert loaded.captions == final.captions
    assert not loaded.execution_data["execution_composition"].hero_uppercase
    with patch('src._3_creative.style.template_registry.TEMPLATE_CATALOG', {}), patch(
        'src._3_creative.style.template_adaptation.adapt_template_plans', side_effect=AssertionError('re-adaptation')):
        assert build_states_from_creative_plan(loaded,video) == list(final.approved_states)


def test_foreign_compiled_roles_cannot_bypass_handwritten_identity():
    from src.core.models import ResolvedWordStyle
    template, _, _, _, plans = fixture()
    foreign = [replace(p, design_intensity='HERO', design_composition='inline_build',
                       resolved_word_styles=tuple(ResolvedWordStyle('foreign-font',5.,'#FD060A')
                                                  for _ in p.caption.words)) for p in plans]
    adapted = adapt_template_plans(foreign,template)
    assert all(p.resolved_word_styles and all(w.color in ('#FFFFFF','#ADFF00')
               and w.font_path != 'foreign-font' for w in p.resolved_word_styles) for p in adapted)


def test_saved_legacy_plan_keeps_original_design_after_catalog_migration(tmp_path):
    from src._3_creative.style.template_registry import CaptionTemplateSpec
    from src._3_creative.style.caption_style_presets import CAPTION_STYLE_PRESETS, CaptionStylePresetName
    _, video, _, layout, plans = fixture()
    legacy = CaptionTemplateSpec('tech-premium', CAPTION_STYLE_PRESETS[CaptionStylePresetName.TECH_PREMIUM])
    style, _ = resolve_visual_config(video,StyleConfig(style_v3=True),layout)
    style = apply_caption_style_preset(style,legacy.preset)
    draft = compile_creative_plan(plans,video,style=style,layout=layout,template=legacy)
    projected, _, style = creative_plan_to_layout_input(draft,plans,style)
    states = LayoutEngine(video,style,layout).build_dynamic_states(projected)
    source = tmp_path/'source.mp4';source.write_bytes(b'legacy identity')
    final = finalize_creative_plan(draft,states=states,plans=projected,style=style,layout=layout,
                                  video_info=video,source_video=source)
    path = tmp_path/'legacy.json';save_creative_plan(final,path);loaded=load_creative_plan(path)
    assert loaded.template_id == 'tech-premium' and loaded.template_revision == 1
    assert loaded.execution_style.highlight_color == style.highlight_color != '#ADFF00'
    assert build_states_from_creative_plan(loaded,video) == list(final.approved_states)


@pytest.mark.parametrize('dimensions', [(720,1280), (1886,1060)])
def test_long_hero_footprint_is_contained_and_reveals_keep_fixed_slots(dimensions):
    from src.core.models import Placement, PlacementPlan
    from src._4_layout.layout import approve_execution_geometry
    from src._5_render.renderer import SubtitleRenderer
    template, _, _, _, plans = fixture()
    video = VideoInfo(*dimensions,30.,61.)
    style, layout = resolve_visual_config(video,StyleConfig(style_v3=True),LayoutConfig(margin_x=48))
    style = apply_caption_style_preset(style,template.preset)
    style, layout = apply_template_execution_settings(style,layout,template,video)
    caption = Caption([Word('A',0.,.3), Word('Transformation',.3,.8), Word('matters',.8,1.2)])
    selected = replace(plans[0],caption=caption,primary_span=(1,),hero_score=99.)
    # A full video budget allows this long hero; no speech is dropped to fit it.
    with patch('src._3_creative.style.handwritten_treatments._focus_candidates',
               side_effect=lambda p,a,topics=(): [_RankedFocus(20.,p.primary_span or (0,),('controlled-geometry',),12.,8.,.8,True,p.primary_span or (0,))]):
        plan = compile_handwritten_treatments([selected,*plans[1:]],template)[0]
    assert plan.design_intensity == 'HERO'
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    width,height = engine.measure_dynamic_caption(plan)
    proposed = Placement('middle-right',video.width-width,450,width,height)
    states = engine.build_dynamic_states([plan],[PlacementPlan(plan,proposed)])
    states, _ = approve_execution_geometry(states,[plan],video,style,layout)
    positions = {}
    for state in states:
        for word in state.rendered_words:
            assert positions.setdefault(word.raw_start,(word.x,word.y)) == (word.x,word.y)
    # Padded render reveals overflowing ink which ordinary frame clipping hides.
    pad = 100
    renderer = SubtitleRenderer(replace(video,width=video.width+pad*2,height=video.height+pad*2),style)
    settled = max(states,key=lambda s:(len(s.rendered_words),sum(w.opacity for w in s.rendered_words)))
    shifted = replace(settled,rendered_words=[replace(w,x=w.x+pad,y=w.y+pad) for w in settled.rendered_words])
    ink = renderer.render(shifted).getchannel('A').getbbox()
    assert ink and pad+layout.margin_x <= ink[0] < ink[2] <= pad+video.width-layout.margin_x
    assert pad <= ink[1] < ink[3] <= pad+video.height
    assert {w.text for w in settled.rendered_words} == {'A','Transformation','matters'}


def test_display_script_role_reserved_for_rare_hero_and_generic_prosody_cannot_earn_it():
    template, _, _, _, plans = fixture()
    generic = ['a brand new laptop', 'this will happen', 'you must have realized']
    quiet = [replace(plans[0],caption=Caption([Word(t,i*2+j*.2,i*2+(j+1)*.2)
             for j,t in enumerate(text.split())]),hero_score=99.)
             for i,text in enumerate(generic*5)]
    out = compile_handwritten_treatments(quiet,template,
        word_prominence=[[SimpleNamespace(score=1.) for w in p.caption.words] for p in quiet])
    assert all(p.design_intensity != 'HERO' for p in out)
    assert all('DancingScript' not in w.font_path for p in out for w in p.resolved_word_styles)
    ranked = [replace(p,hero_score=20.) for p in plans]
    out = compile_handwritten_treatments(ranked,template,
        word_prominence=[[SimpleNamespace(score=.8,acoustic_score=.8) for w in p.caption.words] for p in ranked])
    for p in out:
        script = [w for w in p.resolved_word_styles if 'DancingScript' in w.font_path]
        assert bool(script) == (p.design_intensity == 'HERO')
        assert all(w.color == '#ADFF00' for w in script)
        if script and len(p.primary_span) < len(p.caption.words):
            support = [w for k,w in enumerate(p.resolved_word_styles) if k not in p.primary_span]
            assert min(w.scale for w in script) / max(w.scale for w in support) >= 1.8


def test_short_structural_unit_preserves_speech_order():
    template, _, _, _, plans = fixture()
    caption = Caption([Word(t,j*.3,(j+1)*.3) for j,t in enumerate('A turning point'.split())])
    p = replace(plans[0],caption=caption,hero_score=20.)
    out = compile_handwritten_treatments([p,*plans[1:]],template,
        word_prominence=[[SimpleNamespace(score=.8,acoustic_score=.8)]*3])
    assert out[0].design_intensity == 'HERO'
    assert out[0].primary_span == (1,2)
    assert out[0].caption == caption
    assert len([w for w in out[0].resolved_word_styles if 'DancingScript' in w.font_path]) == 2


def test_handwritten_readability_never_adds_script_outline():
    template, video, style, layout, _ = fixture()
    # The authored template disables strokes before execution is finalized.
    assert style.outline_width == style.outline_alpha == 0
    assert style.backplate_padding_ratio == .04
    from src._3_creative.style.visual_style_plan import resolve_visual_style_plan
    visual = resolve_visual_style_plan(video,style,caption_style_preset=template.preset)
    assert not visual.contrast_policy.allow_edge_strengthening
    assert visual.contrast_policy.target_contrast_ratio == 4.5
    assert visual.contrast_policy.allow_backing
    assert visual.edge.width_px == 0


def test_head_clearance_uses_existing_interior_anchors_without_face_facing():
    import numpy as np
    from src.core.models import FrameAnalysis, FaceDirectionEvidence
    from src._3_creative.placement.placement import PlacementPlanner
    template, video, style, layout, plans = fixture()
    empty = np.zeros((60,100),dtype=np.uint8)
    frames = [FrameAnalysis(float(i),i*30,100,60,empty,empty,empty,
        person_confidence=.9,face_directions=(FaceDirectionEvidence((.1,.3,.8,.58),'right',.95),))
        for i in range(61)]
    planner = PlacementPlanner(video,layout,production=True,face_clearance_ratio=.045)
    out = planner.plan(plans,frames,[(550,180)]*len(plans))
    assert out == planner.plan(plans,frames,[(550,180)]*len(plans))
    assert all(not p.placement.name.startswith(('FACE_','top','upper')) for p in out)
    pad = min(video.width,video.height)*.045
    face = (.1*video.width-pad,.3*video.height-pad,.8*video.width+pad,.58*video.height+pad)
    for p in out:
        q=p.placement
        assert not (q.x < face[2] and q.x+q.width > face[0]
                    and q.y < face[3] and q.y+q.height > face[1])


def test_finalized_revision_two_does_not_acquire_revision_three_roles(tmp_path):
    template,video,style,layout,plans = fixture()
    old = replace(template,version=2,handwritten_grammar=False,
        preset=replace(template.preset,primary_font='library_kalam_kalam_regular',hero_font='anton_regular'),
        composition=replace(template.composition,hero_uppercase=True))
    style = apply_caption_style_preset(style,old.preset)
    draft = compile_creative_plan(plans,video,style=style,layout=layout,template=old)
    projected,_,style = creative_plan_to_layout_input(draft,plans,style)
    states = LayoutEngine(video,style,layout,composition_policy=old.composition).build_dynamic_states(projected)
    source=tmp_path/'source.mp4';source.write_bytes(b'old sealed execution')
    final=finalize_creative_plan(draft,states=states,plans=projected,style=style,layout=layout,
        video_info=video,source_video=source,composition=old.composition)
    path=tmp_path/'old.json';save_creative_plan(final,path)
    loaded=load_creative_plan(path)
    assert loaded.template_revision == 2
    assert 'Kalam' in loaded.execution_style.font_path
    with patch('src._3_creative.style.template_adaptation.adapt_template_plans',side_effect=AssertionError('re-style')):
        assert build_states_from_creative_plan(loaded,video) == list(final.approved_states)


def test_context_and_recurring_concepts_can_earn_accent_without_hero_quota():
    from src._3_creative.style.handwritten_treatments import _focus_candidates
    template,_,_,_,plans=fixture()
    caption=Caption([Word(t,j*.3,(j+1)*.3) for j,t in enumerate('the risk of resilience'.split())])
    plan=replace(plans[0],caption=caption,hero_score=99.,expression_types=(ExpressionType.NONE,)*4)
    acoustic=[SimpleNamespace(score=.8,acoustic_score=.8)]*4
    assert all(c.span!=(3,) for c in _focus_candidates(plan,acoustic))
    candidates=_focus_candidates(plan,acoustic,{'resilience'})
    recurring=next(c for c in candidates if c.span==(3,))
    assert 11<=recurring.score<template.hero_threshold
    contrast=replace(plan,caption=Caption([Word(t,j*.3,(j+1)*.3) for j,t in enumerate('But we lost trust'.split())]),
        expression_types=(ExpressionType.CONTRAST_REVEAL,ExpressionType.NONE,ExpressionType.CONTENT_KEYWORD,ExpressionType.NONE))
    assert any('contrast-target' in c[2] for c in _focus_candidates(contrast,acoustic))


def test_measured_handwritten_group_uses_existing_face_side_pocket():
    import numpy as np
    from src.core.models import FrameAnalysis, FaceDirectionEvidence
    from src._3_creative.placement.placement import PlacementPlanner
    from src._3_creative.style.handwritten_treatments import fit_handwritten_subject_pockets
    template,video,style,layout,plans=fixture()
    empty=np.zeros((60,100),dtype=np.uint8)
    evidence=[FrameAnalysis(float(i),i*30,100,60,empty,empty,empty,person_confidence=.9,
        face_directions=(FaceDirectionEvidence((.35,.15,.55,.4),'right',.95),)) for i in range(61)]
    adapted=adapt_template_plans(plans,template,style=style,layout=layout,video_info=video)
    planner=PlacementPlanner(video,layout,production=True,subject_reading_zone=True,face_clearance_ratio=.045)
    fitted=fit_handwritten_subject_pockets(adapted,planner,evidence,video,style,layout,template.composition)
    assert fitted==fit_handwritten_subject_pockets(adapted,planner,evidence,video,style,layout,template.composition)
    assert [p.caption for p in fitted]==[p.caption for p in plans]
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    placed=planner.plan(fitted,evidence,[engine.measure_dynamic_caption(p) for p in fitted])
    assert all(p.placement.name=='FACE_RIGHT' for p in placed)
    assert all(style.font_size*w.scale>=24 for p in fitted for w in p.resolved_word_styles)

    from src._4_layout.text_measurement import measure_rendered_word_bounds
    padded_face_right=.55*video.width+min(video.width,video.height)*.045
    for state in engine.build_dynamic_states(fitted,placed):
        for word in state.rendered_words:
            assert measure_rendered_word_bounds(state.visual_style or style,word)[0]>=padded_face_right


def ranking_plan(text):
    _,_,_,_,plans=fixture()
    caption=Caption([Word(t,k*.3,(k+1)*.3) for k,t in enumerate(text.split())])
    return replace(plans[0],caption=caption,expression_types=(ExpressionType.NONE,)*len(caption.words),hero_score=99.)


@pytest.mark.parametrize('text,span',[
    ('a quantum processor',(1,2)),
    ('we walked out',(1,2)),
    ('her well -being matters',(1,2)),
    ('a long-term promise',(1,)),
    ('we visited Silver Harbor',(2,3)),
])
def test_meaningful_units_rank_before_component_tokens(text,span):
    from src._3_creative.style.handwritten_treatments import _focus_candidates
    plan=ranking_plan(text)
    evidence=[SimpleNamespace(score=.99,acoustic_score=.5) for _ in plan.caption.words]
    choices=_focus_candidates(plan,evidence)
    best=max(choices,key=lambda c:(c.score,c.semantic_score,c.structural_score,c.span[-1]))
    assert best.span==span
    assert best.semantic_score>0 and best.structural_score>0
    assert best.score<15 and not best.hero_eligible
    assert 'acoustic-support' not in best.reasons
    assert choices==_focus_candidates(plan,evidence)


@pytest.mark.parametrize('text,topics',[
    ('Fine.',{'fine'}), ('All right.',{'right'}),
    ('a processor, clear?',{'clear'}), ('Okay.',{'okay'}),
])
def test_discourse_cannot_borrow_repetition_or_loudness(text,topics):
    from src._3_creative.style.handwritten_treatments import _focus_candidates
    plan=ranking_plan(text)
    choices=_focus_candidates(plan,[SimpleNamespace(score=1.,acoustic_score=1.) for _ in plan.caption.words],topics)
    assert not choices
    # Contextual correction can make the same otherwise unsupported word meaningful.
    other=ranking_plan('but the answer is fine')
    other=replace(other,expression_types=(ExpressionType.CONTRAST_REVEAL,ExpressionType.NONE,
                  ExpressionType.NONE,ExpressionType.NONE,ExpressionType.CONTENT_KEYWORD))
    assert any(c.span==(4,) for c in _focus_candidates(other,[],{'fine'}))


def test_pure_acoustic_support_is_separate_and_cannot_establish_meaning():
    from src._3_creative.style.handwritten_treatments import _focus_candidates
    plan=ranking_plan('the danger')
    combined=[SimpleNamespace(score=1.,acoustic_score=.49)]*2
    quiet=_focus_candidates(plan,combined)[0]
    actual=_focus_candidates(plan,[SimpleNamespace(score=.1,acoustic_score=.8)]*2)[0]
    assert actual.score==quiet.score+2
    assert 'acoustic-support' not in quiet.reasons
    assert 'acoustic-support' in actual.reasons
    generic=ranking_plan('the furniture')
    assert not _focus_candidates(generic,[SimpleNamespace(score=1.,acoustic_score=1.)]*2)


def test_phrase_scope_tiers_and_canonical_words_remain_bounded():
    template,_,_,_,plans=fixture()
    sample=['a quantum processor','we walked out','her well -being matters','the danger']*5
    plans=[replace(ranking_plan(text),caption=Caption([replace(w,start=w.start+i*3,end=w.end+i*3)
           for w in ranking_plan(text).caption.words])) for i,text in enumerate(sample)]
    acoustic=[[SimpleNamespace(score=1.,acoustic_score=.8) for _ in p.caption.words] for p in plans]
    out=compile_handwritten_treatments(plans,template,word_prominence=acoustic)
    assert out==compile_handwritten_treatments(plans,template,word_prominence=acoustic)
    assert [p.caption for p in out]==[p.caption for p in plans]
    assert all(len(p.primary_span)<=3 for p in out)
    heroes=[i for i,p in enumerate(out) if p.design_intensity=='HERO']
    strong=[i for i,p in enumerate(out) if p.primary_span]
    assert heroes and len(heroes)<=floor(len(out)*template.hero_fraction)
    assert len(strong)<=floor(len(out)*template.emphasis_fraction)
    assert all(b-a>1 for a,b in zip(strong,strong[1:]))
    assert all(out[b].caption.start-out[a].caption.start>=template.hero_gap_seconds for a,b in zip(heroes,heroes[1:]))
    assert all(len(out[i].primary_span)<=2 for i in heroes)


def test_semantic_phrase_can_resolve_to_smaller_visual_focal_span():
    from src._3_creative.style.handwritten_treatments import _focus_candidates
    plan=ranking_plan('they changed our lives')
    best=max(_focus_candidates(plan,[]),key=lambda c:(c.score,c.semantic_score,c.structural_score))
    assert best.semantic_span==(1,2,3)
    assert best.span==(1,)
    assert best.hero_eligible
