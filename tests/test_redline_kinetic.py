"""Manual Redline identity, bounded rhythm, canonical roles and sealed replay."""
from dataclasses import replace
from unittest.mock import patch
from math import floor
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


def fixture():
    template = resolve_production_template(explicit_template='redline_kinetic').template
    video = VideoInfo(1886, 1060, 30, 61.)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    phrases = ['This incredible breakthrough matters', 'A powerful promise', 'Transformation',
               'This is a meaningful change', 'Believe this important promise'] * 4
    plans = analyze_captions([Caption([Word(t, i*3+j*.3, i*3+(j+1)*.3)
                             for j,t in enumerate(text.split())]) for i,text in enumerate(phrases)])
    return template, video, style, layout, plans


def test_canonical_identity_faces_palette_and_no_genre_selection():
    template, _, style, layout, _ = fixture()
    assert len(LAUNCH_TEMPLATE_IDS) == 6 and template.version == 7
    assert 'social-punch' not in TEMPLATE_CATALOG
    assert resolve_production_template(explicit_template='redline_kinetic').template is template
    assert FONT_REGISTRY[template.preset.primary_font].family == 'Helvetica Now Display'
    assert FONT_REGISTRY[template.preset.primary_font].weight == 800
    assert FONT_REGISTRY[template.preset.hero_font].family == 'Helvetica Now Display'
    assert FONT_REGISTRY[template.preset.hero_font].path.name == 'HelveticaNowDisplay-ExtraBold.ttf'
    assert template.preset.primary_font == template.preset.hero_font
    assert not FONT_REGISTRY[template.preset.primary_font].is_alias
    assert style.uppercase and style.font_color == '#FFFFFF' and style.highlight_color == '#FD060A'
    assert layout.max_lines == 3
    assert not template.motion.caption_enter_enabled and template.motion.normal_reveal_scale == 1
    assert template.motion.highlight_reveal_scale == .96 and template.motion.caption_enter_y_offset_ratio == 0
    assert template.motion.highlight_reveal_kind == 'pop'
    assert style.outline_width == 0 and style.outline_alpha == 0
    assert resolve_production_template().template_id == 'normal-subtitle'


def test_energy_budget_recovery_compositions_and_speech_integrity():
    template, _, _, _, plans = fixture()
    # Controlled prominence evidence exercises every approved grammar without
    # relying on an ML model or changing source speech.
    ranked = [replace(p, primary_span=(len(p.caption.words)-1,), hero_score=20.-i*.1)
              for i,p in enumerate(plans)]
    with patch('src._3_creative.style.template_adaptation.resolve_phrase_prominence', return_value=ranked):
        adapted = adapt_template_plans(plans, template)
    assert adapted == adapt_template_plans(adapted, template)
    strong = [i for i,p in enumerate(adapted) if p.design_intensity != 'BASE']
    heroes = [i for i,p in enumerate(adapted) if p.design_intensity == 'HERO']
    assert len(strong) <= floor(len(plans)*.35) and len(heroes) <= floor(len(plans)*.10)
    assert heroes and all(b-a>1 for a,b in zip(strong,strong[1:]))
    assert all(adapted[b].caption.start-adapted[a].caption.start >= 6 for a,b in zip(heroes,heroes[1:]))
    assert [p.caption for p in adapted] == [p.caption for p in plans]
    assert {'BASE','ACCENT','HERO'} == {p.design_intensity for p in adapted}
    assert len({p.design_composition for p in adapted}) >= 3
    for p in adapted:
        assert len(p.resolved_word_styles) == len(p.caption.words)
        if p.resolved_lines:
            assert [k for row in p.resolved_lines for k in range(row.word_start,row.word_end)] == list(range(len(p.caption.words)))
        assert sum(w.color == '#FD060A' for w in p.resolved_word_styles) <= 1
        if p.design_intensity == 'BASE':
            assert all(w.color == '#FFFFFF' and .85 <= w.scale <= 1 for w in p.resolved_word_styles)


def test_manual_compilation_category_independence_and_final_replay(tmp_path):
    template, video, style, layout, plans = fixture()
    a = compile_creative_plan(plans, video, style=style, layout=layout, template=template,
                             category=ContentCategory.PRODUCT_TECH)
    b = compile_creative_plan(plans, video, style=style, layout=layout, template=template,
                             category=ContentCategory.PODCAST_INTERVIEW)
    assert a.captions == b.captions and a.typography == b.typography
    projected, _, style = creative_plan_to_layout_input(a, plans, style)
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states(projected)
    assert all(w.y_offset == 0 for s in states for w in s.rendered_words)
    source = tmp_path/'source.mp4'; source.write_bytes(b'identity')
    final = finalize_creative_plan(a, states=states, plans=projected, style=style, layout=layout,
                                  video_info=video, source_video=source)
    path = tmp_path/'plan.json'; save_creative_plan(final,path); loaded = load_creative_plan(path)
    assert loaded.template_id == 'redline_kinetic' and loaded.template_revision == 7
    assert loaded.captions == final.captions
    with patch('src._3_creative.style.template_registry.TEMPLATE_CATALOG', {}), patch(
        'src._3_creative.style.template_adaptation.adapt_template_plans', side_effect=AssertionError('adaptation during replay')):
        assert build_states_from_creative_plan(loaded,video) == list(final.approved_states)


def test_behind_subject_is_optional_hero_only_and_confidence_gated():
    from types import SimpleNamespace
    from src.core.models import OcclusionDecision
    from src._3_creative.style.redline_treatments import gate_redline_occlusion
    _, _, _, _, plans = fixture()
    plan = replace(plans[0], design_intensity='HERO')
    decision = OcclusionDecision(plan, True, .2, .1, 'safe')
    evidence = [SimpleNamespace(timestamp=t,person_confidence=.9,foreground_map=object()) for t in [.3,.6]]
    assert gate_redline_occlusion([decision], evidence) == [decision]
    assert not gate_redline_occlusion([decision], [])[0].enabled
    assert not gate_redline_occlusion([replace(decision,caption_plan=replace(plan,design_intensity='BASE'))], evidence)[0].enabled
    rejected = replace(decision,enabled=False)
    assert gate_redline_occlusion([rejected], evidence) == [rejected]


def test_generic_context_does_not_consume_hero_budget():
    from src._3_creative.style.redline_treatments import compile_redline_treatments
    template, _, _, _, plans = fixture()
    weak = replace(plans[0],caption=Caption([Word('represents',0.,1.)]),primary_span=(0,),hero_score=99.)
    strong = replace(plans[1],caption=Caption([Word('Transformation',3.,4.)]),primary_span=(0,),hero_score=20.)
    resolved = compile_redline_treatments([weak,strong,*plans[2:]],template)
    assert resolved[0].design_intensity == 'ACCENT'
    assert resolved[1].design_intensity == 'HERO' and resolved[1].design_composition == 'isolated_hero'


def test_plan_rejects_invalid_compiled_roles():
    from src._3_creative.creative_plan import validate_creative_plan
    template, video, style, layout, plans = fixture()
    draft = compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    caption = draft.captions[0]
    bad = replace(caption,resolved_word_styles=(replace(caption.resolved_word_styles[0],scale=float('nan')),))
    errors = validate_creative_plan(replace(draft,captions=(bad,*draft.captions[1:])))
    assert any('cover every source word' in e for e in errors)
    assert any('invalid resolved typography' in e for e in errors)


def test_quiet_beats_have_structural_variation_without_extra_semantic_emphasis():
    from src._3_creative.style.redline_treatments import compile_redline_treatments
    template, _, _, _, plans = fixture()
    quiet = [replace(p, primary_span=(), hero_score=0.) for p in plans]
    result = compile_redline_treatments(quiet, template)
    assert result == compile_redline_treatments(quiet, template)
    assert {p.design_composition for p in result} >= {'inline_build', 'support_leadin', 'asymmetric_stack'}
    assert all(p.design_intensity == 'BASE' and not p.primary_span for p in result)
    assert all(w.color == '#FFFFFF' for p in result for w in p.resolved_word_styles)
    assert [p.caption for p in result] == [p.caption for p in quiet]
    for p in result:
        if p.resolved_lines:
            assert [i for row in p.resolved_lines for i in range(row.word_start, row.word_end)] == list(range(len(p.caption.words)))
    assert template.composition.caption_width_ratio == .38


def test_hero_red_and_recovery_are_persisted_before_rendering():
    from src._3_creative.style.redline_treatments import compile_redline_treatments
    template, _, _, _, plans = fixture()
    controlled = [replace(p, primary_span=(len(p.caption.words)-1,) if i == 0 else (),
                          hero_score=30. if i == 0 else 0.) for i,p in enumerate(plans)]
    result = compile_redline_treatments(controlled, template)
    assert result[0].design_intensity == 'HERO'
    assert result[0].resolved_word_styles[-1].color == '#FD060A'
    assert result[1].design_intensity == 'BASE' and result[1].design_composition == 'inline_build'


def test_real_helvetica_face_has_required_glyphs_and_stable_raster():
    from fontTools.ttLib import TTFont
    from PIL import ImageFont
    import hashlib
    template, _, _, _, _ = fixture()
    font = FONT_REGISTRY[template.preset.primary_font]
    face = TTFont(font.path)
    assert face['OS/2'].usWeightClass == 800
    assert face['name'].getDebugName(16) == 'Helvetica Now Display'
    assert not font.variable_axes and not font.is_alias
    assert font.license == 'Monotype proprietary'
    specimen = 'CHANGED. ambition ASUS 144Hz 100% \u20b9 $ 3\u20135 \u201cINDIA\u201d it\u2019s (why?)'
    cmap=face.getBestCmap()
    assert all(ord(c) in cmap for c in specimen if not c.isspace())
    def fingerprint():
        mask=ImageFont.truetype(str(font.path),48).getmask(specimen)
        return hashlib.sha256(bytes(mask)).hexdigest()
    assert fingerprint() == fingerprint()


def test_complete_role_geometry_fits_before_placement_without_changing_speech():
    from src._3_creative.style.redline_treatments import compile_redline_treatments
    template, video, style, layout, plans = fixture()
    result=compile_redline_treatments(plans,template,style=style,layout=layout,video_info=video)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    assert [p.caption for p in result]==[p.caption for p in plans]
    for plan in result:
        width,height=engine.measure_dynamic_caption(plan)
        assert width <= engine.area_width
        assert height <= video.height-2*layout.margin_y
        assert {w.font_path for w in plan.resolved_word_styles} == {style.font_path}


def test_short_first_word_is_visible_at_speech_onset_without_timing_rewrite():
    template, video, style, layout, _ = fixture()
    plans=analyze_captions([Caption([Word('To',.0855,.1255),Word('win.',.2055,.3655)])])
    draft=compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    compiled,_,style=creative_plan_to_layout_input(draft,plans,style)
    assert compiled[0].motion_style_plan.perceptual_word_offset_ms == 0
    states=LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(compiled)
    assert style.perceptual_word_offset_ms == 0
    assert states[0].start == plans[0].caption.words[0].start
    assert any(s.start <= .1055 < s.end and s.rendered_words for s in states)
    assert compiled[0].caption == plans[0].caption


def test_redline_focus_prefers_spoken_information_not_word_length():
    from src._3_creative.style.redline_treatments import select_redline_focus
    from types import SimpleNamespace
    _, _, _, _, plans = fixture()
    def phrase(text):
        return replace(plans[0], caption=Caption([Word(w, i*.2, (i+1)*.2)
                       for i,w in enumerate(text.split())]))
    assert select_redline_focus(phrase('realized things changed'), [0, 2]) == 2
    assert select_redline_focus(phrase('social anxiety'), [0, 1]) == 1
    assert select_redline_focus(phrase('16 inch display'), [0, 2]) == 0
    assert select_redline_focus(phrase('realized'), [0]) is None
    # Spoken focus examples from the supplied F1 reference. These verify the
    # general tie-break; production does not contain a list of trailer words.
    assert select_redline_focus(phrase('missed his shot'), [0, 2]) == 2
    assert select_redline_focus(phrase('teams better'), [0, 1]) == 1
    assert select_redline_focus(phrase('for combat'), [1]) == 1
    evidence = [SimpleNamespace(score=.9), SimpleNamespace(score=.2)]
    assert select_redline_focus(phrase('meaningful action'), [0, 1], evidence) == 0


def test_long_support_reflows_before_small_scale_and_keeps_real_weight():
    from src._3_creative.style.redline_treatments import compile_redline_treatments
    template, video, style, layout, plans = fixture()
    phrase = Caption([Word(w, i*.2, (i+1)*.2) for i,w in enumerate(
        'now than you were because'.split())])
    plan = replace(plans[0],caption=phrase,primary_span=(),hero_score=0.)
    resolved = compile_redline_treatments([plan], template,style=style,layout=layout,video_info=video)[0]
    assert resolved.caption == phrase
    assert min(w.scale for w in resolved.resolved_word_styles) >= .80
    assert 1 < len(resolved.resolved_lines) <= 3
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    width, height = engine.measure_dynamic_caption(resolved)
    assert width <= engine.area_width + 1
    assert all(w.font_path == str(FONT_REGISTRY[template.preset.primary_font].path)
               for w in resolved.resolved_word_styles)
    assert FONT_REGISTRY[template.preset.primary_font].weight == 800


def test_complete_phrase_recovers_power_word_outside_generic_span():
    from src._3_creative.style.redline_treatments import recover_redline_focus
    template, _, _, _, plans = fixture()
    source = replace(plans[0], caption=Caption([
        Word('represents',0.,.3), Word('real',.3,.6), Word('power',.6,1.)]),
        primary_span=(0,),hero_score=12.)
    recovered = recover_redline_focus([source])[0]
    assert recovered.primary_span == (2,)
    assert recovered.caption == source.caption
    # Full adaptation retains the video-wide rarity / separation budget.
    inputs = [replace(source,caption=Caption([replace(w,start=w.start+i*3,end=w.end+i*3)
               for w in source.caption.words])) for i in range(10)]
    result = adapt_template_plans(inputs,template)
    strong = [i for i,p in enumerate(result) if p.primary_span]
    assert 1 <= len(strong) <= floor(10*.35)
    assert all(result[i].primary_span == (2,) for i in strong)
    assert all(b-a>1 for a,b in zip(strong,strong[1:]))


def test_redline_readability_cannot_reintroduce_black_edge():
    import numpy as np
    from src.core.models import FrameAnalysis
    from src._3_creative.style.visual_style_plan import resolve_visual_style_plan
    from src._3_creative.style.readability import apply_local_readability_support
    template,video,style,layout,plans = fixture()
    visual = resolve_visual_style_plan(video,style,caption_style_preset=template.preset,
                                      preset_source='template',visual_intelligence=False)
    assert not visual.contrast_policy.allow_edge_strengthening
    assert visual.edge.width_px == 0 and visual.edge.core_alpha == 0
    draft = compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    projected,_,style = creative_plan_to_layout_input(draft,plans,style)
    states = LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(projected)
    gray = np.full((60,100),255,dtype=np.uint8)
    evidence = [FrameAnalysis((s.start+s.end)/2,i,100,60,gray,gray,gray,gray_map=gray)
                for i,s in enumerate(states)]
    from src._4_layout.text_measurement import measure_rendered_word_bounds
    regions = [[measure_rendered_word_bounds(s.visual_style or style,w) for w in s.rendered_words]
               for s in states]
    approved,records = apply_local_readability_support(states,style,video,evidence,regions,visual.contrast_policy)
    assert not any(r.get('treatment')=='dark_edge' for r in records)
    assert all((s.visual_style or style).outline_width==0 for s in approved)
    assert any(r.get('treatment')=='backing' for r in records)
    assert all((s.visual_style or style).backplate_padding_ratio==.035
               for s,r in zip(approved,records) if r.get('treatment')=='backing')
    assert all((s.visual_style or style).backplate_alpha <= 205
               for s,r in zip(approved,records) if r.get('treatment')=='backing')
    assert all(w.resolved_color==v.resolved_color for s,t in zip(states,approved)
               for w,v in zip(s.rendered_words,t.rendered_words))


def test_power_word_arrival_is_bounded_without_position_motion():
    template,video,style,layout,plans = fixture()
    draft = compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    projected,_,style = creative_plan_to_layout_input(draft,plans,style)
    states = LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(projected)
    assert any(w.opacity<1 for s in states for w in s.rendered_words)
    assert all(w.y_offset==0 for s in states for w in s.rendered_words)
    assert all(w.scale>0 for s in states for w in s.rendered_words)
    power_scales=[]
    for p in projected:
        if not p.primary_span:
            continue
        source=p.caption.words[p.primary_span[0]]
        sizes=[w.scale for s in states for w in s.rendered_words
               if w.raw_start==source.start and w.raw_end==source.end]
        assert min(sizes)<max(sizes)
        assert min(sizes)/max(sizes) >= .959
        power_scales.extend(sizes)
    assert power_scales


def test_subject_pocket_fitting_is_measured_before_plan_sealing():
    import numpy as np
    from src.core.models import FrameAnalysis,FaceDirectionEvidence
    from src._3_creative.style.redline_treatments import fit_redline_subject_pockets
    from src._3_creative.placement.placement import PlacementPlanner
    template,video,style,layout,plans = fixture()
    adapted = adapt_template_plans(plans,template,style=style,layout=layout,video_info=video)
    empty=np.zeros((60,100),dtype=np.uint8)
    frames=[FrameAnalysis(i*.25,i,100,60,empty,empty,empty,person_confidence=.95,
            face_directions=(FaceDirectionEvidence((.30,.15,.55,.4),'right',.95),)) for i in range(240)]
    planner=PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    fitted=fit_redline_subject_pockets(adapted,planner,frames,video,style,layout,template.composition)
    assert [p.caption for p in fitted]==[p.caption for p in adapted]
    assert fitted==fit_redline_subject_pockets(adapted,planner,frames,video,style,layout,template.composition)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    limit=planner.subject_width_limit(frames)
    assert any(p!=q for p,q in zip(fitted,adapted))
    assert all(engine.measure_dynamic_caption(p)[0]<=limit for p in fitted if p.design_intensity!='HERO')
    placements=planner.plan(fitted,frames,[engine.measure_dynamic_caption(p) for p in fitted])
    assert all(p.placement.name=='FACE_RIGHT' for p in placements if p.caption_plan.design_intensity!='HERO')
    draft=compile_creative_plan(fitted,video,style=style,layout=layout,template=template,placement_plans=placements)
    assert all(c.resolved_word_styles==p.resolved_word_styles for c,p in zip(draft.captions,fitted))


def test_compound_and_filler_grammar_preserves_speech():
    from src._3_creative.style.redline_treatments import compile_redline_treatments
    template,video,style,layout,plans=fixture()
    inputs=[replace(plans[0],caption=Caption([Word(t,i*.2,(i+1)*.2)
        for i,t in enumerate(text.split())]),primary_span=(),hero_score=0.)
        for text in ('Self -worth what they believe','Yeah yeah I','Self -worth')]
    result=compile_redline_treatments(inputs,template,style=style,layout=layout,video_info=video)
    assert [p.caption for p in result]==[p.caption for p in inputs]
    assert any(0 in r.indices and 1 in r.indices for r in result[0].resolved_lines)
    assert result[1].design_composition=='inline_build'
    assert len(result[2].resolved_lines)==1
    assert result[2].resolved_lines[0].indices==tuple(range(2))


def test_generic_label_does_not_outrank_meaningful_claim():
    from src._3_creative.style.redline_treatments import recover_redline_focus,select_redline_focus
    _,_,_,_,plans=fixture()
    p=replace(plans[0],caption=Caption([Word('brand',0,.2),Word('power',.2,.4)]))
    assert select_redline_focus(p,[0,1])==1
    generic=replace(p,caption=Caption([Word('brand',0,.2)]),hero_score=9.)
    assert recover_redline_focus([generic])[0].hero_score < 7


def test_support_recovers_without_shrinking_measured_keyword():
    from src._3_creative.style.redline_treatments import _fit_redline_block
    from src.core.models import ResolvedWordStyle,ResolvedCaptionLine
    template,video,style,layout,plans=fixture()
    face=str(FONT_REGISTRY[template.preset.primary_font].path)
    words=[Word(t,i*.2,(i+1)*.2) for i,t in enumerate('those things have not changed'.split())]
    roles=tuple(ResolvedWordStyle(face,.3 if i<4 else .9,'#FFFFFF' if i<4 else '#FD060A') for i in range(5))
    rows=(ResolvedCaptionLine(0,4,face,face,.3,.9,'#FFFFFF','#FD060A','center'),
          ResolvedCaptionLine(4,5,face,face,.3,.9,'#FFFFFF','#FD060A','center'))
    p=replace(plans[0],caption=Caption(words),primary_span=(4,),design_intensity='HERO',
              resolved_word_styles=roles,resolved_lines=rows)
    # Authored support is .9; the incoming complete block has not yet shrunk.
    original=replace(p,resolved_word_styles=tuple(replace(w,scale=.9 if i<4 else 2.6)
                                               for i,w in enumerate(roles)))
    from src._4_layout.resolved_caption_fit import fit_resolved_caption
    baseline=fit_resolved_caption(original,video,style,layout,template.composition,
                                  allow_reflow=True,max_width=410)
    fitted=_fit_redline_block(original,video,style,layout,template.composition,max_width=410)
    assert fitted.caption==original.caption
    assert min(w.scale for w in fitted.resolved_word_styles[:4]) > baseline.resolved_word_styles[0].scale
    assert fitted.resolved_word_styles[4].scale >= baseline.resolved_word_styles[4].scale*.99
    assert len(fitted.resolved_lines)<=3
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    assert engine.measure_dynamic_caption(fitted)[0]<=410


def test_large_redline_backing_is_bounded_and_small_support_keeps_contrast():
    from src._3_creative.style.readability import _contrast_target
    from src._3_creative.style.visual_style_plan import resolve_visual_style_plan
    from src.core.models import SubtitleState,RenderedWord,FontRole
    template,video,style,layout,_=fixture()
    policy=resolve_visual_style_plan(video,style,caption_style_preset=template.preset).contrast_policy
    word=RenderedWord('TEXT',100,100,font_role=FontRole.PRIMARY,scale=1.)
    state=SubtitleState(start=0,end=1,rendered_words=[word])
    assert _contrast_target(state,style,policy)==3.
    small=replace(state,rendered_words=[replace(word,scale=20/style.font_size)])
    assert _contrast_target(small,style,policy)==4.5


def test_hero_tries_opposite_pocket_before_losing_display_hierarchy():
    import numpy as np
    from src.core.models import FrameAnalysis,FaceDirectionEvidence
    from src._3_creative.placement.placement import PlacementPlanner
    from src._3_creative.style.redline_treatments import (compile_redline_treatments,
        fit_redline_subject_pockets,MIN_HERO_DISPLAY_SCALE)
    template,video,style,layout,plans=fixture()
    style=replace(style,font_size=83)
    source=replace(plans[0],caption=Caption([Word(t,.1+i*.3,.4+i*.3)
        for i,t in enumerate('those things have not changed.'.split())]),primary_span=(4,),hero_score=30.)
    quiet=[replace(p,primary_span=(),hero_score=0.) for p in plans[1:]]
    hero=compile_redline_treatments([source,*quiet],template,style=style,layout=layout,video_info=video)[0]
    empty=np.zeros((60,100),dtype=np.uint8)
    frames=[FrameAnalysis(i*.25,i,100,60,empty,empty,empty,person_confidence=.95,
        face_directions=(FaceDirectionEvidence((.335,.10,.56,.67),'left',.95),)) for i in range(240)]
    planner=PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    fitted=fit_redline_subject_pockets([hero],planner,frames,video,style,layout,template.composition)[0]
    assert fitted.design_intensity=='HERO' and fitted.caption==source.caption
    assert fitted.resolved_word_styles[4].scale >= MIN_HERO_DISPLAY_SCALE
    assert fitted==fit_redline_subject_pockets([hero],planner,frames,video,style,layout,template.composition)[0]
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    placements=planner.plan([fitted],frames,[engine.measure_dynamic_caption(fitted)])
    assert placements[0].placement.name=='FACE_RIGHT'
    assert placements[0].placement.x>=.56*video.width
    assert placements[0].placement.x+placements[0].placement.width <= video.width-layout.margin_x


def test_hero_keeps_canvas_size_when_neither_side_meets_floor():
    import numpy as np
    from src.core.models import FrameAnalysis,FaceDirectionEvidence
    from src._3_creative.placement.placement import PlacementPlanner
    from src._3_creative.style.redline_treatments import compile_redline_treatments,fit_redline_subject_pockets
    template,video,style,layout,plans=fixture()
    hero_source=replace(plans[0],caption=Caption([Word('changed.',.1,1.)]),primary_span=(0,),hero_score=30.)
    hero=compile_redline_treatments([hero_source,*[replace(p,primary_span=(),hero_score=0.)
        for p in plans[1:]]],template,style=style,layout=layout,video_info=video)[0]
    empty=np.zeros((60,100),dtype=np.uint8)
    frames=[FrameAnalysis(i*.25,i,100,60,empty,empty,empty,person_confidence=.95,
        face_directions=(FaceDirectionEvidence((.30,.15,.70,.50),'left',.95),)) for i in range(240)]
    planner=PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    fitted=fit_redline_subject_pockets([hero],planner,frames,video,style,layout,template.composition)[0]
    assert fitted.resolved_word_styles==hero.resolved_word_styles
    assert 'redline:hero-size-safe-fallback' in fitted.prominence_reasons
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    placements=planner.plan([fitted],frames,[engine.measure_dynamic_caption(fitted)])
    assert not placements[0].placement.name.startswith('FACE_')
