"""Manual Redline identity, bounded rhythm, canonical roles and sealed replay."""
from dataclasses import replace
from unittest.mock import patch
from math import floor

import pytest

from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo
from magic_hour_subtitles.core.contracts import ContentCategory
from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template, TEMPLATE_CATALOG
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def fixture():
    template = resolve_production_template(explicit_template='redline_kinetic').template
    video = VideoInfo(1886, 1060, 30, 61.)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    phrases = ['This incredible breakthrough matters', 'A powerful promise', 'Transformation',
               'This is a meaningful change', 'Believe this important promise'] * 4
    plans = analyze_captions([Caption([Word(t, i*3+j*.3, i*3+(j+1)*.3)
                             for j,t in enumerate(text.split())]) for i,text in enumerate(phrases)])
    return template, video, style, layout, plans


def test_acoustic_phrase_accents_preserve_selected_repeat_coverage_across_blocks():
    import numpy as np
    from magic_hour_subtitles._2_speech.prominence import analyze_word_prominence
    template, _, _, _, _ = fixture()
    words = [Word('power',0.,.2),Word('win.',.2,.4),
             Word('power',.5,.7),Word('win.',.7,.9)]
    plans = analyze_captions([Caption([w]) for w in words])
    audio = np.zeros(16000)
    for i,w in enumerate(words):
        a,b = round(w.start*16000),round(w.end*16000)
        audio[a:b] = (.8 if i%2==0 else .05)*np.sin(2*np.pi*180*np.arange(b-a)/16000)
    scores = analyze_word_prominence(audio,plans,acoustic_primary=True)
    # Selection is tested in speech tests; exercise the downstream contract here.
    scores = tuple(tuple(replace(s, selected=i%2==0, acoustic_score=.8,
                                 acoustic_confidence=1.) for s in row)
                   for i,row in enumerate(scores))
    adapted = adapt_template_plans(plans,template,scores)
    assert [p.caption.words[p.primary_span[0]].text for p in adapted if p.primary_span] == ['power','power']
    assert [w for p in adapted for w in p.caption.words] == words
    assert all(p.resolved_word_styles[p.primary_span[0]].color == '#FD060A'
               for p in adapted if p.primary_span)
    assert adapted == adapt_template_plans(adapted,template,scores)


def test_acoustic_phrase_boundaries_inside_a_visual_block_keep_both_beats():
    import numpy as np
    from magic_hour_subtitles._2_speech.prominence import analyze_word_prominence
    from magic_hour_subtitles._3_creative.semantics.acoustic_phrase_stress import split_punch_words
    template, _, _, _, _ = fixture()
    words = [Word('No.',0.,.2),Word('Yes.',.3,.5)]
    plans = analyze_captions([Caption(words)])
    scores = analyze_word_prominence(np.array([]),plans,acoustic_primary=True)
    adapted = adapt_template_plans(plans,template,scores)
    assert len(adapted) == 2
    assert all(p.primary_span == (0,) and 'stress:unavailable' in p.prominence_reasons for p in adapted)
    assert [w for p in split_punch_words(adapted,scores) for w in p.caption.words] == words


def test_canonical_identity_faces_palette_and_no_genre_selection():
    template, _, style, layout, _ = fixture()
    assert template.version == 10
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
    # Clean type: no outline; the soft shadow carries separation.
    assert style.outline_width == 0 and style.outline_alpha == 0
    assert not template.reading_line_placement and template.block_readability
    assert resolve_production_template().template_id == 'normal-subtitle'


def test_energy_budget_recovery_compositions_and_speech_integrity():
    template, _, _, _, plans = fixture()
    from magic_hour_subtitles._2_speech.prominence import WordProminence
    from magic_hour_subtitles.core.models import SemanticFontRole
    # One controlled acoustic beat per spoken phrase, with a separate hero budget.
    evidence = [tuple(WordProminence(k,w.text,.8,.8,0.,0.,SemanticFontRole.BASE,
        selected=k==len(p.caption.words)-1, reasons=('stress:measured','stress:phrase-winner')
        if k==len(p.caption.words)-1 else ('stress:measured',), acoustic_confidence=1.)
        for k,w in enumerate(p.caption.words)) for p in plans]
    adapted = adapt_template_plans(plans, template, evidence)
    assert adapted == adapt_template_plans(adapted, template)
    strong = [i for i,p in enumerate(adapted) if p.design_intensity != 'BASE']
    heroes = [i for i,p in enumerate(adapted) if p.design_intensity == 'HERO']
    assert len(strong) == len(plans) and len(heroes) <= floor(len(plans)*.10)
    assert heroes and all(adapted[b].caption.start-adapted[a].caption.start >= 1.0 for a,b in zip(strong,strong[1:]))
    assert all(adapted[b].caption.start-adapted[a].caption.start >= 6 for a,b in zip(heroes,heroes[1:]))
    assert [p.caption for p in adapted] == [p.caption for p in plans]
    assert {'ACCENT','HERO'} == {p.design_intensity for p in adapted}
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
    assert loaded.template_id == 'redline_kinetic' and loaded.template_revision == 10
    assert loaded.captions == final.captions
    with patch('magic_hour_subtitles._3_creative.style.template_registry.TEMPLATE_CATALOG', {}), patch(
        'magic_hour_subtitles._3_creative.style.template_adaptation.adapt_template_plans', side_effect=AssertionError('adaptation during replay')):
        assert build_states_from_creative_plan(loaded,video) == list(final.approved_states)


def test_behind_subject_is_optional_hero_only_and_confidence_gated():
    from types import SimpleNamespace
    from magic_hour_subtitles.core.models import OcclusionDecision
    from magic_hour_subtitles._3_creative.placement.occlusion_policy import gate_hero_only_occlusion
    _, _, _, _, plans = fixture()
    plan = replace(plans[0], design_intensity='HERO')
    decision = OcclusionDecision(plan, True, .2, .1, 'safe')
    evidence = [SimpleNamespace(timestamp=t,person_confidence=.9,foreground_map=object()) for t in [.3,.6]]
    assert gate_hero_only_occlusion([decision], evidence) == [decision]
    assert not gate_hero_only_occlusion([decision], [])[0].enabled
    assert not gate_hero_only_occlusion([replace(decision,caption_plan=replace(plan,design_intensity='BASE'))], evidence)[0].enabled
    rejected = replace(decision,enabled=False)
    assert gate_hero_only_occlusion([rejected], evidence) == [rejected]


def test_hero_budget_uses_strength_without_lexical_exclusion():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template, _, _, _, plans = fixture()
    loud = replace(plans[0],caption=Caption([Word('represents',0.,1.)]),primary_span=(0,),hero_score=18.)
    strong = replace(plans[1],caption=Caption([Word('Transformation',3.,4.)]),primary_span=(0,),hero_score=20.)
    resolved = compile_redline_treatments([loud,strong,*plans[2:]],template)
    assert resolved[0].design_intensity == 'ACCENT'
    assert resolved[1].design_intensity == 'HERO' and resolved[1].design_composition == 'isolated_hero'
    # The stronger generic word can also win; hero rarity/spacing stays bounded.
    resolved = compile_redline_treatments([replace(loud, hero_score=21.),strong,*plans[2:]],template)
    assert resolved[0].design_intensity == 'HERO'
    assert resolved[1].design_intensity == 'ACCENT'


def test_plan_rejects_invalid_compiled_roles():
    from magic_hour_subtitles._3_creative.creative_plan import validate_creative_plan
    template, video, style, layout, plans = fixture()
    draft = compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    caption = draft.captions[0]
    bad = replace(caption,resolved_word_styles=(replace(caption.resolved_word_styles[0],scale=float('nan')),))
    errors = validate_creative_plan(replace(draft,captions=(bad,*draft.captions[1:])))
    assert any('cover every source word' in e for e in errors)
    assert any('invalid resolved typography' in e for e in errors)


def test_quiet_content_beats_receive_cadence_without_inventing_heroes():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template, _, _, _, plans = fixture()
    quiet = [replace(p, primary_span=(), hero_score=0.) for p in plans]
    result = compile_redline_treatments(quiet, template)
    assert result == compile_redline_treatments(quiet, template)
    assert {p.design_composition for p in result} >= {'inline_build', 'support_leadin', 'asymmetric_stack'}
    assert sum(bool(p.primary_span) for p in result) >= (len(result)+1)//2
    assert all(a.primary_span or b.primary_span for a,b in zip(result,result[1:]))
    assert all(p.design_intensity != 'HERO' for p in result)
    assert all(p.resolved_word_styles[p.primary_span[0]].color == '#FD060A' for p in result if p.primary_span)
    assert [p.caption for p in result] == [p.caption for p in quiet]
    for p in result:
        if p.resolved_lines:
            assert [i for row in p.resolved_lines for i in range(row.word_start, row.word_end)] == list(range(len(p.caption.words)))
    assert template.composition.caption_width_ratio == .38


def test_hero_red_and_recovery_are_persisted_before_rendering():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template, _, _, _, plans = fixture()
    controlled = [replace(p, primary_span=(len(p.caption.words)-1,) if i == 0 else (),
                          hero_score=30. if i == 0 else 0.) for i,p in enumerate(plans)]
    result = compile_redline_treatments(controlled, template)
    assert result[0].design_intensity == 'HERO'
    assert result[0].resolved_word_styles[-1].color == '#FD060A'
    assert result[1].design_intensity == 'ACCENT' and result[1].hero_score == 7.
    assert result[1].resolved_word_styles[result[1].primary_span[0]].color == '#FD060A'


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
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template, video, style, layout, plans = fixture()
    result=compile_redline_treatments(plans,template,style=style,layout=layout,video_info=video)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    assert [p.caption for p in result]==[p.caption for p in plans]
    for plan in result:
        width,height=engine.measure_dynamic_caption(plan)
        # The template column, widened only when ordinary words need it.
        assert width <= max(engine.area_width, .7 * video.width)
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


def test_long_support_reflows_before_small_scale_and_keeps_real_weight():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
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


def test_semantic_fallback_covers_every_phrase_without_changing_words():
    template, _, _, _, plans = fixture()
    source = replace(plans[0], caption=Caption([
        Word('represents',0.,.3), Word('real',.3,.6), Word('power',.6,1.)]),
        keyword_indices=(2,), semantic_font_roles=(), hero_score=100.)
    inputs = [replace(source,caption=Caption([replace(w,start=w.start+i*3,end=w.end+i*3)
               for w in source.caption.words])) for i in range(10)]
    result = adapt_template_plans(inputs,template)
    assert len(result) == 10 and all(p.primary_span == (2,) for p in result)
    assert [p.caption for p in result] == [p.caption for p in inputs]
    assert all('stress:unavailable' in p.prominence_reasons for p in result)
    assert all(p.design_intensity == 'ACCENT' for p in result)


def test_redline_readability_adds_no_edge_or_backing():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    from magic_hour_subtitles._3_creative.style.readability import apply_local_readability_support
    template,video,style,layout,plans = fixture()
    visual = resolve_visual_style_plan(video,style,caption_style_preset=template.preset,
                                      preset_source='template',visual_intelligence=False)
    assert not visual.contrast_policy.allow_edge_strengthening
    # No stroke and no optical glow; no adaptive edge or backing is added.
    assert visual.edge.width_px == 0 and visual.edge.core_alpha == 0
    draft = compile_creative_plan(plans,video,style=style,layout=layout,template=template)
    projected,_,style = creative_plan_to_layout_input(draft,plans,style)
    states = LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(projected)
    gray = np.full((60,100),255,dtype=np.uint8)
    evidence = [FrameAnalysis((s.start+s.end)/2,i,100,60,gray,gray,gray,gray_map=gray)
                for i,s in enumerate(states)]
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds
    regions = [[measure_rendered_word_bounds(s.visual_style or style,w) for w in s.rendered_words]
               for s in states]
    approved,records = apply_local_readability_support(states,style,video,evidence,regions,visual.contrast_policy)
    assert not any(r.get('treatment')=='dark_edge' for r in records)
    # Readability never introduces an outline.
    assert all((s.visual_style or style).outline_width==0 for s in approved)
    assert not visual.contrast_policy.allow_backing
    assert not any(r.get('treatment')=='backing' for r in records)
    assert all(not (s.visual_style or style).backplate_enabled for s in approved)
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
        assert .959 <= min(sizes)/max(sizes) <= .961
        power_scales.extend(sizes)
    assert power_scales


def test_compound_and_filler_grammar_preserves_speech():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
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


def test_support_recovers_without_shrinking_measured_keyword():
    from magic_hour_subtitles._3_creative.style.redline_treatments import _fit_redline_block
    from magic_hour_subtitles.core.models import ResolvedWordStyle,ResolvedCaptionLine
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
    from magic_hour_subtitles._4_layout.resolved_caption_fit import fit_resolved_caption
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
    from magic_hour_subtitles._3_creative.style.readability import _contrast_target
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    from magic_hour_subtitles.core.models import SubtitleState,RenderedWord,FontRole
    template,video,style,layout,_=fixture()
    policy=resolve_visual_style_plan(video,style,caption_style_preset=template.preset).contrast_policy
    word=RenderedWord('TEXT',100,100,font_role=FontRole.PRIMARY,scale=1.)
    state=SubtitleState(start=0,end=1,rendered_words=[word])
    assert _contrast_target(state,style,policy)==3.
    small=replace(state,rendered_words=[replace(word,scale=20/style.font_size)])
    assert _contrast_target(small,style,policy)==4.5


def _reading_line_frames(video, face=None, *, count=12, duration=12.):
    """Synthetic evidence: optional normalized detector face in every frame."""
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    empty = np.zeros((60, 100), dtype=np.uint8)
    return [FrameAnalysis(i * duration / count, i, 100, 60, empty, empty, empty, empty,
                          person_confidence=.9 if face else 0., face_boxes=(face,) if face else (),
                          face_directions=(FaceDirectionEvidence(face, 'frontal', .9),) if face else ())
            for i in range(count)]


def _reading_line_plans(count=6, spacing=2.):
    return analyze_captions([Caption([Word('steady', i*spacing, i*spacing+.4),
                                      Word('words', i*spacing+.4, i*spacing+.8)]) for i in range(count)])


def test_readable_font_floor_rejects_a_narrow_face_pocket_without_losing_speech():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.redline_treatments import fit_redline_subject_pockets
    from magic_hour_subtitles._4_layout.resolved_caption_fit import minimum_readable_font_size
    template,video,style,layout,raw=fixture()
    plans=adapt_template_plans(raw,template,style=style,layout=layout,video_info=video)
    frames=_reading_line_frames(video,face=(.10,.15,.90,.55),count=122,duration=61.)
    planner=PlacementPlanner(video,layout,production=True,face_side_only=True,font_size=style.font_size)
    fitted=fit_redline_subject_pockets(plans,planner,frames,video,style,layout,template.composition)
    sizes=[LayoutEngine(video,style,layout,composition_policy=template.composition).measure_dynamic_caption(p)
           for p in fitted]
    placed=planner.plan(fitted,frames,sizes)
    assert all(not p.placement.name.startswith('FACE_') for p in placed)
    assert all(round(style.font_size*w.scale)>=minimum_readable_font_size(video)
               for p in fitted for w in p.resolved_word_styles)
    assert [w for p in fitted for w in p.caption.words]==[w for p in plans for w in p.caption.words]


def test_shared_fixed_face_side_cannot_accept_small_type_even_when_box_fits():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles.core.models import ResolvedWordStyle
    video=VideoInfo(1920,1080,30,6.)
    plans=_reading_line_plans(count=2)
    plans=[replace(p,resolved_word_styles=(ResolvedWordStyle('',.5,'#fff'),)*2) for p in plans]
    frames=_reading_line_frames(video,face=(.2,.2,.4,.5),count=12,duration=6.)
    placed=PlacementPlanner(video,LayoutConfig(),production=True,face_side_only=True,font_size=60).plan_fixed_face_side(
        plans,frames,[(120,50)]*2)
    assert all(p.placement.name=='bottom-center' for p in placed)
    general=PlacementPlanner(video,LayoutConfig(),production=True,subject_reading_zone=True,font_size=60).plan(
        plans,frames,[(120,50)]*2)
    assert all(not p.placement.name.startswith('FACE_') for p in general)


def test_reading_line_is_centered_stable_and_inside_platform_safe_area():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner, READING_LINE_PORTRAIT
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area, SOCIAL_SAFE_AREA
    video = VideoInfo(1080, 1920, 30, 12.)
    layout = LayoutConfig(margin_x=130, margin_y=0)
    plans = _reading_line_plans()
    sizes = [(500 + 40*i, 120 + 60*(i % 3)) for i in range(len(plans))]
    area = resolve_platform_safe_area(None, video.width, video.height)
    assert area == SOCIAL_SAFE_AREA and area.bottom >= .2 and area.right >= .12
    placed = PlacementPlanner(video, layout, production=True).plan_reading_line(
        plans, _reading_line_frames(video), sizes, safe_area=area)
    assert {p.placement.name for p in placed} == {'lower-center'}
    for plan in placed:
        p = plan.placement
        assert abs((p.x + p.width / 2) - video.width / 2) <= 1  # horizontally centered
        assert abs((p.y + p.height / 2) - READING_LINE_PORTRAIT * video.height) <= 1  # one reading line
        assert p.y >= area.top * video.height and p.y + p.height <= (1 - area.bottom) * video.height
    # Deterministic: identical inputs give identical decisions.
    again = PlacementPlanner(video, layout, production=True).plan_reading_line(
        plans, _reading_line_frames(video), sizes, safe_area=area)
    assert [p.placement for p in again] == [p.placement for p in placed]


def test_reading_line_moves_only_for_sustained_face_and_returns_with_hysteresis():
    from dataclasses import replace as dc_replace
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(1886, 1060, 30, 12.)
    layout = LayoutConfig(margin_x=151, margin_y=0)
    plans = _reading_line_plans()
    sizes = [(600, 150)] * len(plans)
    area = resolve_platform_safe_area(None, video.width, video.height)
    planner = PlacementPlanner(video, layout, production=True)
    # A face across the lower-middle line during blocks 1-2 only.
    face = (.40, .62, .60, .90)
    detected = FaceDirectionEvidence(face, 'frontal', .9)
    frames = [dc_replace(f, person_confidence=.9, face_directions=(detected,)) if 2. <= f.timestamp < 6. else f
              for f in _reading_line_frames(video)]
    names = [p.placement.name for p in planner.plan_reading_line(plans, frames, sizes, safe_area=area)]
    placed = planner.plan_reading_line(plans, frames, sizes, safe_area=area)
    assert names[0] == 'lower-center' and names[1] == 'offset-center'
    assert placed[1].placement == placed[2].placement  # smallest shift, then held
    assert placed[1].change_reason == 'face-occlusion-shift' and placed[2].change_reason == 'stable-offset-line'
    assert abs(placed[1].placement.x + placed[1].placement.width / 2 - video.width / 2) <= 1
    # Primary is clear again at block 3, but return waits for two clear blocks.
    assert names[3] == names[2] and names[4] == 'lower-center' and names[5] == 'lower-center'
    assert placed[4].change_reason == 'return-to-reading-line'
    # Coarse upper-person proxy boxes alone are not verified faces.
    proxies = [dc_replace(f, person_confidence=.9, face_boxes=(face,)) for f in _reading_line_frames(video)]
    assert {p.placement.name for p in planner.plan_reading_line(plans, proxies, sizes, safe_area=area)} == {'lower-center'}
    # A single-frame (brief/false) detection never moves a block.
    blip = [dc_replace(f, person_confidence=.9, face_directions=(detected,)) if i == 3 else f
            for i, f in enumerate(_reading_line_frames(video, count=36))]
    assert {p.placement.name for p in planner.plan_reading_line(plans, blip, sizes, safe_area=area)} == {'lower-center'}


def test_reading_line_respects_named_platform_and_hard_occupancy():
    import pytest
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area, PLATFORM_SAFE_AREAS
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyTrack
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyRegion, OccupancyClass, make_evidence, SCHEMA_VERSION
    video = VideoInfo(1080, 1920, 30, 12.)
    layout = LayoutConfig(margin_x=130, margin_y=0)
    plans = _reading_line_plans(count=3)
    assert resolve_platform_safe_area('reels', 1080, 1920) == PLATFORM_SAFE_AREAS['reels']
    with pytest.raises(ValueError):
        resolve_platform_safe_area('myspace', 1080, 1920)
    region = OccupancyRegion(kind='source_text', cls=OccupancyClass.FORBIDDEN, rect=(.1, .55, .9, .72),
                             t_start=0., t_end=12., confidence=.95, detector_id='test',
                             evidence=make_evidence())
    track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(region,))
    placed = PlacementPlanner(video, layout, production=True, occupancy_track=track).plan_reading_line(
        plans, _reading_line_frames(video), [(500, 150)] * 3,
        safe_area=resolve_platform_safe_area('tiktok', 1080, 1920))
    assert all(p.placement.name != 'lower-center' for p in placed)
    assert len({p.placement for p in placed}) == 1  # moved once, then stable
    assert all(p.change_reason.startswith(('hard-occupancy', 'stable')) for p in placed)


def test_block_readability_support_never_flickers_within_a_caption():
    from magic_hour_subtitles.core.models import RenderedWord, SubtitleState
    from magic_hour_subtitles._3_creative.style.readability import unify_block_readability_support
    base = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=60, shadow_alpha=160, shadow_blur=2.)
    states = [SubtitleState([RenderedWord('A', 10, 10)], start=i*.2, end=(i+1)*.2) for i in range(6)]
    backed = replace(base, backplate_enabled=True, backplate_alpha=120,
                     backplate_padding_ratio=.035, backplate_radius_ratio=.04)
    shadowed = replace(base, shadow_alpha=205, shadow_blur=2.5)
    mixed = [replace(s, visual_style=backed if i in (1, 2, 4) else shadowed if i == 3 else None)
             for i, s in enumerate(states)]
    # Block A (0-2): backed 2/3 of the time -> every state backed identically.
    # Block B (3-5): backed 1/3 (>= 30%) -> backed, and shares the strongest shadow.
    unified, records = unify_block_readability_support(mixed, base, [[0, 1, 2], [3, 4, 5]])
    assert all(s.visual_style.backplate_enabled and s.visual_style.backplate_alpha == 120 for s in unified)
    assert {s.visual_style.shadow_alpha for s in unified[3:]} == {205}
    assert [r['backing'] for r in records] == [True, True]
    # A brief need (< 30% of the block) leaves the whole block without a box.
    sparse = [replace(s, visual_style=backed) if i == 5 else s for i, s in enumerate(states)]
    unified, records = unify_block_readability_support(sparse, base, [[0, 1, 2, 3, 4, 5]])
    assert all(s.visual_style is None for s in unified) and records[0]['backing'] is False
    assert [w.text for s in unified for w in s.rendered_words] == ['A'] * 6


def test_redline_boundary_words_move_without_retiming_speech():
    from magic_hour_subtitles._2_speech.caption_chunker import refine_phrase_boundaries
    template = resolve_production_template(explicit_template='redline_kinetic').template
    words = [Word(t, i*.3, i*.3+.25) for i, t in enumerate(
        'Those things, ambition will keep probably more ambitious'.split())]
    captions = [Caption(words[:4]), Caption(words[4:])]
    default = refine_phrase_boundaries(captions, portrait=False)
    revised = refine_phrase_boundaries(captions, portrait=False, extra_weak_end=template.weak_boundary_words)
    assert [w.text for w in default[0].words][-1] == 'will'
    assert [w.text for w in revised[0].words] == ['Those', 'things,', 'ambition']
    assert [w for c in revised for w in c.words] == words  # same Word objects and timing
    # Other templates keep the established boundary vocabulary.
    assert all(not resolve_production_template(explicit_template=t).template.weak_boundary_words
               for t in ('sara',))


def test_reading_line_avoids_medium_confidence_card_but_not_soft_cost():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyTrack
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyRegion, OccupancyClass, make_evidence, SCHEMA_VERSION
    video = VideoInfo(1886, 1060, 30, 12.)
    layout = LayoutConfig(margin_x=151, margin_y=0)
    plans = _reading_line_plans(count=3)
    area = resolve_platform_safe_area(None, video.width, video.height)

    def plan_with(confidence):
        # A burned-in lower-third card measured just below the hard-exclusion cutoff.
        card = OccupancyRegion(kind='modal', cls=OccupancyClass.COSTLY, rect=(.33, .78, .66, .97),
                               t_start=0., t_end=12., confidence=confidence, detector_id='test',
                               evidence=make_evidence())
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(card,))
        return PlacementPlanner(video, layout, production=True, occupancy_track=track).plan_reading_line(
            plans, _reading_line_frames(video), [(600, 150)] * 3, safe_area=area)

    strong = plan_with(.79)
    assert all(p.placement.name == 'offset-center' for p in strong)
    assert all(p.placement.y + p.placement.height <= .78 * video.height for p in strong)
    assert strong[0].change_reason == 'occupancy-cost-shift'
    assert {p.placement.name for p in plan_with(.3)} == {'lower-center'}


def test_edge_punctuation_takes_its_accented_words_color():
    import numpy as np
    from magic_hour_subtitles.core.models import RenderedWord, SubtitleState, FontRole
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    template, video, style, layout, _ = fixture()
    assert not style.neutral_accent_punctuation
    font = str(FONT_REGISTRY[template.preset.hero_font].path)
    size = max(1, round(style.font_size * 1.9))

    def masks(style, text, color):
        word = RenderedWord(text, 900, 500, font_role=FontRole.HIGHLIGHT, scale=1.9,
                            resolved_font_path=font, resolved_color=color)
        pixels = np.asarray(SubtitleRenderer(video, style).render(SubtitleState([word], start=0., end=1.)))[300:700]
        red = (pixels[..., 0] > 200) & (pixels[..., 1] < 80) & (pixels[..., 3] > 200)
        white = (pixels[..., 0] > 200) & (pixels[..., 1] > 200) & (pixels[..., 3] > 200)
        return red, white

    def columns(text, core):
        lead = text[:text.index(core)]
        full = measure_text(font, size, text)
        left = 900 - (min(0, full.bbox[0]) + max(full.advance, full.bbox[2])) / 2
        start = int(left + (measure_text(font, size, lead).advance if lead else 0))
        return start, int(left + measure_text(font, size, lead + core).advance)

    for text in ('COMMON.', 'COMMON?!', '"COMMON."'):
        start, end = columns(text, 'COMMON')
        red, white = masks(style, text, style.highlight_color)
        assert red[:, start + 2:end - 2].sum() > 1000, text  # letters keep the accent
        assert red[:, end + 2:].sum() > 20, text             # trailing punctuation shares it
        assert white.sum() == 0, text                        # nothing stays white
        if text.startswith('"'):
            assert red[:, :start - 2].sum() > 20, text       # so does a leading quote
        # Plans sealed with the historical flag still replay white punctuation.
        legacy_red, legacy_white = masks(replace(style, neutral_accent_punctuation=True), text, style.highlight_color)
        assert legacy_red[:, end + 2:].sum() == 0 and legacy_white[:, end + 2:].sum() > 20, text
    # A plain white word's punctuation is unchanged.
    red, white = masks(style, 'COMMON.', style.font_color)
    assert red.sum() == 0 and white[:, columns('COMMON.', 'COMMON')[1] + 2:].sum() > 20


def test_hanging_phrase_openers_move_forward_without_retiming():
    from magic_hour_subtitles._2_speech.caption_chunker import release_hanging_words
    words = [Word(t, i * .3, i * .3 + .25) for i, t in enumerate(
        'now than you were because you must have realized'.split())]
    captions = [Caption(words[:5]), Caption(words[5:])]
    fits = lambda caption: 1 + (len(caption.words) > 5)
    moved = release_hanging_words(captions, line_count=fits, max_lines=3, max_words=6)
    assert [w.text for w in moved[0].words] == ['now', 'than', 'you', 'were']
    assert [w.text for w in moved[1].words] == ['because', 'you', 'must', 'have', 'realized']
    assert [w for c in moved for w in c.words] == words  # same objects and timestamps
    # A move that would overflow the receiving block's rows is not made.
    assert release_hanging_words(captions, line_count=lambda c: 4 if len(c.words) > 4 else 1,
                                 max_lines=3, max_words=6) == captions
    # Punctuated endings are complete and stay.
    done = [Caption([Word('to', 0, .2), Word('crave', .2, .4), Word('anymore.', .4, .6)]),
            Caption([Word('and', .7, .9), Word('then', .9, 1.1)])]
    assert release_hanging_words(done, line_count=fits, max_lines=3, max_words=6) == done
    template = resolve_production_template(explicit_template='redline_kinetic').template
    assert template.release_hanging_words
    assert all(not resolve_production_template(explicit_template=t).template.release_hanging_words
               for t in ('sara',))


def test_reading_line_keeps_clearance_from_card_edges():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner, READING_LINE_OCCUPANCY_CLEARANCE
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyTrack
    from magic_hour_subtitles._1_understanding.occupancy.track import OccupancyRegion, OccupancyClass, make_evidence, SCHEMA_VERSION
    video = VideoInfo(1886, 1060, 30, 12.)
    layout = LayoutConfig(margin_x=151, margin_y=0)
    plans = _reading_line_plans(count=4)
    area = resolve_platform_safe_area(None, video.width, video.height)
    # A card whose top edge sits just below the primary block's measured bottom.
    primary_bottom = (.76 * video.height + 75) / video.height
    card = OccupancyRegion(kind='modal', cls=OccupancyClass.COSTLY, rect=(.33, primary_bottom + .005, .66, .97),
                           t_start=0., t_end=12., confidence=.79, detector_id='test', evidence=make_evidence())
    track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(card,))
    placed = PlacementPlanner(video, layout, production=True, occupancy_track=track).plan_reading_line(
        plans, _reading_line_frames(video), [(600, 150)] * 4, safe_area=area)
    gap = READING_LINE_OCCUPANCY_CLEARANCE * video.height
    assert all(p.placement.y + p.placement.height + gap <= card.rect[1] * video.height for p in placed)
    assert len({p.placement for p in placed}) == 1  # one shift, held: no oscillation


def test_redline_restored_subject_pocket_is_stable_clear_and_preserves_speech():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.redline_treatments import fit_redline_subject_pockets
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds
    template, video, style, layout, plans = fixture()
    empty = np.zeros((60,100),dtype=np.uint8)
    frames = [FrameAnalysis(float(i),i*30,100,60,empty,empty,empty,person_confidence=.9,
        face_directions=(FaceDirectionEvidence((.35,.15,.55,.4),'right',.95),)) for i in range(61)]
    plans = adapt_template_plans(plans,template,style=style,layout=layout,video_info=video)
    planner = PlacementPlanner(video,layout,production=True,face_side_only=True)
    fitted = fit_redline_subject_pockets(plans,planner,frames,video,style,layout,template.composition)
    assert fitted == fit_redline_subject_pockets(plans,planner,frames,video,style,layout,template.composition)
    assert [p.caption for p in fitted] == [p.caption for p in plans]
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    placed = planner.plan(fitted,frames,[engine.measure_dynamic_caption(p) for p in fitted])
    assert all(p.placement.name in ('FACE_RIGHT', 'bottom-center') for p in placed)
    # One anchor per name; centring odd/even-sized blocks may differ by a pixel.
    assert len({p.placement.name for p in placed}) <= 2
    for name in {p.placement.name for p in placed}:
        # Face-side blocks hug the face: their inner edge and line are constant.
        anchors = [(p.placement.x if name == 'FACE_RIGHT' else p.placement.x+p.placement.width if name == 'FACE_LEFT'
                    else p.placement.x+p.placement.width/2, p.placement.y+p.placement.height/2)
                   for p in placed if p.placement.name == name]
        assert max(abs(a[0]-b[0]) + abs(a[1]-b[1]) for a in anchors for b in anchors) <= 2
    for state in engine.build_dynamic_states(fitted,placed):
        for word in state.rendered_words:
            bounds = measure_rendered_word_bounds(state.visual_style or style,word)
            assert bounds[0] >= .55*video.width+min(video.width,video.height)*.025 or bounds[1] >= .4*video.height+min(video.width,video.height)*.025


def test_spoken_landing_accent_becomes_its_own_punch_block():
    from types import SimpleNamespace
    from magic_hour_subtitles._3_creative.semantics.acoustic_phrase_stress import split_punch_words
    words = [Word('the', 0., .2), Word('power', .25, .55), Word('of', .6, .7), Word('ambition', .75, 1.3)]
    plan = replace(analyze_captions([Caption(words)])[0], primary_span=(3,), hero_score=9.)
    following = replace(analyze_captions([Caption([Word('next', 1.6, 1.9)])])[0])
    stressed = [[SimpleNamespace(acoustic_score=.5)] * 3 + [SimpleNamespace(acoustic_score=.6)], []]
    lead, punch, rest = split_punch_words([plan, following], stressed)
    assert [w.text for w in lead.caption.words] == ['the', 'power', 'of'] and not lead.primary_span
    assert [w.text for w in punch.caption.words] == ['ambition'] and punch.primary_span == (0,)
    assert [w for p in (lead, punch) for w in p.caption.words] == words  # same Word objects and timing
    # No landing (no stress, no pause, not a hero): the block stays whole.
    flat = [[SimpleNamespace(acoustic_score=.5)] * 4, []]
    tight = replace(following, caption=Caption([Word('next', 1.32, 1.6)]))
    assert len(split_punch_words([plan, tight], flat)) == 2
    # Accent not at the end, or a lead-in too brief to read, never splits.
    assert len(split_punch_words([replace(plan, primary_span=(1,)), following], stressed)) == 2
    quick = replace(plan, caption=Caption([Word('a', 0., .1), Word('big', .1, .2), Word('win', .25, .9)]),
                    primary_span=(2,))
    assert len(split_punch_words([quick, following], stressed)) == 2


def test_long_blocks_split_at_natural_breaks_without_flashes():
    from magic_hour_subtitles._2_speech.caption_chunker import split_long_captions
    words = [Word('You', .23, .31), Word('still', .41, .55), Word('want', .55, .75),
             Word('to', .79, .85), Word('win.', .85, 1.05)]
    following = Caption([Word('next', 1.35, 1.6)])
    parts = split_long_captions([Caption(words), following], max_words=4)
    assert [[w.text for w in c.words] for c in parts] == [['You', 'still', 'want'], ['to', 'win.'], ['next']]
    assert [w for c in parts[:2] for w in c.words] == words
    # Never a one-word or sub-0.45 s part, never after a phrase opener: keep the block.
    rush = [Word(t, i * .1, i * .1 + .08) for i, t in enumerate('and what you can achieve'.split())]
    assert split_long_captions([Caption(rush)], max_words=4) == [Caption(rush)]
    template = resolve_production_template(explicit_template='redline_kinetic').template
    assert template.max_block_words == 4
    assert all(resolve_production_template(explicit_template=t).template.max_block_words is None
               for t in ('sara',))


def test_redline_pocket_never_squeezes_key_word_in_narrow_fixture():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.redline_treatments import fit_redline_subject_pockets, POCKET_KEY_STEPS
    template, video, style, layout, plans = fixture()
    empty = np.zeros((60,100),dtype=np.uint8)
    # A narrow facing pocket: short support blocks fit, a long punch word does not.
    frames = [FrameAnalysis(float(i),i*30,100,60,empty,empty,empty,person_confidence=.9,
        face_directions=(FaceDirectionEvidence((.58,.15,.72,.5),'right',.95),)) for i in range(61)]
    plans = adapt_template_plans(plans,template,style=style,layout=layout,video_info=video)
    planner = PlacementPlanner(video,layout,production=True,face_side_only=True)
    fitted = fit_redline_subject_pockets(plans,planner,frames,video,style,layout,template.composition)
    assert [p.caption for p in fitted] == [p.caption for p in plans]
    for before, after in zip(plans, fitted):
        if before.primary_span:
            key = before.primary_span[0]
            assert (after.resolved_word_styles[key].scale
                    >= POCKET_KEY_STEPS[-1] * before.resolved_word_styles[key].scale * .99)
    # Blocks that cannot keep their size in the pocket fall back; the rest stay
    # beside the face, and neither shrinks ordinary words below the floor.
    assert any('redline:lower-center-fit' in p.prominence_reasons for p in fitted)
    assert all(_ordinary_scales(p) >= .86 - 1e-6 for p in fitted)


def test_redline_role_subjects_override_loud_fillers_without_inheriting_hero_strength():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template,_,_,_,_=fixture()
    texts=['a comedian','his job','a photographer','my passion is ceramics']
    plans=analyze_captions([Caption([Word(t,i+j*.2,i+(j+1)*.2,alignment_score=.95) for j,t in enumerate(text.split())]) for i,text in enumerate(texts)])
    plans=[replace(p,primary_span=(0,),hero_score=30.,hero_reason='stress:phrase-winner') for p in plans]
    result=compile_redline_treatments(plans,template)
    for i,expected in [(0,'comedian'),(2,'photographer'),(3,'ceramics')]:
        p=result[i]
        assert [p.caption.words[k].text for k in p.primary_span] == [expected]
        assert p.design_intensity == 'ACCENT' and p.hero_score == 7.
    assert [p.caption for p in result] == [p.caption for p in plans]
    repeated=compile_redline_treatments(result,template)
    assert [(p.primary_span,p.resolved_word_styles,p.hero_score) for p in result] == [
        (p.primary_span,p.resolved_word_styles,p.hero_score) for p in repeated]


def test_redline_cadence_cannot_certify_unsupported_words_and_keeps_contrast_beats():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template,_,_,_,_=fixture()
    plans=analyze_captions([Caption([Word('voice',0.,.3,alignment_score=.02)]),
        Caption([Word('photographer',.4,.8,alignment_score=.03)]),
        Caption([Word('You',1.,1.3,alignment_score=.9)]),
        Caption([Word('future',1.4,1.8,alignment_score=.9)])])
    plans=[replace(p,primary_span=(0,),hero_score=22.) for p in plans]
    result=compile_redline_treatments(plans,template)
    assert all(not p.primary_span and p.design_intensity == 'BASE' for p in result[:2])
    assert result[2].primary_span == (0,) and result[2].hero_score == 22.
    assert result[3].primary_span == (0,) and result[3].hero_score == 22.


def test_redline_content_words_replace_generic_stress_and_quiet_blocks_keep_cadence():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template,_,_,_,_=fixture()
    texts=['this robot','seems to be','looks tired','running on empty','a champion','his passion is boxing']
    plans=analyze_captions([Caption([Word(t,i+j*.2,i+(j+1)*.2) for j,t in enumerate(text.split())]) for i,text in enumerate(texts)])
    plans=[replace(p,primary_span=(),hero_score=0.) for p in plans]
    plans[0]=replace(plans[0],primary_span=(0,),hero_score=20.)
    result=compile_redline_treatments(plans,template)
    assert result[0].caption.words[result[0].primary_span[0]].text == 'robot'
    assert sum(bool(p.primary_span) for p in result) >= 3
    assert all(p.hero_score == 7. for p in result if p.primary_span)


def test_redline_content_selection_does_not_stem_nouns_into_stopwords():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template,_,_,_,_=fixture()
    plan=analyze_captions([Caption([Word('the',0.,.2),Word('news',.2,.5)])])[0]
    plan=replace(plan,primary_span=(),hero_score=0.)
    result=compile_redline_treatments([plan],template)[0]
    assert result.primary_span == (1,) and result.resolved_word_styles[1].color == '#FD060A'


def test_redline_oversized_neighbour_does_not_push_readable_blocks_below_face():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis,FaceDirectionEvidence
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments,fit_redline_subject_pockets
    template,video,style,layout,_=fixture()
    texts=['a win','electroencephalographically','a goal']
    plans=analyze_captions([Caption([Word(t,i*2+j*.3,i*2+(j+1)*.3) for j,t in enumerate(text.split())]) for i,text in enumerate(texts)])
    authored=compile_redline_treatments(plans,template)
    empty=np.zeros((60,100),dtype=np.uint8)
    frames=[FrameAnalysis(float(i),i*30,100,60,empty,empty,empty,person_confidence=.9,
        face_directions=(FaceDirectionEvidence((.46,.15,.55,.50),'right',.95),)) for i in range(61)]
    planner=PlacementPlanner(video,layout,production=True,face_side_only=True,font_size=style.font_size)
    fitted=fit_redline_subject_pockets(authored,planner,frames,video,style,layout,template.composition)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    placed=planner.plan_fixed_face_side(fitted,frames,[engine.measure_dynamic_caption(p) for p in fitted])
    assert all(placed[i].placement.name == 'FACE_RIGHT' and not placed[i].degraded for i in [0,2])
    assert all('redline:lower-center-fit' not in fitted[i].prominence_reasons for i in [0,2])
    assert [p.caption for p in fitted] == [p.caption for p in authored]


def _ordinary_scales(plan):
    """The smallest resolved scale among a block's non-highlight words."""
    key = plan.primary_span[0] if plan.primary_span else None
    return min((w.scale for i, w in enumerate(plan.resolved_word_styles) if i != key), default=1.)


def test_ordinary_words_keep_their_size_floor_in_long_blocks_and_face_pockets():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.redline_treatments import (
        compile_redline_treatments, fit_redline_subject_pockets, SUPPORT_FLOOR_SCALE)
    template, video, style, layout, _ = fixture()
    texts = ['something catastrophic', 'your housewarming gift', 'you gotta understand', 'could have happened']
    plans = analyze_captions([Caption([Word(t, i*2+j*.4, i*2+(j+1)*.4) for j, t in enumerate(text.split())])
                              for i, text in enumerate(texts)])
    authored = compile_redline_treatments(plans, template, style=style, layout=layout, video_info=video)
    assert all(_ordinary_scales(p) >= SUPPORT_FLOOR_SCALE - 1e-6 for p in authored)
    empty = np.zeros((60, 100), dtype=np.uint8)
    frames = [FrameAnalysis(float(i), i*30, 100, 60, empty, empty, empty, person_confidence=.9,
        face_directions=(FaceDirectionEvidence((.44, .15, .56, .5), 'right', .95),)) for i in range(9)]
    planner = PlacementPlanner(video, layout, production=True, face_side_only=True, font_size=style.font_size)
    fitted = fit_redline_subject_pockets(authored, planner, frames, video, style, layout, template.composition)
    assert all(_ordinary_scales(p) >= SUPPORT_FLOOR_SCALE - 1e-6 for p in fitted)
    assert [p.caption for p in fitted] == [p.caption for p in plans]


def test_highlights_are_capped_and_a_lone_highlight_stays_smaller():
    from magic_hour_subtitles._3_creative.style.redline_treatments import compile_redline_treatments
    template, _, _, _, _ = fixture()
    plans = analyze_captions([Caption([Word('photographer', 0., .6)]),
                              Caption([Word('a', 2., 2.2), Word('champion', 2.2, 2.8)])])
    result = compile_redline_treatments([replace(p, primary_span=(len(p.caption.words)-1,), hero_score=9.)
                                         for p in plans], template)
    lone, paired = (p.resolved_word_styles[p.primary_span[0]].scale for p in result)
    assert (lone, paired) == (1.35, 1.7)
    assert max(w.scale for p in result for w in p.resolved_word_styles) <= 2.0


def test_a_capitalised_name_is_not_split_into_a_punch_block():
    from magic_hour_subtitles._3_creative.semantics.acoustic_phrase_stress import split_punch_words
    def block(*texts):
        words = [Word(t, i*.5, i*.5+.4) for i, t in enumerate(texts)]
        return replace(analyze_captions([Caption(words)])[0], primary_span=(len(words)-1,), hero_score=20.)
    assert len(split_punch_words([block('my', 'name', 'Jane', 'Doe.')])) == 1
    assert len(split_punch_words([block('the', 'power', 'of', 'Ambition')])) == 2


@pytest.mark.parametrize('fallback_covers_face', [True, False])
def test_smaller_type_beside_the_face_is_only_a_last_resort(fallback_covers_face):
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.redline_treatments import (
        compile_redline_treatments, fit_redline_subject_pockets, LAST_RESORT_FLOOR_SCALE, SUPPORT_FLOOR_SCALE)
    template, video, style, layout, _ = fixture()
    plans = analyze_captions([Caption([Word('you', 0., .4), Word('gotta', .4, .8), Word('understand', .8, 1.6)])])
    authored = compile_redline_treatments(plans, template, style=style, layout=layout, video_info=video)
    # A close-up reaching into the lower band, or a face well above it.
    bottom = .95 if fallback_covers_face else .45
    empty = np.zeros((60, 100), dtype=np.uint8)
    outcomes = []
    for left in (.40, .42, .44, .46, .48):
        frames = [FrameAnalysis(float(i), i*30, 100, 60, empty, empty, empty, person_confidence=.9,
            face_directions=(FaceDirectionEvidence((left, .12, .72, bottom), 'left', .95),)) for i in range(3)]
        planner = PlacementPlanner(video, layout, production=True, face_side_only=True, font_size=style.font_size)
        fitted = fit_redline_subject_pockets(authored, planner, frames, video, style, layout, template.composition)[0]
        smaller = 'redline:last-resort-size' in fitted.prominence_reasons
        floor = LAST_RESORT_FLOOR_SCALE if smaller else SUPPORT_FLOOR_SCALE
        assert _ordinary_scales(fitted) >= floor - 1e-6
        assert not (smaller and 'redline:lower-center-fit' in fitted.prominence_reasons)
        outcomes.append(smaller)
    assert any(outcomes) == fallback_covers_face


def test_face_clear_recovery_takes_a_free_spot_only_when_enabled():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video = VideoInfo(1920, 1080, 30, 4.)
    plans = _reading_line_plans(count=2)
    empty = np.zeros((60, 100), dtype=np.uint8)
    # A close-up filling the lower frame: neither pocket nor a lower line is clear, the top is.
    face = (.24, .35, .80, .96)
    frames = [FrameAnalysis(i * .5, i * 15, 100, 60, empty, empty, empty, empty, person_confidence=.9,
        face_directions=(FaceDirectionEvidence(face, 'right', .95),)) for i in range(8)]
    sizes = [(560, 170)] * 2
    off = PlacementPlanner(video, LayoutConfig(), production=True, face_side_only=True,
                           font_size=94).plan_fixed_face_side(plans, frames, sizes)
    on = PlacementPlanner(video, LayoutConfig(), production=True, face_side_only=True, font_size=94,
                          face_clear_recovery=True).plan_fixed_face_side(plans, frames, sizes)
    assert all(p.degraded and 'face-overlap' in p.fallback_reason for p in off)
    for placed in on:
        box = placed.placement
        assert not placed.degraded and placed.change_reason.endswith(':face-clear-spot')
        assert (box.x + box.width <= face[0] * video.width or box.x >= face[2] * video.width
                or box.y + box.height <= face[1] * video.height or box.y >= face[3] * video.height)
        assert 0 <= box.x and box.x + box.width <= video.width and 0 <= box.y
    assert resolve_production_template(explicit_template='redline_kinetic').template.face_clear_recovery
    assert not resolve_production_template(explicit_template='sara').template.face_clear_recovery


def test_portrait_keeps_ordinary_words_readable_before_the_highlight_size():
    from magic_hour_subtitles._3_creative.style.redline_treatments import (
        compile_redline_treatments, SUPPORT_FLOOR_SCALE)
    template, _, _, _, _ = fixture()
    video = VideoInfo(720, 1280, 30, 61.)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
                                          LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    texts = ['to drop any questions', 'a really cool external']
    plans = analyze_captions([Caption([Word(t, i*2+j*.4, i*2+(j+1)*.4) for j, t in enumerate(text.split())])
                              for i, text in enumerate(texts)])
    plans = [replace(p, primary_span=(len(p.caption.words)-1,), hero_score=9.) for p in plans]
    result = compile_redline_treatments(plans, template, style=style, layout=layout, video_info=video)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    for plan in result:
        key = plan.primary_span[0]
        scales = [w.scale for w in plan.resolved_word_styles]
        assert _ordinary_scales(plan) >= SUPPORT_FLOOR_SCALE - .02
        assert scales[key] >= max(scales) - 1e-6 or scales[key] >= 1.3 * _ordinary_scales(plan)
        assert len(plan.resolved_lines) <= 3
        assert engine.measure_dynamic_caption(plan)[0] <= engine.area_width + 1
    assert [p.caption for p in result] == [p.caption for p in plans]
