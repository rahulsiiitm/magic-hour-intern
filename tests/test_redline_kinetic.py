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
    assert len(LAUNCH_TEMPLATE_IDS) == 6 and template.version == 2
    assert 'social-punch' not in TEMPLATE_CATALOG
    assert resolve_production_template(explicit_template='social-punch').template is template
    assert FONT_REGISTRY[template.preset.primary_font].family == 'Montserrat'
    assert FONT_REGISTRY[template.preset.primary_font].weight == 800
    assert FONT_REGISTRY[template.preset.hero_font].family == 'Anton'
    assert FONT_REGISTRY[template.preset.hero_font].path.name == 'Anton-Regular.ttf'
    assert style.uppercase and style.font_color == '#FFFFFF' and style.highlight_color == '#FD060A'
    assert layout.max_lines == 3
    assert not template.motion.caption_enter_enabled and template.motion.normal_reveal_scale == 1
    assert template.motion.highlight_reveal_scale == 1 and template.motion.caption_enter_y_offset_ratio == 0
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
            assert all(w.color == '#FFFFFF' and w.scale == 1 for w in p.resolved_word_styles)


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
    assert loaded.template_id == 'redline_kinetic' and loaded.template_revision == 2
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
