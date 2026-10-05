"""Manual handwritten identity, selective hierarchy and sealed execution."""
from dataclasses import replace
from math import floor
from unittest.mock import patch
import pytest

from src.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, ContentCategory
from src._3_creative.style.template_registry import resolve_production_template, TEMPLATE_CATALOG, LAUNCH_TEMPLATE_IDS
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from src._3_creative.style.handwritten_treatments import compile_handwritten_treatments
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
    phrases = ['This powerful Transformation', 'Breakthrough changes everything',
               'A beautiful promise matters', 'Transformation', 'A powerful promise'] * 4
    plans = analyze_captions([Caption([Word(t, i*3+j*.3, i*3+(j+1)*.3)
                             for j,t in enumerate(text.split())]) for i,text in enumerate(phrases)])
    return template, video, style, layout, plans


def test_identity_registered_faces_no_genre_routing_and_restrained_motion():
    template, _, style, layout, _ = fixture()
    assert len(LAUNCH_TEMPLATE_IDS) == 6 and template.version == 2
    assert 'tech-premium' not in TEMPLATE_CATALOG
    assert resolve_production_template(explicit_template='handwritten_hero').template is template
    support = FONT_REGISTRY[template.preset.primary_font]
    assert (support.family, support.weight, support.path.name) == ('Kalam', 400, 'Kalam-Regular.ttf')
    assert FONT_REGISTRY[template.preset.hero_font].path.name == 'Anton-Regular.ttf'
    assert not style.uppercase and template.composition.hero_uppercase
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
    with patch('src._3_creative.style.template_adaptation.resolve_phrase_prominence', return_value=ranked):
        adapted = adapt_template_plans(plans, template)
    assert adapted == adapt_template_plans(adapted, template)
    strong = [i for i,p in enumerate(adapted) if p.design_intensity != 'BASE']
    heroes = [i for i,p in enumerate(adapted) if p.design_intensity == 'HERO']
    assert len(strong) <= floor(len(plans)*.35) and len(heroes) <= floor(len(plans)*.10)
    assert heroes and all(b-a>1 for a,b in zip(strong,strong[1:]))
    assert all(adapted[b].caption.start-adapted[a].caption.start >= 6 for a,b in zip(heroes,heroes[1:]))
    assert [p.caption for p in adapted] == [p.caption for p in plans]
    for p in adapted:
        assert len(p.resolved_word_styles) == len(p.caption.words)
        assert sum(w.color == '#ADFF00' for w in p.resolved_word_styles) <= 1
        if p.resolved_lines:
            assert [k for row in p.resolved_lines for k in range(row.word_start,row.word_end)] == list(range(len(p.caption.words)))
        if p.design_intensity == 'BASE':
            assert all(w.color == '#FFFFFF' and w.scale == .95 for w in p.resolved_word_styles)


def test_vocabulary_is_ordered_measured_and_preserves_role_casing():
    template, video, style, layout, plans = fixture()
    # Controlled prominence tests grammar capabilities, not random selection.
    selected = [replace(p, primary_span=(key,), hero_score=20.)
                for p,key in zip(plans, [2,0,1,0,2]*4)]
    adapted = compile_handwritten_treatments(selected, template)
    assert {'support_above_hero','hero_leading_support','two_line_support_hero','isolated_hero'} <= {p.design_composition for p in adapted}
    beside = replace(selected[0], caption=Caption([Word('A',0.,.3), Word('Promise',.3,.8)]), primary_span=(1,))
    assert compile_handwritten_treatments([beside],template)[0].design_composition == 'support_beside_hero'
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    states = engine.build_dynamic_states(adapted)
    texts = {w.text for s in states for w in s.rendered_words}
    assert 'This' in texts and 'TRANSFORMATION' in texts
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
    assert loaded.template_id == 'handwritten_hero' and loaded.template_revision == 2
    assert loaded.captions == final.captions
    assert loaded.execution_data["execution_composition"].hero_uppercase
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
    assert {w.text for w in settled.rendered_words} == {'A','TRANSFORMATION','matters'}
