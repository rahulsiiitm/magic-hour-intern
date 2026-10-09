from dataclasses import replace
from unittest.mock import patch
import pytest
from src.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, ContentCategory
from src._3_creative.style.template_registry import resolve_production_template, TEMPLATE_CATALOG, LAUNCH_TEMPLATE_IDS
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from src._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from src._3_creative.creative_plan_replay import build_states_from_creative_plan
from src._4_layout.layout import LayoutEngine, resolve_visual_config, approve_execution_geometry
from src._3_creative.typography.typography import FONT_REGISTRY


def fixture():
    template = resolve_production_template(explicit_template='stacked_condensed').template
    video = VideoInfo(1886, 1060, 30, 61.)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    phrases = ['This powerful Transformation', 'Breakthrough changes everything',
               'A beautiful promise matters', 'Transformation', 'A powerful promise'] * 4
    plans = analyze_captions([Caption([Word(t, i*3+j*.3, i*3+(j+1)*.3)
                             for j,t in enumerate(text.split())]) for i,text in enumerate(phrases)])
    return template, video, style, layout, plans



def test_canonical_identity_alias_face_and_no_semantic_hero():
    template,video,style,layout,plans=fixture()
    assert len(LAUNCH_TEMPLATE_IDS)==7 and template.version==3
    assert 'educational-focus' not in TEMPLATE_CATALOG
    assert resolve_production_template(explicit_template='stacked_condensed').template is template
    assert FONT_REGISTRY[template.preset.primary_font].path.name=='Anton-Regular.ttf'
    assert style.text_blend_mode == "difference" and style.shadow_alpha == 0
    assert style.uppercase and style.font_path==style.editorial_font_path
    assert style.font_color==style.highlight_color=='#FFFFFF'
    assert layout.max_lines==4 and layout.max_scale==1
    assert template.composition.whole_caption_reveal
    assert template.composition.word_spacing_multiplier==2.4
    adapted=adapt_template_plans(plans,template,style=style,layout=layout,video_info=video)
    assert adapted==adapt_template_plans(adapted,template)
    assert [p.caption for p in adapted]==[p.caption for p in plans]
    for p in adapted:
        assert not p.primary_span and p.v3_hero_index is None
        assert not p.design_intensity and p.design_composition=='balanced_stack'
        assert len({r.scale for r in p.resolved_word_styles})==1
        assert all(r.color=='#FFFFFF' for r in p.resolved_word_styles)
        assert 1 <= len(p.resolved_lines) <= 4
        assert [k for r in p.resolved_lines for k in range(r.word_start,r.word_end)]==list(range(len(p.caption.words)))


@pytest.mark.parametrize('dimensions',[(720,1280),(1886,1060)])
def test_depths_complete_reveal_containment_and_stability(dimensions):
    from src._4_layout.text_measurement import measure_rendered_word_bounds
    template,_,_,_,_=fixture()
    video=VideoInfo(*dimensions,30.,20.)
    style,layout=resolve_visual_config(video,StyleConfig(style_v3=True),LayoutConfig())
    style=apply_caption_style_preset(style,template.preset)
    style,layout=apply_template_execution_settings(style,layout,template,video)
    phrases=['Strong','More difficult','Do you have','Build one strong block','Never ignore this meaningful change']
    plans=analyze_captions([Caption([Word(t,i*3+j*.2,i*3+(j+1)*.2) for j,t in enumerate(text.split())]) for i,text in enumerate(phrases)])
    adapted=adapt_template_plans(plans,template,style=style,layout=layout,video_info=video)
    assert {1,2,3,4} <= {len(p.resolved_lines) for p in adapted}
    draft=compile_creative_plan(adapted,video,style=style,layout=layout,template=template)
    projected,_,style=creative_plan_to_layout_input(draft,adapted,style)
    states=LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(projected)
    states,_=approve_execution_geometry(states,projected,video,style,layout)
    for i,p in enumerate(projected):
        end=projected[i+1].caption.start if i+1<len(projected) else float('inf')
        block=[s for s in states if p.caption.start<=s.start<end]
        assert block and all(len(s.rendered_words)==len(p.caption.words) for s in block)
        assert len({tuple((w.x,w.y) for w in s.rendered_words) for s in block})==1
        for s in block:
            for w in s.rendered_words:
                b=measure_rendered_word_bounds(s.visual_style or style,w)
                assert layout.margin_x <= b[0] < b[2] <= video.width-layout.margin_x
                assert 0 <= b[1] < b[3] <= video.height
                assert w.text==w.text.upper() and w.y_offset==0


def test_category_independence_and_immutable_replay(tmp_path):
    template,video,style,layout,plans=fixture()
    a=compile_creative_plan(plans,video,style=style,layout=layout,template=template,category=ContentCategory.PRODUCT_TECH)
    b=compile_creative_plan(plans,video,style=style,layout=layout,template=template,category=ContentCategory.PODCAST_INTERVIEW)
    assert a.captions==b.captions and a.typography==b.typography
    projected,_,style=creative_plan_to_layout_input(a,plans,style)
    states=LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(projected)
    states,_=approve_execution_geometry(states,projected,video,style,layout)
    source=tmp_path/'source.mp4';source.write_bytes(b'identity')
    final=finalize_creative_plan(a,states=states,plans=projected,style=style,layout=layout,video_info=video,source_video=source,composition=template.composition)
    path=tmp_path/'plan.json';save_creative_plan(final,path);loaded=load_creative_plan(path)
    assert loaded.template_id=='stacked_condensed' and loaded.template_revision==3
    assert loaded.captions==final.captions
    assert loaded.execution_data["execution_style"].text_blend_mode == "difference"
    assert loaded.execution_data['execution_composition'].whole_caption_reveal
    with patch('src._3_creative.style.template_registry.TEMPLATE_CATALOG',{}),patch('src._4_layout.balanced_stack.measure_balanced_stack',side_effect=AssertionError('regroup')),patch('src._3_creative.style.template_adaptation.adapt_template_plans',side_effect=AssertionError('adapt')):
        assert build_states_from_creative_plan(loaded,video)==list(final.approved_states)


def test_unresolved_measurement_context_fails_clearly():
    template,_,_,_,plans=fixture()
    with pytest.raises(ValueError,match='resolved style'):
        adapt_template_plans(plans,template)
