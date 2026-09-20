"""Creative intent reaches the real production planner/layout/renderer through one pipeline."""
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np
import pytest

from src._3_creative.semantics.creative_profile import *
from src._3_creative.style.style_library import *
from src._1_understanding.analysis_cache import build_analysis_manifest
from src.core.models import (Caption, FrameAnalysis, PipelineConfig, LayoutConfig, StyleConfig,
                                        VideoInfo, FontRole)
from src._3_creative.planning.caption_analysis import analyze_captions
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src.pipeline import run_pipeline
from src._3_creative.placement.placement import PlacementPlanner
from src._5_render.renderer import SubtitleRenderer
from src._3_creative.style.styles import get_word_font_role
from src._3_creative.typography.typography import FONT_REGISTRY


def words(text):
    return [Word(t,.1+i*.3,.1+(i+1)*.3,aligned_start=.1+i*.3,aligned_end=.1+(i+1)*.3,
                 alignment_source="wav2vec2-ctc") for i,t in enumerate(text.split())]


def test_emotional_and_neutral_podcast_are_distinct():
    profiler=CreativeProfiler()
    emotional=profiler.profile(words("I remember my family and feeling anxiety alone"),ContentCategory.PODCAST_INTERVIEW)
    neutral=profiler.profile(words("Today we discuss the process and the report"),ContentCategory.PODCAST_INTERVIEW)
    assert select_creative_style(emotional).font_pairing=="podcast_emotional"
    assert select_creative_style(neutral).font_pairing=="clean_information"
    assert emotional.energy is MotionIntensity.LOW


def test_technical_profile_selects_geometric_pair():
    p=CreativeProfiler().profile(words("This OLED display RTX graphics laptop delivers performance"),ContentCategory.PRODUCT_TECH)
    assert select_creative_style(p).font_pairing=="tech_geometric"
    assert p.effect_intent is EffectIntent.CRISP_WHITE
    selected=select_creative_style(p)
    assert SemanticFontRole.TECHNICAL in selected.accent_roles
    assert SemanticFontRole.NUMERIC in selected.accent_roles
    assert SemanticFontRole.EDITORIAL not in selected.accent_roles


@pytest.mark.parametrize(
    "category",
    [c for c in ContentCategory if c is not ContentCategory.UNKNOWN],
)
def test_each_category_has_three_approved_pairings(category):
    choices=[s for s in STYLE_LIBRARY.values() if s.category is category]
    assert len({s.font_pairing for s in choices})>=3
    for choice in choices:
        pair=FONT_PAIRINGS[choice.font_pairing].pair
        for key in (pair.primary_font,pair.highlight_font):
            assert key in FONT_REGISTRY and FONT_REGISTRY[key].path.is_file()
        assert choice.effect in EFFECTS


def test_determinism_and_confidence_fallbacks():
    p=CreativeProfile(ContentCategory.PODCAST_INTERVIEW,mood=Mood.VULNERABLE,confidence=.9)
    assert select_creative_style(p)==select_creative_style(p)
    assert select_creative_style(replace(p,confidence=.2)).id==CATEGORY_DEFAULTS[p.category]
    assert select_creative_style(CreativeProfile(ContentCategory.OTHER)) is None
    assert select_creative_style({"font":"arbitrary","effect":"dangerous"}) is None
    with pytest.raises(ValueError): CreativeProfile(ContentCategory.OTHER,mood="arbitrary")
    with pytest.raises(ValueError): CreativeProfile(ContentCategory.OTHER,confidence=float("nan"))


def test_unauthorized_style_record_cannot_set_renderer_parameters():
    base=StyleConfig()
    chosen=next(iter(STYLE_LIBRARY.values()))
    assert resolve_creative_style(base,replace(chosen,font_pairing="arbitrary"))==(base,None)


def test_soft_white_is_selective_and_bounded():
    profile=CreativeProfile(ContentCategory.PODCAST_INTERVIEW,mood=Mood.VULNERABLE,
                            typography_intent=TypographyIntent.HUMAN,confidence=.9)
    base,_=resolve_visual_config(VideoInfo(720,1280,30,5),StyleConfig(style_v3=True),LayoutConfig())
    style,_=resolve_creative_style(base,select_creative_style(profile))
    assert style.white_glow_alpha==0
    assert 0<style.white_glow_highlight_alpha<=85
    assert style.shadow_alpha<base.shadow_alpha
    with pytest.raises(ValueError): EffectProfile(EffectIntent.SOFT_WHITE,255,.5,255,9)


def test_emotional_font_only_maps_existing_eligible_emotional_hero():
    plans=analyze_captions([Caption(words("my feeling matters")),Caption(words("the processor matters"))])
    plans=[replace(p,v3_hero_index=1) for p in plans]
    plans=assign_semantic_roles(plans)
    style=StyleConfig(style_v3=True,creative_accent_roles=(SemanticFontRole.EMOTIONAL,),editorial_word_limit=1)
    assert get_word_font_role(plans[0],1,style) is FontRole.HIGHLIGHT
    assert get_word_font_role(plans[1],1,style) is FontRole.PRIMARY
    assert get_word_font_role(plans[0],0,style) is FontRole.PRIMARY


@pytest.mark.parametrize("adaptive",[False,True])
def test_production_general_planner_excludes_top_and_never_splits(adaptive):
    video=VideoInfo(1280,720,30,5); empty=np.zeros((90,160),np.uint8)
    frames=[FrameAnalysis(t,i,160,90,empty,empty,empty,scene_cut=i==1) for i,t in enumerate((0,1,2))]
    plans=analyze_captions([Caption(words("Product display performance"))])
    placements=PlacementPlanner(video,LayoutConfig(),production=True,adaptive=adaptive).plan(plans,frames,[(200,100)])
    assert len(placements)==1
    assert all(not n.startswith(("top","upper")) for n in placements[0].scores)


def run_real_components(tmp_path,category,text,creative=True,auto=False,position=None):
    source=tmp_path/"source.mp4"; source.touch()
    video=VideoInfo(720,1280,30,6)
    data=words(text); mask=np.zeros((160,90),np.uint8); mask[10:100,20:65]=255
    frames=[FrameAnalysis(t,i,90,160,mask,np.zeros_like(mask),np.zeros_like(mask),
                          person_confidence=.9,scene_cut=t==2.5) for i,t in enumerate(np.arange(0,6,.5))]
    config=PipelineConfig(ai_creative=False, input_video=source,output_video=tmp_path/"out.mp4",style_v3=True,
        style=StyleConfig(style_v3=True),layout=LayoutConfig(position=position or "bottom-center-safe",margin_x=70,margin_y=60),
        content_category=None if auto else category,auto_classify_content=auto,creative_style=creative,
        smart_placement=True,caption_diagnostics=False)
    captured={}; diagnostic=[]

    def analyze_frames(analyzer, path, info):
        analyzer.analysis_manifest = build_analysis_manifest(path, info, analyzer.config)
        return frames

    with patch("src.pipeline.transcribe",return_value=data), \
         patch("src.pipeline.align_words",side_effect=lambda _,w,**kw:w), \
         patch("src.pipeline.VisionAnalyzer.analyze",autospec=True,side_effect=analyze_frames), \
         patch("src.pipeline.sample_visual_intent",return_value=(VisualDensity.MEDIUM,VisualCharacter.SOFT)), \
         patch("src.pipeline.compose",side_effect=lambda **kw:captured.update(kw)), \
         patch("src.pipeline.build_transcript_classifier") as transcript, \
         patch("src.pipeline.classify_video_visual") as visual:
        if auto:
            from src.understanding.content_classification import GenrePrediction,VideoGenre
            prediction=GenrePrediction(VideoGenre.PODCAST,.95)
            transcript.return_value.classify.return_value=prediction
            visual.return_value=prediction
        run_pipeline(config,video_info=video,diagnostics_callback=diagnostic.append)
    return diagnostic[0],captured


@pytest.mark.parametrize("category,text,planner",[
    # Explicit smart placement opts the short-form preset into the canonical
    # occupancy-aware podcast planner while preserving its typography.
    (ContentCategory.PODCAST_INTERVIEW,"I remember my memory and feeling with family", "podcast-v1.1-short-form"),
    (ContentCategory.PRODUCT_TECH,"The OLED display RTX graphics laptop has incredible performance", "general"),
])
def test_production_smoke_and_flag_does_not_steer_anchors(tmp_path,category,text,planner):
    on,render_on=run_real_components(tmp_path,category,text,True)
    off,render_off=run_real_components(tmp_path,category,text,False)
    assert on.creative_diagnostics["planner_type"]==planner
    assert [(p.placement.name,p.placement.x,p.placement.y) for p in on.placement_plans]==[
        (p.placement.name,p.placement.x,p.placement.y) for p in off.placement_plans]
    assert [(p.caption.text,p.caption.start,p.caption.end) for p in on.caption_plans]==[
        (p.caption.text,p.caption.start,p.caption.end) for p in off.caption_plans]
    assert not off.creative_diagnostics["active"]
    if category is ContentCategory.PODCAST_INTERVIEW:
        # Short-form reference typography owns this path regardless of the
        # generic creative experiment flag.
        assert on.resolved_style == off.resolved_style
        assert on.caption_style_preset == "podcast-short-editorial"
    else:
        assert on.resolved_style.font_pair!=off.resolved_style.font_pair
    again,render_again=run_real_components(tmp_path,category,text,True)
    assert again.resolved_style==on.resolved_style
    assert render_again["states"]==render_on["states"]
    renderer=SubtitleRenderer(on.video_info,on.resolved_style)
    coords={}
    for state in render_on["states"]:
        bbox=renderer.render(state).getbbox()
        if bbox:
            assert bbox[0]>=0 and bbox[2]<=720 and bbox[3]<=1154
        for w in state.rendered_words:
            assert w.y_offset==0
            coords.setdefault(w.raw_start,set()).add((w.x,w.y))
    assert all(len(c)==1 for c in coords.values())
    assert all(not p.placement.name.lower().startswith(("top","upper")) for p in on.placement_plans)


def test_auto_category_and_manual_upper_safety(tmp_path):
    d,_=run_real_components(tmp_path,ContentCategory.PODCAST_INTERVIEW,"I remember my feeling and family",auto=True,position="top")
    assert d.content_category_source=="automatic"
    assert d.caption_style_preset == "podcast-short-editorial"
    assert d.caption_style_preset_source == "podcast-short-form"
    assert d.resolved_layout.position=="bottom-center-safe"


def test_rollback_style_resolution_is_unchanged():
    base,_=resolve_visual_config(VideoInfo(1280,720,30,5),StyleConfig(style_v3=True),LayoutConfig())
    assert resolve_creative_style(base,None)==(base,None)


def test_optional_visual_dependencies_do_not_block_creative_fallback():
    with patch.dict("sys.modules", {"cv2": None}):
        assert sample_visual_intent("unavailable.mp4", 10) == (
            VisualDensity.MEDIUM, VisualCharacter.NEUTRAL)
