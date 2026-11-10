"""Creative intent reaches the real production planner/layout/renderer through one pipeline."""
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np
import pytest

from magic_hour_subtitles._3_creative.semantics.creative_profile import *
from magic_hour_subtitles._3_creative.style.approved_creative_styles import *
from magic_hour_subtitles._1_understanding.analysis_cache import build_analysis_manifest
from magic_hour_subtitles.core.models import (Caption, FrameAnalysis, PipelineConfig, LayoutConfig, StyleConfig,
                                        VideoInfo, FontRole)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import get_word_font_role
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles.core.contracts import CaptionStyleMode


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
    base,_=resolve_visual_config(VideoInfo(720,1280,30,5),StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),LayoutConfig())
    style,_=resolve_creative_style(base,select_creative_style(profile))
    assert style.white_glow_alpha==0
    assert 0<style.white_glow_highlight_alpha<=85
    assert style.shadow_alpha<base.shadow_alpha
    with pytest.raises(ValueError): EffectProfile(EffectIntent.SOFT_WHITE,255,.5,255,9)


def test_emotional_font_only_maps_existing_eligible_emotional_hero():
    plans=analyze_captions([Caption(words("my feeling matters")),Caption(words("the processor matters"))])
    plans=[replace(p,dynamic_hero_index=1) for p in plans]
    plans=assign_semantic_roles(plans)
    style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC,creative_accent_roles=(SemanticFontRole.EMOTIONAL,),editorial_word_limit=1)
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


def run_real_components(tmp_path,category,text,creative=True,auto=False,position=None,template=None,ai_palette=False,bright=False):
    source=tmp_path/"source.mp4"; source.touch()
    video=VideoInfo(720,1280,30,6)
    data=words(text); mask=np.zeros((160,90),np.uint8); mask[10:100,20:65]=255
    frames=[FrameAnalysis(t,i,90,160,mask,np.zeros_like(mask),np.zeros_like(mask),
                          person_confidence=.9,scene_cut=t==2.5,gray_map=np.full_like(mask,255) if bright else None) for i,t in enumerate(np.arange(0,6,.5))]
    config=PipelineConfig(ai_creative=False, input_video=source,output_video=tmp_path/"out.mp4",style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),layout=LayoutConfig(position=position or "bottom-center-safe",margin_x=70,margin_y=60),
        content_category=None if auto else category,auto_classify_content=auto,creative_style=creative,
        smart_placement=True,caption_diagnostics=False,caption_style_preset=template,ai_palette=ai_palette)
    captured={}; diagnostic=[]

    def analyze_frames(analyzer, path, info):
        analyzer.analysis_manifest = build_analysis_manifest(path, info, analyzer.config)
        return frames

    with patch("magic_hour_subtitles.pipeline.transcribe",return_value=data), \
         patch("magic_hour_subtitles.pipeline.align_words",side_effect=lambda _,w,**kw:w), \
         patch("magic_hour_subtitles.pipeline.VisionAnalyzer.analyze",autospec=True,side_effect=analyze_frames), \
         patch("magic_hour_subtitles.pipeline.sample_visual_intent",return_value=(VisualDensity.MEDIUM,VisualCharacter.SOFT)), \
         patch("magic_hour_subtitles.pipeline.compose",side_effect=lambda **kw:captured.update(kw)), \
         patch("magic_hour_subtitles.pipeline.build_transcript_classifier") as transcript, \
         patch("magic_hour_subtitles.pipeline.classify_video_visual") as visual:
        if auto:
            from magic_hour_subtitles._1_understanding.content_classification import GenrePrediction,VideoGenre
            prediction=GenrePrediction(VideoGenre.PODCAST,.95)
            transcript.return_value.classify.return_value=prediction
            visual.return_value=prediction
        run_pipeline(config,video_info=video,diagnostics_callback=diagnostic.append)
    return diagnostic[0],captured


@pytest.mark.parametrize("category,text,planner",[
    # Short podcasts use the standard occupancy-aware podcast planner.
    (ContentCategory.PODCAST_INTERVIEW,"I remember my memory and feeling with family", "podcast-short-form"),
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
        assert on.creative_diagnostics["compiler_used"] is True
        assert on.creative_diagnostics["planner_type"] != "podcast-short-editorial"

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
    assert d.caption_style_preset is None
    assert d.creative_plan.template_id is None
    assert d.creative_plan.template_revision is None
    assert d.resolved_layout.position=="bottom-center-safe"


def test_rollback_style_resolution_is_unchanged():
    base,_=resolve_visual_config(VideoInfo(1280,720,30,5),StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),LayoutConfig())
    assert resolve_creative_style(base,None)==(base,None)


def test_optional_visual_dependencies_do_not_block_creative_fallback():
    with patch.dict("sys.modules", {"cv2": None}):
        assert sample_visual_intent("unavailable.mp4", 10) == (
            VisualDensity.MEDIUM, VisualCharacter.NEUTRAL)


@pytest.mark.parametrize("template", ["sara", "redline_kinetic"])
def test_resolved_template_blocks_late_creative_and_palette_replacement(tmp_path, template):
    with patch("magic_hour_subtitles.pipeline.select_creative_style", side_effect=AssertionError("late style replacement")), \
         patch("magic_hour_subtitles._3_creative.palette.subject_palette.run_subject_palette", side_effect=AssertionError("late palette replacement")):
        diagnostics, captured = run_real_components(
            tmp_path, ContentCategory.PODCAST_INTERVIEW, "Today we discuss the process and the report",
            auto=True, template=template, ai_palette=True)
    from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
    from magic_hour_subtitles._3_creative.style.template_adaptation import apply_template_execution_settings
    spec = resolve_production_template(explicit_template=template).template
    assert diagnostics.caption_style_preset == spec.template_id
    assert diagnostics.resolved_style.caption_style_preset_source == spec.template_id
    assert diagnostics.creative_diagnostics["template_selection"]["template_id"] == spec.template_id
    from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
    base, _ = resolve_visual_config(diagnostics.video_info, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    expected = apply_caption_style_preset(base, spec.preset)
    expected, _ = apply_template_execution_settings(expected, LayoutConfig(), spec, diagnostics.video_info)
    assert diagnostics.resolved_style.font_pair == expected.font_pair
    assert diagnostics.resolved_style.editorial_scale == expected.editorial_scale
    assert diagnostics.resolved_style.highlight_color == expected.highlight_color
    assert diagnostics.resolved_style.caption_enter_duration_ms == expected.caption_enter_duration_ms
    assert diagnostics.resolved_style.uppercase == expected.uppercase
    assert captured["states"]
    renderer = SubtitleRenderer(diagnostics.video_info, diagnostics.resolved_style)
    assert any(renderer.render(state).getbbox() for state in captured["states"])


def test_manual_template_remains_authoritative_with_content_classification(tmp_path):
    text = "Today we discuss the process and the report"
    classified, rendered_classified = run_real_components(tmp_path, ContentCategory.PODCAST_INTERVIEW,
                                                        text, auto=True, template="sara")
    manual, rendered_manual = run_real_components(tmp_path, ContentCategory.PODCAST_INTERVIEW, text,
                                                template="sara")
    assert classified.resolved_style == manual.resolved_style
    assert classified.creative_plan.template_id == manual.creative_plan.template_id == "sara"
    assert classified.creative_plan.template_revision == manual.creative_plan.template_revision == 5
    assert rendered_classified["states"] == rendered_manual["states"]


def test_unknown_template_runs_safe_fallback_through_existing_renderer(tmp_path):
    diagnostics, captured = run_real_components(tmp_path, ContentCategory.PRODUCT_TECH,
        "The display has incredible performance", template="invalid-template")
    assert diagnostics.caption_style_preset == "normal-subtitle"
    selection = diagnostics.creative_diagnostics["template_selection"]
    assert selection["fallback"] and selection["source"] == "fallback"
    assert captured["states"]
    assert diagnostics.resolved_style.editorial_word_limit == 0


def test_contextual_planning_cannot_override_template(tmp_path):
    original = run_pipeline
    def contextual_requested(config, **kwargs):
        return original(replace(config, ai_creative=True), **kwargs)
    with patch(__name__ + ".run_pipeline", side_effect=contextual_requested), \
         patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.run_contextual_planning",
               side_effect=AssertionError("contextual replacement")):
        diagnostics, _ = run_real_components(tmp_path, ContentCategory.PRODUCT_TECH,
            "The display has incredible performance", template="redline_kinetic")
    assert diagnostics.caption_style_preset == "redline_kinetic"


@pytest.mark.parametrize("template", ["sara", "redline_kinetic"])
def test_saved_manual_plan_reproduces_initial_execution_without_inference(tmp_path, template):
    from magic_hour_subtitles._3_creative.creative_plan_io import load_creative_plan, save_creative_plan
    from magic_hour_subtitles._3_creative.creative_plan_replay import render_from_creative_plan
    diagnostics, initial = run_real_components(tmp_path, ContentCategory.PODCAST_INTERVIEW,
        "Today we discuss the process and the report", template=template, bright=True)
    artifact = Path(diagnostics.creative_diagnostics["execution_plan_path"])
    loaded = load_creative_plan(artifact)
    from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
    spec = resolve_production_template(explicit_template=template).template
    assert loaded.template_id == spec.template_id and loaded.template_revision == spec.version
    assert loaded.execution_safety["local_readability"]
    if spec.text_blend_mode == "difference":
        # White source glyphs already invert bright pixels; the normal-light
        # caption contrast ladder must not author backing over this treatment.
        assert loaded.execution_safety["contrast_adaptations"] == []
    else:
        assert loaded.execution_safety["contrast_adaptations"]
    assert loaded.execution_style.text_blend_mode == spec.text_blend_mode
    assert loaded.execution_safety["cut_tail_trimming"]["cut_timestamps"] == [2.5]
    assert loaded.execution_style.highlight_color == diagnostics.resolved_style.highlight_color
    replay_path = tmp_path / "replay.mp4"
    config = PipelineConfig(tmp_path / "source.mp4", replay_path, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
                            LayoutConfig(), creative_plan=artifact)
    with patch("magic_hour_subtitles.pipeline.transcribe", side_effect=AssertionError("ASR during replay")), \
         patch("magic_hour_subtitles.pipeline.align_words", side_effect=AssertionError("alignment during replay")), \
         patch("magic_hour_subtitles.pipeline.VisionAnalyzer.analyze", side_effect=AssertionError("vision during replay")), \
         patch("magic_hour_subtitles._3_creative.palette.subject_palette.run_subject_palette", side_effect=AssertionError("palette inference")), \
         patch("magic_hour_subtitles._3_creative.planning.caption_treatment_director.CaptionTreatmentDirector.plan_video",
               side_effect=AssertionError("creative inference")), \
         patch("magic_hour_subtitles._3_creative.creative_plan_replay.compose") as compositor:
        run_pipeline(config, video_info=diagnostics.video_info)
    replay = compositor.call_args.kwargs
    assert replay["states"] == initial["states"]
    assert replay["style"] == initial["style"]
    renderer = SubtitleRenderer(diagnostics.video_info, loaded.execution_style)
    assert [renderer.render(state).tobytes() for state in replay["states"]] == [
        renderer.render(state).tobytes() for state in initial["states"]]
    saved_again = tmp_path / "roundtrip.json"
    save_creative_plan(loaded, saved_again)
    assert artifact.read_bytes() == saved_again.read_bytes()
    other_source = tmp_path / "other.mp4"
    other_source.write_bytes(b"different source with the same duration")
    with pytest.raises(ValueError, match="content mismatch"):
        render_from_creative_plan(loaded, other_source, replay_path, video_info=diagnostics.video_info)


def test_finalized_plan_is_detached_and_rejects_reinterpretation(tmp_path):
    from magic_hour_subtitles._3_creative.creative_plan import validate_creative_plan
    from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan
    from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
    from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import finalize_creative_plan
    diagnostics, initial = run_real_components(tmp_path, ContentCategory.PRODUCT_TECH,
        "The display has incredible performance", template="sara")
    final = diagnostics.creative_plan
    copy = final.approved_states
    copy[0].rendered_words[0].x += 999
    final.execution_style.highlight_color = "#FF0000"
    final.execution_safety.clear()
    assert final.approved_states == tuple(initial["states"])
    assert final.execution_style.highlight_color == diagnostics.resolved_style.highlight_color
    assert validate_creative_plan(final) == []
    with pytest.raises(ValueError, match="overrides"):
        build_states_from_creative_plan(final, diagnostics.video_info, base_style=StyleConfig())
    with pytest.raises(ValueError, match="already finalized"):
        finalize_creative_plan(final, states=[], plans=[], style=diagnostics.resolved_style,
            layout=diagnostics.resolved_layout, video_info=diagnostics.video_info,
            source_video=tmp_path / "source.mp4")
    bad = replace(final, template_id="redline_kinetic")
    with pytest.raises(ValueError, match="identity"):
        save_creative_plan(bad, tmp_path / "bad.json")


def test_no_speech_still_finalizes_an_empty_execution_plan(tmp_path):
    diagnostics, captured = run_real_components(tmp_path, ContentCategory.OTHER,
                                                "", template="sara")
    assert diagnostics.creative_plan.approved_states == ()
    assert captured["states"] == []
    assert diagnostics.creative_plan.source_sha256
