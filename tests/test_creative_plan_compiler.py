"""Tests for Phase 2E Stage 2: Deterministic CreativePlan Compiler & Equivalence.

Validates:
1. Compiler determinism (same inputs -> identical plan and plan_id)
2. Speech timing preservation (canonical words, starts, ends strictly identical)
3. Treatment equivalence (intent, role, effect, animation)
4. Typography equivalence (primary, highlight, numeric font paths)
5. Glow equivalence (resolved glow debt matching bible.glow_family)
6. Placement equivalence (preserves placement anchor and coordinates)
7. Motion equivalence (Stage 3 + Stage 4 durations, multipliers, transitions)
8. No double motion (single modulation invariant)
9. Degradation truthfulness (intentional non-use is not degraded; fallback is degraded)
10. Provenance truthfulness (category, engine, prosody, profile confidence)
11. Contract validation (passes validate_creative_plan)
12. Deterministic serialization representation (clean to_dict, valid json)
13. Equivalence comparator functionality and reporting
"""
from __future__ import annotations

import json
from dataclasses import replace
import pytest

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    ContentCategory,
    LayoutConfig,
    Placement,
    PlacementPlan,
    SemanticFontRole,
    StyleConfig,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._3_creative.creative_plan import (
    CREATIVE_PLAN_SCHEMA_VERSION,
    CreativePlan,
    validate_creative_plan,
)
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import (
    MotionSequencePlan,
    MotionTransition,
    plan_motion_sequence,
    resolve_motion_sequence_plan,
)
from magic_hour_subtitles._3_creative.motion.motion_style_plan import (
    MotionProvenance,
    MotionStylePlan,
    resolve_motion_style_plan,
)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.caption_treatment_director import (
    AnimationProfileId,
    CaptionComposition,
    CaptionIntent,
    CaptionTreatmentDirector,
    CaptionTreatmentPlan,
    ColorRole,
    EffectProfileId,
    TypographyRole,
    VideoStyleBible,
)
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (
    EquivalenceLevel,
    EquivalenceReport,
    compare_creative_plan_to_runtime,
    compile_creative_plan,
)
from magic_hour_subtitles._3_creative.style.visual_style_plan import (
    BackingSpecification,
    ColorPalette,
    ContrastPolicy,
    EdgeTreatmentSpecification,
    EmphasisAppearancePolicy,
    ShadowSpecification,
    VisualStylePlan,
    VisualStyleProvenance,
)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY


def _create_sample_captions() -> list[CaptionPlan]:
    words1 = [Word("The", 0.0, 0.2), Word("GeForce", 0.2, 0.6), Word("RTX", 0.6, 1.0), Word("4090", 1.0, 1.4)]
    words2 = [Word("delivers", 1.5, 1.9), Word("exceptional", 1.9, 2.4), Word("performance", 2.4, 3.0)]
    words3 = [Word("for", 3.2, 3.4), Word("every", 3.4, 3.7), Word("creator", 3.7, 4.2)]
    cap1 = Caption(words=words1)
    cap2 = Caption(words=words2)
    cap3 = Caption(words=words3)
    plans = analyze_captions([cap1, cap2, cap3])
    # Set prominence spans
    plans[0] = replace(plans[0], primary_span=(2,), keyword_spans=((1,), (3,)))
    plans[1] = replace(plans[1], primary_span=(1,), keyword_spans=((2,),))
    plans[2] = replace(plans[2], primary_span=(2,), keyword_spans=((1,),))
    return plans


def _sample_video_info() -> VideoInfo:
    return VideoInfo(width=720, height=1280, duration=4.5, fps=30.0)


def _sample_visual_style() -> VisualStylePlan:
    return VisualStylePlan(
        schema_version="visual-style-plan.v1",
        palette=ColorPalette(primary="#FFFFFF", accent="#00E5FF", glow_rgb=(0, 229, 255)),
        shadow=ShadowSpecification(offset_x=0, offset_y=2, blur_radius=4.0, color_rgba=(0, 0, 0, 180)),
        edge=EdgeTreatmentSpecification(treatment="stroke", width_px=2, color_rgba=(0, 0, 0, 255)),
        backing=BackingSpecification(white_glow_enabled=True, white_glow_alpha=55, white_glow_highlight_alpha=85),
        emphasis=EmphasisAppearancePolicy(),
        contrast_policy=ContrastPolicy(),
        provenance=VisualStyleProvenance(source="category_policy"),
    )


def test_compiler_determinism():
    """Verify that compiling the same inputs twice yields identical plans and IDs."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()
    style = StyleConfig()

    plan_a = compile_creative_plan(
        plans, v_info, style=style, category=ContentCategory.PRODUCT_TECH, video_name="asus.mp4"
    )
    plan_b = compile_creative_plan(
        plans, v_info, style=style, category=ContentCategory.PRODUCT_TECH, video_name="asus.mp4"
    )

    assert plan_a.plan_id == plan_b.plan_id
    assert plan_a.schema_version == CREATIVE_PLAN_SCHEMA_VERSION
    assert len(plan_a.captions) == len(plan_b.captions)
    for c_a, c_b in zip(plan_a.captions, plan_b.captions):
        assert c_a.caption_id == c_b.caption_id
        assert c_a.words == c_b.words
        assert c_a.word_starts == c_b.word_starts
        assert c_a.word_ends == c_b.word_ends
    assert plan_a.to_dict() == plan_b.to_dict()


def test_speech_timing_preservation():
    """Verify compiler strictly preserves Layer 2 canonical speech timing without modification."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()

    compiled = compile_creative_plan(
        plans, v_info, category=ContentCategory.PRODUCT_TECH, video_name="speech_truth.mp4"
    )

    for i, plan in enumerate(plans):
        c = compiled.captions[i]
        assert c.start == plan.caption.start
        assert c.end == plan.caption.end
        assert c.words == tuple(w.text for w in plan.caption.words)
        assert c.word_starts == tuple(w.start for w in plan.caption.words)
        assert c.word_ends == tuple(w.end for w in plan.caption.words)
        assert c.primary_span == tuple(plan.primary_span)
        assert c.keyword_spans == tuple(tuple(s) for s in plan.keyword_spans)


def test_treatment_equivalence():
    """Verify compiler produces treatment decisions equivalent to CaptionTreatmentDirector."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()
    all_words = [w for p in plans for w in p.caption.words]

    director = CaptionTreatmentDirector()
    bible = director.plan_video(all_words, ContentCategory.PRODUCT_TECH)
    treatments = director.plan_captions(plans, bible)

    compiled = compile_creative_plan(
        plans,
        v_info,
        category=ContentCategory.PRODUCT_TECH,
        bible=bible,
        treatment_plans=treatments,
    )

    for i, tr in enumerate(treatments):
        c_tr = compiled.captions[i].treatment
        assert c_tr is not None
        assert c_tr.intent == tr.intent
        assert c_tr.emphasis_role == tr.emphasis_role
        assert c_tr.animation_profile == tr.animation_profile
        assert c_tr.effect_profile == tr.effect_profile


def test_typography_and_numeric_font_debt_resolution():
    """Verify compiler canonicalizes numeric font and typography roles from bible."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()
    style = StyleConfig()

    director = CaptionTreatmentDirector()
    bible = director.plan_video([w for p in plans for w in p.caption.words], ContentCategory.PRODUCT_TECH)
    assert bible.numeric_font == "rajdhani_bold"

    compiled = compile_creative_plan(
        plans,
        v_info,
        style=style,
        category=ContentCategory.PRODUCT_TECH,
        bible=bible,
    )

    typo = compiled.typography
    assert typo is not None
    assert typo.numeric_font_key == "rajdhani_bold"
    assert typo.numeric_font_path == str(FONT_REGISTRY["rajdhani_bold"].path)
    assert typo.role_font_map.get("numeric") == "rajdhani_bold"
    assert typo.primary_font_key == "inter_medium"
    assert typo.highlight_font_key == "rajdhani_bold"


def test_glow_debt_resolution():
    """Verify compiler resolves bible.glow_family into visual style backing and palette."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()
    v_style = _sample_visual_style()

    # Test crisp_tech_glow
    bible_tech = VideoStyleBible(
        category=ContentCategory.PRODUCT_TECH,
        primary_font_pairing="tech_specification",
        secondary_accent_font=None,
        numeric_font="rajdhani_bold",
        impact_font=None,
        base_palette="crisp_tech",
        glow_family="crisp_tech_glow",
        default_motion_family="tech_spec",
        allowed_compositions=(CaptionComposition.INLINE,),
    )
    compiled_tech = compile_creative_plan(
        plans, v_info, visual_style=v_style, bible=bible_tech
    )
    assert compiled_tech.visual_style.backing.white_glow_color == (0, 229, 255)
    assert compiled_tech.visual_style.backing.white_glow_alpha == 55
    assert compiled_tech.visual_style.backing.white_glow_highlight_alpha == 85
    assert compiled_tech.visual_style.palette.accent == "#4DF4FF"

    # Test warm_white
    bible_warm = replace(bible_tech, glow_family="warm_white")
    compiled_warm = compile_creative_plan(
        plans, v_info, visual_style=v_style, bible=bible_warm
    )
    assert compiled_warm.visual_style.backing.white_glow_color == (255, 246, 230)
    assert compiled_warm.visual_style.backing.white_glow_alpha == 55
    assert compiled_warm.visual_style.backing.white_glow_highlight_alpha == 80
    assert compiled_warm.visual_style.palette.accent == "#FFF7EB"


def test_placement_equivalence():
    """Verify compiler accurately attaches legacy and spatiotemporal placement plans."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()

    placements = [
        PlacementPlan(plans[0], Placement("bottom-center-safe", 60, 1000, 600, 100)),
        PlacementPlan(plans[1], Placement("bottom-center-safe", 60, 1000, 600, 100)),
        PlacementPlan(plans[2], Placement("middle-center-safe", 60, 600, 600, 100)),
    ]

    compiled = compile_creative_plan(
        plans,
        v_info,
        placement_plans=placements,
        placement_engine="spatiotemporal",
    )

    assert compiled.provenance.placement_engine == "spatiotemporal"
    for i in range(3):
        assert compiled.captions[i].placement is not None
        assert compiled.captions[i].placement.placement.name == placements[i].placement.name
        assert compiled.captions[i].placement.placement.y == placements[i].placement.y


def test_motion_and_sequence_equivalence():
    """Verify compiler matches Stage 3 motion and Stage 4 sequence modulation without double modulation."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()
    style = StyleConfig()

    director = CaptionTreatmentDirector()
    bible = director.plan_video([w for p in plans for w in p.caption.words], ContentCategory.PRODUCT_TECH)
    treatments = director.plan_captions(plans, bible)
    plans_with_treatments = [replace(plans[i], treatment_plan=treatments[i]) for i in range(len(plans))]

    seq_plan = resolve_motion_sequence_plan(
        plans_with_treatments, style, is_creative_engine=True
    )

    compiled = compile_creative_plan(
        plans,
        v_info,
        style=style,
        category=ContentCategory.PRODUCT_TECH,
        bible=bible,
        treatment_plans=treatments,
        sequence_plan=seq_plan,
    )

    assert compiled.sequence_plan is not None
    assert len(compiled.sequence_plan.plans) == len(seq_plan.plans)
    assert len(compiled.sequence_plan.transitions) == len(seq_plan.transitions)

    for i in range(len(plans)):
        c_motion = compiled.captions[i].motion
        expected_motion = seq_plan.plans[i]
        assert c_motion.caption_enter_duration_ms == expected_motion.caption_enter_duration_ms
        assert c_motion.word_reveal_duration_ms == expected_motion.word_reveal_duration_ms
        assert c_motion.provenance.sequence_enter_multiplier == expected_motion.provenance.sequence_enter_multiplier
        assert compiled.captions[i].transition.transition_kind == seq_plan.transitions[i].transition_kind


def test_degradation_truthfulness():
    """Verify intentional choices are not marked degraded, while genuine fallbacks are."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()

    # 1. Normal mode is intentional, not degraded
    compiled_normal = compile_creative_plan(
        plans, v_info, is_normal_mode=True, video_name="normal.mp4"
    )
    assert not compiled_normal.degradation.is_degraded
    assert len(compiled_normal.degradation.subsystems) == 0

    # 2. Genuine fallback in placement is recorded as degraded
    degraded_placement = PlacementPlan(
        plans[0],
        Placement("bottom-center-safe", 60, 1000, 600, 100),
        degraded=True,
        fallback_reason="candidate_forbidden_escape",
    )
    compiled_deg = compile_creative_plan(
        plans, v_info, placement_plans=[degraded_placement, None, None]
    )
    assert compiled_deg.degradation.is_degraded
    assert any(s.subsystem == "placement" and s.degraded for s in compiled_deg.degradation.subsystems)


def test_provenance_truthfulness():
    """Verify provenance accurately records category, prosody, and diagnostic fields."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()

    compiled = compile_creative_plan(
        plans,
        v_info,
        category=ContentCategory.TALKING_HEAD,
        prosody_active=True,
        placement_engine="spatiotemporal",
        diagnostics={"test_flag": 42},
    )

    prov = compiled.provenance
    assert prov.schema_version == CREATIVE_PLAN_SCHEMA_VERSION
    assert prov.content_category == ContentCategory.TALKING_HEAD.value
    assert prov.prosody_active is True
    assert prov.placement_engine == "spatiotemporal"
    assert prov.diagnostics.get("test_flag") == 42


def test_contract_validation():
    """Verify compiled plans pass validate_creative_plan."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()

    compiled = compile_creative_plan(plans, v_info, category=ContentCategory.PRODUCT_TECH)
    errors = validate_creative_plan(compiled)
    assert errors == []


def test_deterministic_serialization():
    """Verify to_dict produces valid JSON with no unhandled Enums or Paths."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()

    compiled = compile_creative_plan(plans, v_info, category=ContentCategory.PRODUCT_TECH)
    dict_data = compiled.to_dict()

    json_str = json.dumps(dict_data)
    assert isinstance(json_str, str)
    reloaded = json.loads(json_str)
    assert reloaded["schema_version"] == CREATIVE_PLAN_SCHEMA_VERSION
    assert len(reloaded["captions"]) == 3
    assert reloaded["captions"][0]["words"] == ["The", "GeForce", "RTX", "4090"]


def test_equivalence_comparator():
    """Verify compare_creative_plan_to_runtime correctly detects equality and mismatches."""
    plans = _create_sample_captions()
    v_info = _sample_video_info()
    style = StyleConfig()

    director = CaptionTreatmentDirector()
    bible = director.plan_video([w for p in plans for w in p.caption.words], ContentCategory.PRODUCT_TECH)
    treatments = director.plan_captions(plans, bible)
    plans_with_treatments = [replace(plans[i], treatment_plan=treatments[i]) for i in range(len(plans))]
    seq_plan = resolve_motion_sequence_plan(plans_with_treatments, style, is_creative_engine=True)

    compiled = compile_creative_plan(
        plans,
        v_info,
        style=style,
        category=ContentCategory.PRODUCT_TECH,
        bible=bible,
        treatment_plans=treatments,
        sequence_plan=seq_plan,
    )

    # 1. Exact match comparison
    report = compare_creative_plan_to_runtime(
        compiled,
        plans,
        style,
        runtime_treatments=treatments,
        runtime_motion_plans=seq_plan.plans,
        runtime_sequence_plan=seq_plan,
        runtime_bible=bible,
    )
    assert report.is_equivalent
    assert report.level == EquivalenceLevel.EXACT
    assert len(report.mismatches) == 0

    # 2. Timing mismatch detection
    altered_plans = list(plans)
    altered_cap = Caption(words=[Word("The", 0.1, 0.3), *plans[0].caption.words[1:]])
    altered_plans[0] = replace(plans[0], caption=altered_cap)

    mismatch_report = compare_creative_plan_to_runtime(
        compiled,
        altered_plans,
        style,
        runtime_treatments=treatments,
        runtime_motion_plans=seq_plan.plans,
        runtime_sequence_plan=seq_plan,
        runtime_bible=bible,
    )
    assert not mismatch_report.is_equivalent
    assert mismatch_report.level == EquivalenceLevel.REGRESSION
    assert any(m.category == "timing" for m in mismatch_report.mismatches)
