"""Tests for Phase 2E Stage 1: Canonical CreativePlan Contract & Ownership Freeze.

Validates immutability, deterministic construction, stable deterministic caption identity,
ordering, speech preservation, existing contract composition, validation logic,
and serialization readiness.
"""
from dataclasses import FrozenInstanceError, replace
import pytest

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    LayoutConfig,
    Placement,
    PlacementPlan,
    SemanticFontRole,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.core.contracts import ContentCategory
from magic_hour_subtitles._2_speech.canonical_speech import CanonicalSpeechPlan
from magic_hour_subtitles._3_creative.creative_plan import (
    CREATIVE_PLAN_SCHEMA_VERSION,
    CreativeCaption,
    CreativePlan,
    CreativePlanDegradation,
    CreativePlanProvenance,
    CreativeTypographyPlan,
    SubsystemDegradation,
    deterministic_caption_id,
    deterministic_plan_id,
    validate_creative_plan,
)
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import MotionTransition
from magic_hour_subtitles._3_creative.motion.motion_style_plan import MotionStylePlan, resolve_motion_style_plan
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.caption_treatment_director import (
    AnimationProfileId,
    CaptionIntent,
    CaptionTreatmentPlan,
    ColorRole,
    EffectProfileId,
    TypographyRole,
    VideoStyleBible,
)
from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition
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
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _sample_caption_plans():
    words1 = [Word("Technology", 0.0, 0.4), Word("advances", 0.4, 0.8), Word("rapidly", 0.8, 1.2)]
    words2 = [Word("every", 1.25, 1.5), Word("single", 1.5, 1.8), Word("day", 1.8, 2.2)]
    cap1 = Caption(words=words1)
    cap2 = Caption(words=words2)
    return analyze_captions([cap1, cap2])


def _sample_creative_caption(index: int, start: float, end: float, words: list[str]) -> CreativeCaption:
    dur = (end - start) / len(words)
    w_starts = tuple(start + i * dur for i in range(len(words)))
    w_ends = tuple(start + (i + 1) * dur for i in range(len(words)))
    return CreativeCaption(
        caption_index=index,
        caption_id=deterministic_caption_id(index, start, end),
        start=start,
        end=end,
        words=tuple(words),
        word_starts=w_starts,
        word_ends=w_ends,
        primary_span=(0,),
        keyword_spans=((1,),),
        prominence_reasons=("lexical_hero",),
        word_roles=("base", "editorial", "base"),
    )


def _sample_creative_plan() -> CreativePlan:
    c1 = _sample_creative_caption(0, 0.0, 1.2, ["Technology", "advances", "rapidly"])
    c2 = _sample_creative_caption(1, 1.25, 2.2, ["every", "single", "day"])
    return CreativePlan(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        plan_id=deterministic_plan_id("sample_tech_video.mp4", 2, 2.2),
        video_id="sample_tech_video.mp4",
        video_duration=2.2,
        captions=(c1, c2),
        provenance=CreativePlanProvenance(
            content_category=ContentCategory.PRODUCT_TECH.value,
            placement_engine="legacy",
        ),
    )


def test_creative_plan_and_subcontracts_are_frozen():
    """Verify that CreativePlan and all associated sub-contracts are strictly immutable."""
    plan = _sample_creative_plan()
    c = plan.captions[0]

    with pytest.raises(FrozenInstanceError):
        object.__setattr__(plan, "video_id", "mutated") if False else setattr(plan, "video_id", "mutated")

    with pytest.raises(FrozenInstanceError):
        setattr(c, "start", 9.99)

    with pytest.raises(FrozenInstanceError):
        setattr(plan.provenance, "content_category", "mutated")


def test_deterministic_construction_and_equality():
    """Verify two CreativePlans constructed with identical parameters compare equal."""
    p1 = _sample_creative_plan()
    p2 = _sample_creative_plan()

    assert p1 == p2
    assert p1.plan_id == p2.plan_id
    assert p1.to_dict() == p2.to_dict()


def test_stable_deterministic_caption_identity():
    """Verify deterministic caption IDs are repeatable and contain index and timing."""
    id1 = deterministic_caption_id(0, 0.1234, 1.5678)
    id2 = deterministic_caption_id(0, 0.1234, 1.5678)
    assert id1 == id2
    assert id1 == "cap_0000_0000123_0001568"

    # Different time window produces distinct ID
    id3 = deterministic_caption_id(0, 0.1240, 1.5678)
    assert id1 != id3


def test_speech_timing_truth_preservation():
    """Verify building CreativeCaption does not mutate or alter canonical speech timestamps."""
    plans = _sample_caption_plans()
    cap1 = plans[0].caption

    # Canonical speech timing
    orig_start = cap1.words[0].start
    orig_end = cap1.words[-1].end

    creative_cap = CreativeCaption(
        caption_index=0,
        caption_id=deterministic_caption_id(0, cap1.start, cap1.end),
        start=cap1.start,
        end=cap1.end,
        words=tuple(w.text for w in cap1.words),
        word_starts=tuple(w.start for w in cap1.words),
        word_ends=tuple(w.end for w in cap1.words),
    )

    assert creative_cap.start == orig_start
    assert creative_cap.end == orig_end
    assert cap1.words[0].start == orig_start
    assert cap1.words[-1].end == orig_end


def test_existing_contract_composition():
    """Verify CreativePlan correctly composes VisualStylePlan, Treatment, Placement, and Motion."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    plans = _sample_caption_plans()

    # Composed contracts
    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
    )
    motion = resolve_motion_style_plan(plans[0], style, is_creative_engine=True)
    placement_rect = Placement("bottom-center-safe", 60, 1000, 600, 120)
    placement_plan = PlacementPlan(plans[0], placement_rect)

    creative_cap = CreativeCaption(
        caption_index=0,
        caption_id=deterministic_caption_id(0, 0.0, 1.2),
        start=0.0,
        end=1.2,
        words=("Technology", "advances", "rapidly"),
        word_starts=(0.0, 0.4, 0.8),
        word_ends=(0.4, 0.8, 1.2),
        treatment=treatment,
        placement=placement_plan,
        motion=motion,
    )

    visual_style = VisualStylePlan(
        schema_version="visual-style-plan.v1",
        palette=ColorPalette("#FFFFFF", "#4DF4FF"),
        shadow=ShadowSpecification(0, 4, 8.0, (0, 0, 0, 200)),
        edge=EdgeTreatmentSpecification(),
        backing=BackingSpecification(),
        emphasis=EmphasisAppearancePolicy(),
        contrast_policy=ContrastPolicy(),
        provenance=VisualStyleProvenance("dynamic_style_default"),
    )

    plan = CreativePlan(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        plan_id="plan_sample_composite",
        video_id="sample.mp4",
        video_duration=5.0,
        captions=(creative_cap,),
        visual_style=visual_style,
    )

    assert plan.captions[0].treatment is treatment
    assert plan.captions[0].motion is motion
    assert plan.captions[0].placement is placement_plan
    assert plan.visual_style is visual_style

    # Validate clean integrity
    errors = validate_creative_plan(plan)
    assert errors == []


def test_validation_detects_contract_violations():
    """Verify validate_creative_plan detects out-of-order captions, negative motion, and illegal anchors."""
    # 1. Test unsupported schema version
    p_bad_schema = replace(_sample_creative_plan(), schema_version="unsupported.v99")
    errors = validate_creative_plan(p_bad_schema)
    assert any("Unsupported schema_version" in e for e in errors)

    # 2. Test empty captions
    p_empty = replace(_sample_creative_plan(), captions=())
    errors = validate_creative_plan(p_empty)
    assert any("empty captions" in e for e in errors)

    # 3. Test out-of-order captions
    c1 = _sample_creative_caption(0, 1.5, 2.5, ["Second", "phrase"])
    c2 = _sample_creative_caption(1, 0.0, 1.0, ["First", "phrase"])
    p_out_of_order = replace(_sample_creative_plan(), captions=(c1, c2))
    errors = validate_creative_plan(p_out_of_order)
    assert any("out of order" in e for e in errors)

    # 4. Test duplicate caption IDs
    c_dup = replace(c1, caption_id="duplicate_id")
    c_dup2 = replace(c2, caption_id="duplicate_id", caption_index=1, start=3.0, end=4.0)
    p_dup = replace(_sample_creative_plan(), captions=(c_dup, c_dup2))
    errors = validate_creative_plan(p_dup)
    assert any("Duplicate caption_id" in e for e in errors)

    # 5. Test illegal upper anchor
    top_placement = PlacementPlan(
        _sample_caption_plans()[0],
        Placement("top-center", 0, 0, 100, 50),
    )
    c_top = replace(_sample_creative_caption(0, 0.0, 1.0, ["Word"]), placement=top_placement)
    p_top = replace(_sample_creative_plan(), captions=(c_top,))
    errors = validate_creative_plan(p_top)
    assert any("illegal upper/top anchor" in e for e in errors)


def test_serialization_readiness():
    """Verify to_dict produces a valid recursive, JSON-native dictionary structure."""
    plan = _sample_creative_plan()
    data = plan.to_dict()

    assert isinstance(data, dict)
    assert data["schema_version"] == CREATIVE_PLAN_SCHEMA_VERSION
    assert len(data["captions"]) == 2
    assert data["captions"][0]["caption_id"].startswith("cap_")
    # The canonical serializer emits lists (not tuples): JSON has no tuple type.
    assert isinstance(data["captions"][0]["words"], list)
