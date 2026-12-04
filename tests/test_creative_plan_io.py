"""Tests for Phase 2E Stage 4: CreativePlan Serialization, Portable Assets & Deterministic Replay.

Validates:
1.  creative_plan_to_dict() produces canonical, JSON-native, deterministic output
2.  creative_plan_from_dict() restores all typed contracts (isinstance assertions)
3.  Round-trip invariant: save → load plan_a ≡ plan_b for all execution-affecting fields
4.  Deterministic serialization: same plan written twice → same canonical bytes
5.  Font portability: serialized artifact uses FONT_REGISTRY keys, not local paths
6.  PlacementPlan boundary: CaptionPlan runtime object is NOT serialized
7.  motion_factors exclusion: runtime prosody object not persisted
8.  Schema version gate: unknown/future schema fails clearly before field access
9.  Fingerprint correctness: verified on load, mismatch raises CreativePlanFingerprintError
10. Missing asset behavior: raises MissingCreativePlanAssetError with clear message
11. validate_creative_plan() gates the replay path
12. resolve_creative_plan_assets() validates all required fonts present
13. JSON output is valid UTF-8 and parseable
14. Nested contract types are correctly restored (not raw dicts)
15. None-valued optional fields round-trip correctly
"""
from __future__ import annotations


def test_execution_numpy_boolean_round_trip():
    import numpy as np
    from magic_hour_subtitles._3_creative.creative_plan_io import _execution_encode, _execution_decode
    for value in (np.bool_(True), np.bool_(False)):
        encoded = _execution_encode(value)
        assert type(encoded) is bool
        assert _execution_decode(encoded) is bool(value)


def test_plans_sealed_with_the_old_text_luma_field_still_replay():
    import numpy as np
    import pytest
    from magic_hour_subtitles._3_creative.creative_plan_io import (
        CreativePlanSchemaError, _execution_encode, _execution_decode)
    from magic_hour_subtitles.core.models import FrameAnalysis
    frame = FrameAnalysis(1.5, 45, 4, 2, np.zeros((2, 4), np.uint8), None, None)
    sealed = _execution_encode(frame)
    sealed["fields"].pop("text_blocks"), sealed["fields"].pop("lit_box")
    sealed["fields"]["text_gray_map"] = None  # as every plan saved before it was dropped
    replay = _execution_decode(sealed)
    assert replay.timestamp == 1.5 and replay.text_blocks is None and replay.lit_box is None
    sealed["fields"]["text_gray_map"] = _execution_encode(np.zeros((2, 4), np.uint8))
    with pytest.raises(CreativePlanSchemaError):
        _execution_decode(sealed)

import json
import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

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
from magic_hour_subtitles._3_creative.creative_plan_io import (
    CreativePlanFingerprintError,
    CreativePlanSchemaError,
    MissingCreativePlanAssetError,
    _canonical_json_bytes,
    compute_plan_fingerprint,
    creative_plan_from_dict,
    creative_plan_to_dict,
    load_creative_plan,
    resolve_creative_plan_assets,
    save_creative_plan,
)
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import MotionSequencePlan, MotionTransition
from magic_hour_subtitles._3_creative.motion.motion_style_plan import MotionProvenance, MotionStylePlan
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
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan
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
from magic_hour_subtitles._4_layout.layout import resolve_visual_config


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _sample_words() -> list[Word]:
    return [Word("The", 0.0, 0.2), Word("RTX", 0.2, 0.6), Word("4090", 0.6, 1.0)]


def _sample_words2() -> list[Word]:
    return [Word("delivers", 1.1, 1.5), Word("incredible", 1.5, 2.0), Word("performance", 2.0, 2.6)]


def _sample_visual_style() -> VisualStylePlan:
    return VisualStylePlan(
        schema_version="visual-style-plan.v1",
        palette=ColorPalette(primary="#FFFFFF", accent="#4DF4FF", secondary="#FFFFFF", muted="#FFFFFF", glow_rgb=(0, 229, 255)),
        shadow=ShadowSpecification(offset_x=2, offset_y=2, blur_radius=3.5, color_rgba=(0, 0, 0, 160)),
        edge=EdgeTreatmentSpecification(treatment="optical_core_glow", core_alpha=220, core_blur_px=1.5),
        backing=BackingSpecification(white_glow_enabled=True, white_glow_alpha=55, white_glow_color=(0, 229, 255)),
        emphasis=EmphasisAppearancePolicy(),
        contrast_policy=ContrastPolicy(),
        provenance=VisualStyleProvenance(
            source="palette_registry",
            palette_id="crisp_tech",
            reasons=("category:product_tech",),
            candidate_scores={"crisp_tech": 0.85, "warm_neutral": 0.30},
        ),
    )


def _sample_treatment() -> CaptionTreatmentPlan:
    return CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(1, 2),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
        intensity=1.1,
        confidence=0.92,
        motion_factors=object(),  # Runtime object — should NOT appear in serialized artifact
    )


def _sample_motion(highlight_reveal_kind: str = "fade") -> MotionStylePlan:
    return MotionStylePlan(
        caption_enter_enabled=True,
        caption_enter_duration_ms=185.0,
        word_reveal_duration_ms=102.0,
        highlight_reveal_duration_ms=136.0,
        highlight_reveal_kind=highlight_reveal_kind,
        settle_rate=0.637,
        provenance=MotionProvenance(
            source="treatment_plan",
            animation_profile="tech_spec",
            emphasis_intent=None,
            duration_multiplier=0.85,
            prosody_applied=False,
            reasons=("treatment:tech_spec",),
            semantic_enter_multiplier=0.85,
            prosody_enter_multiplier=1.0,
            semantic_reveal_multiplier=0.85,
            prosody_reveal_multiplier=1.0,
            semantic_settle_rate=0.75,
            prosody_settle_multiplier=1.0,
            clamped_fields=(),
            sequence_applied=True,
            sequence_enter_multiplier=1.02,
            sequence_reveal_multiplier=1.0,
            sequence_settle_multiplier=1.0,
            sequence_transition_kind="continuation",
            sequence_run_length=2,
            sequence_gap_ms=100.0,
        ),
    )


def _resolve_font_key(role: str = "primary") -> str:
    """Pick a real registry key from FONT_REGISTRY for test typography."""
    for key in FONT_REGISTRY:
        cfg = FONT_REGISTRY[key]
        if not cfg.is_alias and cfg.path.is_file():
            return key
    pytest.skip("No available fonts in FONT_REGISTRY for this test environment")


def _sample_typography() -> CreativeTypographyPlan:
    primary_key = _resolve_font_key()
    highlight_key = _resolve_font_key()
    primary_cfg = FONT_REGISTRY[primary_key]
    highlight_cfg = FONT_REGISTRY[highlight_key]
    return CreativeTypographyPlan(
        pairing_key="tech_specification",
        primary_font_key=primary_key,
        primary_font_path=str(primary_cfg.path),
        highlight_font_key=highlight_key,
        highlight_font_path=str(highlight_cfg.path),
        numeric_font_key=None,
        numeric_font_path=None,
        primary_optical_scale=1.0,
        highlight_optical_scale=1.1,
        font_size=42,
        editorial_scale=1.12,
        role_font_map={"base": primary_key, "accent": highlight_key},
    )


def _sample_placement(words: list[str], word_starts: list[float], word_ends: list[float]) -> PlacementPlan:
    stub_words = [Word(t, s, e) for t, s, e in zip(words, word_starts, word_ends)]
    stub = CaptionPlan(
        caption=Caption(words=stub_words),
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle(font_color="#FFFFFF", active_color="#FFFFFF", keyword_color="#FFFFFF"),
    )
    return PlacementPlan(
        caption_plan=stub,
        placement=Placement(name="bottom_center_safe", x=60, y=1000, width=600, height=120),
        scores={"bottom_center_safe": 0.95},
        best_raw_candidate="bottom_center_safe",
        persistent_anchor="bottom_center_safe",
        degraded=False,
    )


def _sample_caption(index: int, words_list: list[Word], treatment: CaptionTreatmentPlan | None = None,
                    motion: MotionStylePlan | None = None) -> CreativeCaption:
    words_t = tuple(w.text for w in words_list)
    starts_t = tuple(w.start for w in words_list)
    ends_t = tuple(w.end for w in words_list)
    start = words_list[0].start
    end = words_list[-1].end
    placement = _sample_placement(list(words_t), list(starts_t), list(ends_t))
    return CreativeCaption(
        caption_index=index,
        caption_id=deterministic_caption_id(index, start, end),
        start=start,
        end=end,
        words=words_t,
        word_starts=starts_t,
        word_ends=ends_t,
        primary_span=(0, 1),
        keyword_spans=((2,),),
        prominence_reasons=("lexical_hero",),
        word_roles=("hero", "technical", "base"),
        treatment=treatment,
        placement=placement,
        motion=motion,
    )


def _sample_bible() -> VideoStyleBible:
    return VideoStyleBible(
        category=ContentCategory.PRODUCT_TECH,
        primary_font_pairing="tech_specification",
        secondary_accent_font="barlow_condensed_bold",
        numeric_font="rajdhani_bold",
        impact_font="anton_regular",
        base_palette="crisp_tech",
        glow_family="crisp_tech_glow",
        default_motion_family="tech_punchy",
        allowed_compositions=(CaptionComposition.INLINE, CaptionComposition.TWO_LINE_BALANCED),
        maximum_intensity=1.15,
        decorative_density=0.25,
    )


def _build_full_plan(highlight_reveal_kind: str = "fade") -> CreativePlan:
    treatment = _sample_treatment()
    motion = _sample_motion(highlight_reveal_kind)
    cap0 = _sample_caption(0, _sample_words(), treatment=treatment, motion=motion)
    cap1 = _sample_caption(1, _sample_words2(), treatment=treatment, motion=motion)

    transition0 = MotionTransition(
        caption_index=0, gap_ms=0.0, transition_kind="initial",
        is_reset=False, run_length=0, enter_multiplier=1.0,
        reveal_multiplier=1.0, settle_multiplier=1.0, reasons=("initial",),
    )
    transition1 = MotionTransition(
        caption_index=1, gap_ms=100.0, transition_kind="continuation",
        is_reset=False, run_length=1, enter_multiplier=1.02,
        reveal_multiplier=1.0, settle_multiplier=1.0, reasons=("continuation",),
    )

    seq = MotionSequencePlan(
        schema_version="motion-sequence-plan.v1",
        plans=(motion, motion),
        transitions=(transition0, transition1),
        video_caption_count=2,
        reset_count=0,
        continuation_count=1,
        cadence_count=0,
        contrast_count=0,
    )

    return CreativePlan(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        plan_id=deterministic_plan_id("rtx_review.mp4", 2, 2.6),
        video_id="rtx_review.mp4",
        video_duration=2.6,
        captions=(cap0, cap1),
        visual_style=_sample_visual_style(),
        typography=_sample_typography(),
        bible=_sample_bible(),
        sequence_plan=seq,
        degradation=CreativePlanDegradation(
            is_degraded=False,
            subsystems=(),
        ),
        provenance=CreativePlanProvenance(
            schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
            generator="magic-hour.creative-compiler.v1",
            content_category=ContentCategory.PRODUCT_TECH.value,
            content_format=None,
            profile_confidence=0.92,
            prosody_active=True,
            director_bible_family="crisp_tech_glow",
            placement_engine="legacy",
            diagnostics={"note": "stage4_test"},
        ),
    )


# ---------------------------------------------------------------------------
# 1. Canonical dict output is JSON-native (no non-serializable types)
# ---------------------------------------------------------------------------

def test_creative_plan_to_dict_is_json_native():
    """creative_plan_to_dict must produce output that json.dumps accepts without error."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    serialized = json.dumps(data, ensure_ascii=False)
    assert len(serialized) > 100
    reloaded = json.loads(serialized)
    assert reloaded["schema_version"] == CREATIVE_PLAN_SCHEMA_VERSION


def test_to_dict_delegates_to_canonical_serializer():
    """CreativePlan.to_dict() must produce the same result as creative_plan_to_dict()."""
    plan = _build_full_plan()
    assert plan.to_dict() == creative_plan_to_dict(plan)


# ---------------------------------------------------------------------------
# 2. Font portability: registry keys, not machine-local paths
# ---------------------------------------------------------------------------

def test_typography_serialized_with_registry_keys_not_paths():
    """Serialized typography must contain registry keys, NOT absolute machine-local paths."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    typo = data["typography"]

    assert "primary_font_key" in typo
    assert "highlight_font_key" in typo

    # Paths must NOT appear in the serialized typography section
    assert "primary_font_path" not in typo, "Machine-local path must not be persisted"
    assert "highlight_font_path" not in typo, "Machine-local path must not be persisted"
    assert "numeric_font_path" not in typo, "Machine-local path must not be persisted"

    # Keys must be real FONT_REGISTRY keys
    assert typo["primary_font_key"] in FONT_REGISTRY
    assert typo["highlight_font_key"] in FONT_REGISTRY


# ---------------------------------------------------------------------------
# 3. PlacementPlan: CaptionPlan runtime object NOT serialized
# ---------------------------------------------------------------------------

def test_placement_does_not_contain_caption_plan_runtime_object():
    """Serialized placement must NOT embed the Layer 2 CaptionPlan runtime structure."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    placement_d = data["captions"][0]["placement"]

    # CaptionPlan-specific nested structures should NOT appear
    assert "caption_plan" not in placement_d, "CaptionPlan runtime object must not be serialized"
    assert "tone" not in placement_d, "CaptionPlan fields must not leak into placement"
    assert "caption" not in placement_d, "Caption object must not be serialized"

    # Geometry must be present
    assert "name" in placement_d
    assert "x" in placement_d
    assert "y" in placement_d
    assert "width" in placement_d
    assert "height" in placement_d


# ---------------------------------------------------------------------------
# 4. motion_factors exclusion
# ---------------------------------------------------------------------------

def test_motion_factors_not_serialized():
    """CaptionTreatmentPlan.motion_factors (runtime object) must NOT appear in serialized output."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    treatment_d = data["captions"][0]["treatment"]
    assert "motion_factors" not in treatment_d, "Runtime motion_factors object must not be serialized"


# ---------------------------------------------------------------------------
# 5. Round-trip invariant: dict → from_dict → to_dict
# ---------------------------------------------------------------------------

def test_round_trip_dict_identity():
    """creative_plan_from_dict(creative_plan_to_dict(plan)) must produce a plan whose
    to_dict() is identical to the original to_dict(). I.e., no data loss."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    plan_b = creative_plan_from_dict(data)
    data_b = creative_plan_to_dict(plan_b)

    assert data == data_b, "Round-trip dict identity failed"


@pytest.mark.parametrize("reveal_kind", ["fade", "pop", "bounce", "typewriter"])
def test_highlight_reveal_kind_survives_creative_plan_round_trip(reveal_kind: str):
    plan = _build_full_plan(highlight_reveal_kind=reveal_kind)

    loaded = creative_plan_from_dict(creative_plan_to_dict(plan))

    assert loaded.captions[0].motion.highlight_reveal_kind == reveal_kind
    assert loaded.sequence_plan.plans[0].highlight_reveal_kind == reveal_kind


def test_missing_highlight_reveal_kind_defaults_to_fade():
    data = creative_plan_to_dict(_build_full_plan(highlight_reveal_kind="typewriter"))
    for caption in data["captions"]:
        if caption["motion"] is not None:
            caption["motion"].pop("highlight_reveal_kind")
    for motion in data["sequence_plan"]["plans"]:
        motion.pop("highlight_reveal_kind")

    loaded = creative_plan_from_dict(data)

    assert loaded.captions[0].motion.highlight_reveal_kind == "fade"
    assert loaded.sequence_plan.plans[0].highlight_reveal_kind == "fade"


# ---------------------------------------------------------------------------
# 6. Round-trip: typed contracts restored after deserialization
# ---------------------------------------------------------------------------

def test_from_dict_restores_typed_contracts():
    """After deserialization, all nested contracts must be properly typed dataclasses/enums."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    plan_b = creative_plan_from_dict(data)

    # Top-level
    assert isinstance(plan_b, CreativePlan)
    assert isinstance(plan_b.provenance, CreativePlanProvenance)
    assert isinstance(plan_b.degradation, CreativePlanDegradation)

    # Visual style
    assert isinstance(plan_b.visual_style, VisualStylePlan)
    assert isinstance(plan_b.visual_style.palette, ColorPalette)
    assert isinstance(plan_b.visual_style.shadow, ShadowSpecification)
    assert isinstance(plan_b.visual_style.edge, EdgeTreatmentSpecification)
    assert isinstance(plan_b.visual_style.backing, BackingSpecification)
    assert isinstance(plan_b.visual_style.provenance, VisualStyleProvenance)
    assert isinstance(plan_b.visual_style.emphasis, EmphasisAppearancePolicy)
    assert isinstance(plan_b.visual_style.contrast_policy, ContrastPolicy)

    # Typography
    assert isinstance(plan_b.typography, CreativeTypographyPlan)

    # Bible
    assert isinstance(plan_b.bible, VideoStyleBible)
    assert isinstance(plan_b.bible.category, ContentCategory)
    for comp in plan_b.bible.allowed_compositions:
        assert isinstance(comp, CaptionComposition)

    # Sequence plan
    assert isinstance(plan_b.sequence_plan, MotionSequencePlan)
    for mp in plan_b.sequence_plan.plans:
        assert isinstance(mp, MotionStylePlan)
        assert isinstance(mp.provenance, MotionProvenance)
    for tr in plan_b.sequence_plan.transitions:
        assert isinstance(tr, MotionTransition)

    # Captions
    for cap in plan_b.captions:
        assert isinstance(cap, CreativeCaption)
        if cap.treatment is not None:
            assert isinstance(cap.treatment, CaptionTreatmentPlan)
            assert isinstance(cap.treatment.intent, CaptionIntent)
            assert isinstance(cap.treatment.emphasis_role, SemanticFontRole)
            assert isinstance(cap.treatment.composition, CaptionComposition)
            assert isinstance(cap.treatment.typography_role, TypographyRole)
            assert isinstance(cap.treatment.effect_profile, EffectProfileId)
            assert isinstance(cap.treatment.animation_profile, AnimationProfileId)
            assert isinstance(cap.treatment.color_role, ColorRole)
        if cap.placement is not None:
            assert isinstance(cap.placement, PlacementPlan)
            assert isinstance(cap.placement.placement, Placement)
            assert isinstance(cap.placement.caption_plan, CaptionPlan)
        if cap.motion is not None:
            assert isinstance(cap.motion, MotionStylePlan)
            assert isinstance(cap.motion.provenance, MotionProvenance)
        if cap.transition is not None:
            assert isinstance(cap.transition, MotionTransition)


def test_motion_factors_is_none_after_deserialization():
    """motion_factors must be None after round-trip (runtime object, not stored)."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    plan_b = creative_plan_from_dict(data)

    for cap in plan_b.captions:
        if cap.treatment is not None:
            assert cap.treatment.motion_factors is None, (
                "motion_factors should be None after deserialization — it was a runtime object"
            )


# ---------------------------------------------------------------------------
# 7. Execution-affecting fields preserved across round-trip
# ---------------------------------------------------------------------------

def test_execution_affecting_fields_preserved():
    """All creative decision fields that affect rendering must be preserved across round-trip."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    plan_b = creative_plan_from_dict(data)

    # Plan identity and media identity
    assert plan_b.schema_version == plan.schema_version
    assert plan_b.plan_id == plan.plan_id
    assert plan_b.video_id == plan.video_id
    assert abs(plan_b.video_duration - plan.video_duration) < 1e-9

    # Caption speech timing — the invariant
    for i, (ca, cb) in enumerate(zip(plan.captions, plan_b.captions)):
        assert ca.caption_id == cb.caption_id, f"caption_id mismatch at {i}"
        assert abs(ca.start - cb.start) < 1e-9, f"start mismatch at {i}"
        assert abs(ca.end - cb.end) < 1e-9, f"end mismatch at {i}"
        assert ca.words == cb.words, f"words mismatch at {i}"
        assert ca.word_starts == cb.word_starts, f"word_starts mismatch at {i}"
        assert ca.word_ends == cb.word_ends, f"word_ends mismatch at {i}"
        assert ca.primary_span == cb.primary_span
        assert ca.keyword_spans == cb.keyword_spans
        assert ca.word_roles == cb.word_roles
        assert ca.degraded == cb.degraded

        # Treatment creative decisions
        if ca.treatment is not None:
            assert cb.treatment is not None
            assert ca.treatment.intent == cb.treatment.intent
            assert ca.treatment.emphasis_role == cb.treatment.emphasis_role
            assert ca.treatment.composition == cb.treatment.composition
            assert ca.treatment.animation_profile == cb.treatment.animation_profile
            assert ca.treatment.effect_profile == cb.treatment.effect_profile
            assert ca.treatment.color_role == cb.treatment.color_role
            assert abs(ca.treatment.intensity - cb.treatment.intensity) < 1e-9
            assert abs(ca.treatment.confidence - cb.treatment.confidence) < 1e-9

        # Motion creative decisions (all execution-affecting parameters)
        if ca.motion is not None:
            assert cb.motion is not None
            assert abs(ca.motion.caption_enter_duration_ms - cb.motion.caption_enter_duration_ms) < 1e-6
            assert abs(ca.motion.word_reveal_duration_ms - cb.motion.word_reveal_duration_ms) < 1e-6
            assert abs(ca.motion.highlight_reveal_duration_ms - cb.motion.highlight_reveal_duration_ms) < 1e-6
            assert abs(ca.motion.settle_rate - cb.motion.settle_rate) < 1e-6
            assert ca.motion.enable_animation == cb.motion.enable_animation
            assert ca.motion.caption_enter_enabled == cb.motion.caption_enter_enabled
            # Sequence provenance multipliers
            assert abs(ca.motion.provenance.sequence_enter_multiplier - cb.motion.provenance.sequence_enter_multiplier) < 1e-6

        # Placement geometry
        if ca.placement is not None:
            assert cb.placement is not None
            assert ca.placement.placement.name == cb.placement.placement.name
            assert ca.placement.placement.x == cb.placement.placement.x
            assert ca.placement.placement.y == cb.placement.placement.y
            assert ca.placement.placement.width == cb.placement.placement.width
            assert ca.placement.placement.height == cb.placement.placement.height

    # Visual style
    if plan.visual_style is not None:
        vs_a = plan.visual_style
        vs_b = plan_b.visual_style
        assert vs_a.palette.primary == vs_b.palette.primary
        assert vs_a.palette.accent == vs_b.palette.accent
        assert vs_a.palette.glow_rgb == vs_b.palette.glow_rgb
        assert vs_a.backing.white_glow_enabled == vs_b.backing.white_glow_enabled
        assert vs_a.backing.white_glow_color == vs_b.backing.white_glow_color
        assert vs_a.provenance.source == vs_b.provenance.source
        assert vs_a.provenance.palette_id == vs_b.provenance.palette_id


# ---------------------------------------------------------------------------
# 8. Deterministic serialization: same plan → same bytes
# ---------------------------------------------------------------------------

def test_serialization_is_deterministic(tmp_path: Path):
    """Saving the same plan twice must produce byte-identical files."""
    plan = _build_full_plan()
    path_a = tmp_path / "plan_a.json"
    path_b = tmp_path / "plan_b.json"
    save_creative_plan(plan, path_a)
    save_creative_plan(plan, path_b)
    assert path_a.read_bytes() == path_b.read_bytes(), (
        "Two saves of the same plan must produce byte-identical canonical JSON"
    )


def test_canonical_json_bytes_stable():
    """_canonical_json_bytes must produce identical output for identical input."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    b1 = _canonical_json_bytes(data)
    b2 = _canonical_json_bytes(data)
    assert b1 == b2
    # Validate it's valid UTF-8 JSON
    parsed = json.loads(b1.decode("utf-8"))
    assert parsed["schema_version"] == CREATIVE_PLAN_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# 9. Schema version gate
# ---------------------------------------------------------------------------

def test_unknown_schema_version_raises_clearly():
    """creative_plan_from_dict must raise CreativePlanSchemaError for unknown schema."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    data["schema_version"] = "creative_plan.v99"
    with pytest.raises(CreativePlanSchemaError) as exc:
        creative_plan_from_dict(data)
    assert "v99" in str(exc.value)
    assert CREATIVE_PLAN_SCHEMA_VERSION in str(exc.value)


def test_missing_schema_version_raises():
    """creative_plan_from_dict must raise CreativePlanSchemaError when schema_version absent."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    del data["schema_version"]
    with pytest.raises(CreativePlanSchemaError):
        creative_plan_from_dict(data)


def test_future_schema_not_silently_treated_as_v1():
    """A future schema version (v2) must fail, not silently deserialize as v1."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    data["schema_version"] = "creative_plan.v2"
    with pytest.raises(CreativePlanSchemaError) as exc:
        creative_plan_from_dict(data)
    msg = str(exc.value)
    assert "v2" in msg or "creative_plan.v2" in msg


# ---------------------------------------------------------------------------
# 10. Fingerprint
# ---------------------------------------------------------------------------

def test_fingerprint_is_deterministic():
    """compute_plan_fingerprint must return the same hash for the same plan."""
    plan = _build_full_plan()
    fp1 = compute_plan_fingerprint(plan)
    fp2 = compute_plan_fingerprint(plan)
    assert fp1 == fp2
    assert len(fp1) == 64  # sha256 hex digest


def test_fingerprint_is_sha256_of_canonical_payload():
    """Fingerprint must equal sha256(canonical_bytes_without_fingerprint_field)."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    expected = hashlib.sha256(_canonical_json_bytes(data)).hexdigest()
    assert compute_plan_fingerprint(plan) == expected


def test_different_plans_have_different_fingerprints():
    """Two distinct plans must produce distinct fingerprints."""
    plan_a = _build_full_plan()
    plan_b = replace(plan_a, video_id="different_video.mp4")
    assert compute_plan_fingerprint(plan_a) != compute_plan_fingerprint(plan_b)


def test_save_includes_fingerprint_by_default(tmp_path: Path):
    """save_creative_plan(include_fingerprint=True) must embed a fingerprint field."""
    plan = _build_full_plan()
    path = tmp_path / "plan.json"
    save_creative_plan(plan, path)
    raw = json.loads(path.read_bytes())
    assert "fingerprint" in raw
    assert len(raw["fingerprint"]) == 64


def test_load_verifies_fingerprint(tmp_path: Path):
    """load_creative_plan must pass when fingerprint is correct."""
    plan = _build_full_plan()
    path = tmp_path / "plan.json"
    save_creative_plan(plan, path)
    loaded = load_creative_plan(path)
    assert isinstance(loaded, CreativePlan)


def test_load_raises_on_fingerprint_mismatch(tmp_path: Path):
    """load_creative_plan must raise CreativePlanFingerprintError when fingerprint is wrong."""
    plan = _build_full_plan()
    path = tmp_path / "plan.json"
    save_creative_plan(plan, path)

    # Tamper with the file content (change video_id, leave fingerprint)
    raw = json.loads(path.read_bytes())
    raw["video_id"] = "tampered_video.mp4"
    path.write_bytes(json.dumps(raw, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8"))

    with pytest.raises(CreativePlanFingerprintError) as exc:
        load_creative_plan(path, verify_fingerprint=True)
    assert "fingerprint" in str(exc.value).lower() or "mismatch" in str(exc.value).lower()


def test_save_without_fingerprint(tmp_path: Path):
    """save_creative_plan(include_fingerprint=False) must not include a fingerprint."""
    plan = _build_full_plan()
    path = tmp_path / "plan_nofp.json"
    save_creative_plan(plan, path, include_fingerprint=False)
    raw = json.loads(path.read_bytes())
    assert "fingerprint" not in raw


# ---------------------------------------------------------------------------
# 11. Full save/load round-trip via filesystem
# ---------------------------------------------------------------------------

def test_full_save_load_round_trip(tmp_path: Path):
    """End-to-end: save then load a plan, verify execution-affecting equality."""
    plan = _build_full_plan()
    path = tmp_path / "creative_plan.json"
    save_creative_plan(plan, path)

    plan_b = load_creative_plan(path)

    assert isinstance(plan_b, CreativePlan)
    assert plan_b.plan_id == plan.plan_id
    assert plan_b.video_id == plan.video_id
    assert plan_b.caption_count == plan.caption_count

    for i, (ca, cb) in enumerate(zip(plan.captions, plan_b.captions)):
        assert ca.caption_id == cb.caption_id
        assert abs(ca.start - cb.start) < 1e-9
        assert ca.words == cb.words


def test_load_validates_plan(tmp_path: Path):
    """load_creative_plan must call validate_creative_plan after deserialization."""
    plan = _build_full_plan()
    path = tmp_path / "plan.json"
    save_creative_plan(plan, path, include_fingerprint=False)

    # Corrupt the captions ordering in the raw JSON
    raw = json.loads(path.read_bytes())
    # Swap caption ordering to trigger out-of-order validation error
    if len(raw["captions"]) >= 2:
        raw["captions"][0]["start"] = 99.0  # Force ordering violation
    path.write_bytes(_canonical_json_bytes(raw))

    with pytest.raises(ValueError, match="failed validation"):
        load_creative_plan(path, verify_fingerprint=False)


def test_load_nonexistent_file_raises():
    """load_creative_plan must raise FileNotFoundError for missing files."""
    with pytest.raises(FileNotFoundError):
        load_creative_plan("/nonexistent/path/plan.json")


# ---------------------------------------------------------------------------
# 12. Missing asset behavior
# ---------------------------------------------------------------------------

def test_missing_font_registry_key_raises_on_load(tmp_path: Path):
    """If a required font key is absent from FONT_REGISTRY, raise MissingCreativePlanAssetError."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)

    # Inject a registry key that does not exist
    if data.get("typography"):
        data["typography"]["primary_font_key"] = "nonexistent_font_key_xyz_abc"

    path = tmp_path / "plan_bad_font.json"
    path.write_bytes(_canonical_json_bytes(data))

    with pytest.raises(MissingCreativePlanAssetError) as exc:
        load_creative_plan(path, verify_fingerprint=False)
    assert "nonexistent_font_key_xyz_abc" in str(exc.value)
    assert "FONT_REGISTRY" in str(exc.value)


# ---------------------------------------------------------------------------
# 13. Asset resolution API
# ---------------------------------------------------------------------------

def test_resolve_creative_plan_assets_succeeds_for_valid_plan():
    """resolve_creative_plan_assets must return a manifest for a valid plan."""
    plan = _build_full_plan()
    manifest = resolve_creative_plan_assets(plan)
    assert manifest["all_available"] is True
    assert manifest["primary_font"] is not None
    assert isinstance(manifest["primary_font"], str)
    assert Path(manifest["primary_font"]).is_file()


def test_resolve_creative_plan_assets_none_typography():
    """resolve_creative_plan_assets must succeed for plans without typography."""
    plan = _build_full_plan()
    plan_no_typo = replace(plan, typography=None)
    manifest = resolve_creative_plan_assets(plan_no_typo)
    assert manifest["all_available"] is True
    assert manifest["primary_font"] is None


def test_resolve_creative_plan_assets_raises_for_missing_key():
    """resolve_creative_plan_assets must raise MissingCreativePlanAssetError for bad key."""
    plan = _build_full_plan()
    bad_typo = replace(
        plan.typography,
        primary_font_key="totally_nonexistent_key_xyz",
        primary_font_path="",
    )
    plan_bad = replace(plan, typography=bad_typo)
    with pytest.raises(MissingCreativePlanAssetError) as exc:
        resolve_creative_plan_assets(plan_bad)
    assert "totally_nonexistent_key_xyz" in str(exc.value)


# ---------------------------------------------------------------------------
# 14. Optional fields round-trip as None
# ---------------------------------------------------------------------------

def test_none_optional_fields_round_trip():
    """Plans with None optional fields must round-trip correctly."""
    c = CreativeCaption(
        caption_index=0,
        caption_id=deterministic_caption_id(0, 0.0, 1.0),
        start=0.0,
        end=1.0,
        words=("hello", "world"),
        word_starts=(0.0, 0.5),
        word_ends=(0.5, 1.0),
        primary_span=(),
        keyword_spans=(),
        prominence_reasons=(),
        word_roles=("base", "base"),
        treatment=None,
        placement=None,
        motion=None,
        transition=None,
    )
    plan = CreativePlan(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        plan_id="plan_minimal",
        video_id="minimal.mp4",
        video_duration=1.0,
        captions=(c,),
        visual_style=None,
        typography=None,
        bible=None,
        sequence_plan=None,
        degradation=CreativePlanDegradation(),
        provenance=CreativePlanProvenance(),
    )

    data = creative_plan_to_dict(plan)
    plan_b = creative_plan_from_dict(data)

    assert plan_b.visual_style is None
    assert plan_b.typography is None
    assert plan_b.bible is None
    assert plan_b.sequence_plan is None
    assert plan_b.captions[0].treatment is None
    assert plan_b.captions[0].placement is None
    assert plan_b.captions[0].motion is None
    assert plan_b.captions[0].transition is None


# ---------------------------------------------------------------------------
# 15. Validate that loaded plan passes validate_creative_plan
# ---------------------------------------------------------------------------

def test_loaded_plan_passes_validation(tmp_path: Path):
    """A plan saved and reloaded must pass validate_creative_plan without errors."""
    plan = _build_full_plan()
    path = tmp_path / "plan.json"
    save_creative_plan(plan, path)
    plan_b = load_creative_plan(path)
    errors = validate_creative_plan(plan_b)
    assert errors == [], f"Loaded plan failed validation: {errors}"


# ---------------------------------------------------------------------------
# 16. compile_creative_plan integration: compiled plan round-trips cleanly
# ---------------------------------------------------------------------------

def test_compiled_plan_round_trips(tmp_path: Path):
    """A plan produced by compile_creative_plan must survive save → load → validate."""
    words1 = [Word("The", 0.0, 0.2), Word("GeForce", 0.2, 0.6), Word("RTX", 0.6, 1.0)]
    words2 = [Word("delivers", 1.1, 1.4), Word("incredible", 1.4, 2.0), Word("power", 2.0, 2.5)]
    cap1 = Caption(words=words1)
    cap2 = Caption(words=words2)
    plans = analyze_captions([cap1, cap2])
    video = VideoInfo(width=720, height=1280, fps=30.0, duration=2.5)

    compiled = compile_creative_plan(
        plans=plans,
        video_info=video,
        category=ContentCategory.PRODUCT_TECH,
        video_name="rtx_review.mp4",
        is_creative_engine=True,
    )

    # Validate before save
    errors = validate_creative_plan(compiled)
    assert errors == []

    path = tmp_path / "compiled_plan.json"
    save_creative_plan(compiled, path)
    loaded = load_creative_plan(path)

    assert isinstance(loaded, CreativePlan)
    assert loaded.plan_id == compiled.plan_id
    assert loaded.caption_count == compiled.caption_count

    errors_after = validate_creative_plan(loaded)
    assert errors_after == []


# ---------------------------------------------------------------------------
# 17. Path safety: no path traversal in loaded plans
# ---------------------------------------------------------------------------

def test_no_path_traversal_accepted_via_font_key():
    """Font key with path-traversal characters must not be accepted as a registry key."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    if data.get("typography"):
        data["typography"]["primary_font_key"] = "../../etc/passwd"

    with pytest.raises(MissingCreativePlanAssetError):
        creative_plan_from_dict(data)


# ---------------------------------------------------------------------------
# 18. Provenance round-trip including diagnostics dict
# ---------------------------------------------------------------------------

def test_provenance_and_diagnostics_round_trip():
    """Provenance including complex diagnostics dict must survive round-trip."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)
    plan_b = creative_plan_from_dict(data)

    prov_a = plan.provenance
    prov_b = plan_b.provenance

    assert prov_a.schema_version == prov_b.schema_version
    assert prov_a.generator == prov_b.generator
    assert prov_a.content_category == prov_b.content_category
    assert prov_a.prosody_active == prov_b.prosody_active
    assert prov_a.director_bible_family == prov_b.director_bible_family
    assert prov_a.placement_engine == prov_b.placement_engine
    assert prov_a.diagnostics == prov_b.diagnostics


# ---------------------------------------------------------------------------
# 19. Degradation round-trip
# ---------------------------------------------------------------------------

def test_degradation_round_trips():
    """Degradation records including subsystems must survive round-trip."""
    plan = _build_full_plan()
    degraded_plan = replace(
        plan,
        degradation=CreativePlanDegradation(
            is_degraded=True,
            subsystems=(
                SubsystemDegradation(
                    subsystem="typography",
                    degraded=True,
                    fallback_used="bold_punchy",
                    reason="Unknown font pairing key",
                ),
            ),
        ),
    )

    data = creative_plan_to_dict(degraded_plan)
    plan_b = creative_plan_from_dict(data)

    assert plan_b.degradation.is_degraded is True
    assert len(plan_b.degradation.subsystems) == 1
    s = plan_b.degradation.subsystems[0]
    assert s.subsystem == "typography"
    assert s.degraded is True
    assert s.fallback_used == "bold_punchy"
    assert "Unknown" in s.reason


# ---------------------------------------------------------------------------
# 20. Bible allowed_compositions enum values preserved
# ---------------------------------------------------------------------------

def test_bible_allowed_compositions_round_trip():
    """VideoStyleBible.allowed_compositions enum values must survive round-trip."""
    plan = _build_full_plan()
    data = creative_plan_to_dict(plan)

    # Verify serialized as string values
    bible_d = data["bible"]
    assert isinstance(bible_d["allowed_compositions"], list)
    for comp in bible_d["allowed_compositions"]:
        assert isinstance(comp, str)

    plan_b = creative_plan_from_dict(data)
    assert plan_b.bible is not None
    for comp in plan_b.bible.allowed_compositions:
        assert isinstance(comp, CaptionComposition)

    # Same compositions preserved
    assert plan.bible.allowed_compositions == plan_b.bible.allowed_compositions
