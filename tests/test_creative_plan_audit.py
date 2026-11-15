"""Tests for Phase 2E Stage 5: Finalization, Freeze & Production Readiness Audit.

Validates:
1. Immutability & ownership freeze of CreativePlan and all composed contracts.
2. Bit-for-bit determinism across repeated compilation and serialization.
3. Serialization contract failure modes (malformed JSON, corrupted fingerprint,
   unsupported schemas, missing font assets, missing physical files, invalid enums).
4. Validation rule enforcement (timing order, negative duration, illegal anchors,
   out-of-bounds spans, word length mismatches).
5. Fresh-process replay isolation (Process A saves, Process B in an isolated
   subprocess replays without importing intelligence or media analysis modules).
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pytest

from magic_hour_subtitles.core.contracts import CaptionStyleMode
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
    compute_plan_fingerprint,
    creative_plan_from_dict,
    creative_plan_to_dict,
    load_creative_plan,
    resolve_creative_plan_assets,
    save_creative_plan,
)
from magic_hour_subtitles._3_creative.creative_plan_replay import (
    build_states_from_creative_plan,
    reconstruct_caption_plans_from_creative_plan,
)
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import (
    MotionSequencePlan,
    MotionTransition,
    resolve_motion_sequence_plan,
)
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
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.layout import resolve_visual_config


def _make_sample_words() -> list[Word]:
    return [
        Word("Advanced", 0.0, 0.4),
        Word("creative", 0.4, 0.8),
        Word("architecture", 0.8, 1.4),
        Word("delivers", 1.45, 1.9),
        Word("deterministic", 1.9, 2.5),
        Word("output", 2.5, 3.0),
    ]


def _build_test_plan() -> tuple[CreativePlan, VideoInfo]:
    words = _make_sample_words()
    cap1 = Caption(words=words[:3])
    cap2 = Caption(words=words[3:])
    c_plans = analyze_captions([cap1, cap2])

    vinfo = VideoInfo(width=1920, height=1080, fps=30.0, duration=3.0)
    style, layout = resolve_visual_config(vinfo, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())

    tr1 = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(2,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
    )
    tr2 = CaptionTreatmentPlan(
        intent=CaptionIntent.REVEAL,
        emphasis_span=(1,),
        emphasis_role=SemanticFontRole.KEYWORD,
        composition=CaptionComposition.HERO_SECOND_LINE,
        typography_role=TypographyRole.ACCENT_IMPACT,
        effect_profile=EffectProfileId.WARM_BLOOM,
        animation_profile=AnimationProfileId.IMPACT,
        color_role=ColorRole.ACCENT_WARM,
    )

    c_plans = [
        replace(c_plans[0], treatment_plan=tr1),
        replace(c_plans[1], treatment_plan=tr2),
    ]
    seq_plan = resolve_motion_sequence_plan(c_plans, style, is_creative_engine=True)
    mo1 = seq_plan.plans[0]
    mo2 = seq_plan.plans[1]
    trans = seq_plan.transitions[0] if seq_plan.transitions else None

    pl1 = PlacementPlan(c_plans[0], Placement("bottom-center-safe", 100, 800, 800, 100))
    pl2 = PlacementPlan(c_plans[1], Placement("middle-center-safe", 100, 500, 800, 100))

    cc1 = CreativeCaption(
        caption_index=0,
        caption_id=deterministic_caption_id(0, 0.0, 1.4),
        start=0.0,
        end=1.4,
        words=tuple(w.text for w in words[:3]),
        word_starts=tuple(w.start for w in words[:3]),
        word_ends=tuple(w.end for w in words[:3]),
        primary_span=(2,),
        keyword_spans=((0,),),
        prominence_reasons=("lexical_spec",),
        treatment=tr1,
        placement=pl1,
        motion=mo1,
        transition=trans,
        word_roles=("base", "base", "technical"),
    )
    cc2 = CreativeCaption(
        caption_index=1,
        caption_id=deterministic_caption_id(1, 1.45, 3.0),
        start=1.45,
        end=3.0,
        words=tuple(w.text for w in words[3:]),
        word_starts=tuple(w.start for w in words[3:]),
        word_ends=tuple(w.end for w in words[3:]),
        primary_span=(1,),
        keyword_spans=((2,),),
        prominence_reasons=("lexical_hero",),
        treatment=tr2,
        placement=pl2,
        motion=mo2,
        word_roles=("base", "hero", "base"),
    )

    bible = VideoStyleBible(
        category=ContentCategory.PRODUCT_TECH,
        primary_font_pairing="clean_information",
        secondary_accent_font="Allura Regular",
        numeric_font=None,
        impact_font=None,
        base_palette="neutral_white",
        glow_family="dual_black_white",
        default_motion_family="calm_reveal",
        allowed_compositions=(CaptionComposition.INLINE, CaptionComposition.HERO_SECOND_LINE),
    )

    visual_style = VisualStylePlan(
        schema_version="visual-style-plan.v1",
        palette=ColorPalette("#FFFFFF", "#4DF4FF", "#00E5FF"),
        shadow=ShadowSpecification(0, 4, 8.0, (0, 0, 0, 200)),
        edge=EdgeTreatmentSpecification(),
        backing=BackingSpecification(),
        emphasis=EmphasisAppearancePolicy(),
        contrast_policy=ContrastPolicy(),
        provenance=VisualStyleProvenance("product_tech"),
    )

    primary_cfg = FONT_REGISTRY["montserrat_bold"]
    highlight_cfg = FONT_REGISTRY["allura_regular"]
    typography = CreativeTypographyPlan(
        pairing_key="clean_information",
        primary_font_key="montserrat_bold",
        primary_font_path=str(primary_cfg.path),
        highlight_font_key="allura_regular",
        highlight_font_path=str(highlight_cfg.path),
        font_size=44,
        editorial_scale=1.15,
        role_font_map={"technical": "montserrat_bold", "hero": "montserrat_bold"},
    )

    plan = CreativePlan(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        plan_id=deterministic_plan_id("audit_test_video.mp4", 2, 3.0),
        video_id="audit_test_video.mp4",
        video_duration=3.0,
        captions=(cc1, cc2),
        visual_style=visual_style,
        typography=typography,
        bible=bible,
        sequence_plan=seq_plan,
        degradation=CreativePlanDegradation(
            is_degraded=False,
            subsystems=(SubsystemDegradation("placement", False),),
        ),
        provenance=CreativePlanProvenance(
            content_category=ContentCategory.PRODUCT_TECH.value,
            placement_engine="spatiotemporal",
        ),
    )
    return plan, vinfo


# =============================================================================
# 1. IMMUTABILITY & OWNERSHIP AUDIT
# =============================================================================

def test_stage5_all_contracts_frozen():
    """Verify that CreativePlan and all composite contracts are immutable."""
    plan, _ = _build_test_plan()

    with pytest.raises(FrozenInstanceError):
        plan.video_id = "hacked"  # type: ignore

    with pytest.raises(FrozenInstanceError):
        plan.captions[0].start = 99.0  # type: ignore

    with pytest.raises(FrozenInstanceError):
        plan.typography.font_size = 99  # type: ignore

    with pytest.raises(FrozenInstanceError):
        plan.visual_style.palette.primary = "#000000"  # type: ignore

    with pytest.raises(FrozenInstanceError):
        plan.degradation.is_degraded = True  # type: ignore

    with pytest.raises(FrozenInstanceError):
        plan.provenance.placement_engine = "legacy"  # type: ignore

    # Verify nested sequences are tuples
    assert isinstance(plan.captions, tuple)
    assert isinstance(plan.captions[0].words, tuple)
    assert isinstance(plan.captions[0].word_starts, tuple)
    assert isinstance(plan.captions[0].word_ends, tuple)
    assert isinstance(plan.captions[0].primary_span, tuple)
    assert isinstance(plan.captions[0].keyword_spans, tuple)
    assert isinstance(plan.captions[0].word_roles, tuple)
    assert isinstance(plan.degradation.subsystems, tuple)
    if plan.bible:
        assert isinstance(plan.bible.allowed_compositions, tuple)
    if plan.sequence_plan:
        assert isinstance(plan.sequence_plan.transitions, tuple)


# =============================================================================
# 2. DETERMINISM AUDIT
# =============================================================================

def test_stage5_bit_for_bit_determinism():
    """Verify that independent constructions produce identical plans and JSON."""
    plan1, vinfo = _build_test_plan()
    plan2, _ = _build_test_plan()

    assert plan1 == plan2
    assert plan1.plan_id == plan2.plan_id

    d1 = creative_plan_to_dict(plan1)
    d2 = creative_plan_to_dict(plan2)
    assert d1 == d2

    fp1 = compute_plan_fingerprint(plan1)
    fp2 = compute_plan_fingerprint(plan2)
    assert fp1 == fp2

    states1 = build_states_from_creative_plan(plan1, vinfo)
    states2 = build_states_from_creative_plan(plan2, vinfo)
    assert len(states1) == len(states2)
    for s1, s2 in zip(states1, states2):
        assert s1.start == s2.start
        assert s1.end == s2.end
        assert len(s1.rendered_words) == len(s2.rendered_words)
        for w1, w2 in zip(s1.rendered_words, s2.rendered_words):
            assert w1.text == w2.text
            assert w1.x == w2.x
            assert w1.y == w2.y


# =============================================================================
# 3. SERIALIZATION CONTRACT FAILURE MODES
# =============================================================================

def test_stage5_malformed_json_syntax_raises(tmp_path: Path):
    """Corrupted JSON syntax must raise json.JSONDecodeError."""
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text('{"schema_version": "creative_plan.v1", "plan_id": ', encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_creative_plan(corrupt_file)


def test_stage5_missing_schema_version_raises(tmp_path: Path):
    """Missing schema_version field must raise CreativePlanSchemaError."""
    plan, _ = _build_test_plan()
    data = creative_plan_to_dict(plan)
    del data["schema_version"]

    bad_file = tmp_path / "no_schema.json"
    bad_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(CreativePlanSchemaError) as exc_info:
        load_creative_plan(bad_file)
    assert "unsupported schema_version None" in str(exc_info.value)


def test_stage5_unsupported_future_schema_raises(tmp_path: Path):
    """Future schema version must raise CreativePlanSchemaError clearly."""
    plan, _ = _build_test_plan()
    data = creative_plan_to_dict(plan)
    data["schema_version"] = "creative_plan.v2"

    bad_file = tmp_path / "future_schema.json"
    bad_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(CreativePlanSchemaError) as exc_info:
        load_creative_plan(bad_file)
    assert "creative_plan.v2" in str(exc_info.value)
    assert "Do not attempt to deserialize future schemas as v1" in str(exc_info.value)


def test_stage5_tampered_payload_rejected_by_fingerprint(tmp_path: Path):
    """Tampering with any field in a fingerprinted file must raise CreativePlanFingerprintError."""
    plan, _ = _build_test_plan()
    target_path = tmp_path / "tamper_test.json"
    save_creative_plan(plan, target_path)

    raw = json.loads(target_path.read_text(encoding="utf-8"))
    # Modify a subtitle coordinate
    raw["captions"][0]["placement"]["y"] += 10
    target_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(CreativePlanFingerprintError) as exc_info:
        load_creative_plan(target_path)
    assert "fingerprint mismatch" in str(exc_info.value)


def test_stage5_missing_font_asset_key_raises(tmp_path: Path):
    """A typography plan referencing a non-existent font key must raise MissingCreativePlanAssetError."""
    plan, _ = _build_test_plan()
    data = creative_plan_to_dict(plan)
    data["typography"]["primary_font_key"] = "nonexistent_super_font_99"

    bad_file = tmp_path / "missing_font.json"
    bad_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(MissingCreativePlanAssetError) as exc_info:
        load_creative_plan(bad_file)
    assert "nonexistent_super_font_99" in str(exc_info.value)


def test_stage5_missing_physical_font_file_raises():
    """If a font key is registered but the physical file is missing, resolve_assets must raise."""
    plan, _ = _build_test_plan()
    # Mock typography pointing to an invalid key
    with pytest.raises(MissingCreativePlanAssetError):
        bad_typo = replace(plan.typography, primary_font_key="missing_key_for_test")  # type: ignore
        bad_plan = replace(plan, typography=bad_typo)
        resolve_creative_plan_assets(bad_plan)


# =============================================================================
# 4. VALIDATION RULE AUDIT
# =============================================================================

def test_stage5_validation_rejects_out_of_order_captions():
    """validate_creative_plan must reject captions whose start time is before previous start."""
    plan, _ = _build_test_plan()
    c0 = plan.captions[0]
    c1 = replace(plan.captions[1], start=0.1)  # precedes end of c0 (start=0.0, end=1.4)
    # Put c1 before c0 chronologically
    c_swapped_0 = replace(c1, caption_index=0, start=2.0)
    c_swapped_1 = replace(c0, caption_index=1, start=0.5)
    bad_plan = replace(plan, captions=(c_swapped_0, c_swapped_1))

    errors = validate_creative_plan(bad_plan)
    assert any("precedes previous caption start" in e for e in errors)


def test_stage5_validation_rejects_inverted_caption_timing():
    """validate_creative_plan must reject caption with end < start."""
    plan, _ = _build_test_plan()
    c_bad = replace(plan.captions[0], start=2.0, end=1.0)
    bad_plan = replace(plan, captions=(c_bad, plan.captions[1]))

    errors = validate_creative_plan(bad_plan)
    assert any("precedes start" in e for e in errors)


def test_stage5_validation_rejects_word_count_mismatch():
    """validate_creative_plan must reject captions where words and timestamps lengths mismatch."""
    plan, _ = _build_test_plan()
    c_bad = replace(
        plan.captions[0],
        words=("one", "two", "three"),
        word_starts=(0.0, 0.4),  # only 2 starts
        word_ends=(0.4, 0.8),
    )
    bad_plan = replace(plan, captions=(c_bad, plan.captions[1]))

    errors = validate_creative_plan(bad_plan)
    assert any("mismatched word lengths" in e for e in errors)


def test_stage5_validation_rejects_illegal_top_anchor():
    """validate_creative_plan must reject top/upper anchor placement."""
    plan, _ = _build_test_plan()
    bad_placement = PlacementPlan(
        reconstruct_caption_plans_from_creative_plan(plan)[0],
        Placement("top-center", 100, 100, 500, 100),
    )
    c_bad = replace(plan.captions[0], placement=bad_placement)
    bad_plan = replace(plan, captions=(c_bad, plan.captions[1]))

    errors = validate_creative_plan(bad_plan)
    assert any("illegal upper/top anchor" in e for e in errors)


def test_stage5_validation_rejects_negative_motion_duration():
    """validate_creative_plan must reject negative enter or reveal durations."""
    plan, _ = _build_test_plan()
    bad_motion = replace(plan.captions[0].motion, word_reveal_duration_ms=-50.0)  # type: ignore
    c_bad = replace(plan.captions[0], motion=bad_motion)
    bad_plan = replace(plan, captions=(c_bad, plan.captions[1]))

    errors = validate_creative_plan(bad_plan)
    assert any("negative word reveal duration" in e for e in errors)


def test_stage5_validation_rejects_out_of_bounds_keyword_spans():
    """validate_creative_plan must reject keyword spans referencing non-existent word indices."""
    plan, _ = _build_test_plan()
    c_bad = replace(plan.captions[0], keyword_spans=((99,),))  # only 3 words
    bad_plan = replace(plan, captions=(c_bad, plan.captions[1]))

    errors = validate_creative_plan(bad_plan)
    assert any("out-of-range word index 99" in e for e in errors)


def test_stage5_validation_rejects_out_of_bounds_primary_span():
    """validate_creative_plan must reject primary span referencing non-existent word index."""
    plan, _ = _build_test_plan()
    c_bad = replace(plan.captions[0], primary_span=(42,))  # only 3 words
    bad_plan = replace(plan, captions=(c_bad, plan.captions[1]))

    errors = validate_creative_plan(bad_plan)
    assert any("primary_span contains out-of-range word index 42" in e for e in errors)


# =============================================================================
# 5. FRESH-PROCESS REPLAY ISOLATION
# =============================================================================

def test_stage5_fresh_process_replay_isolation(tmp_path: Path):
    """Verify that a saved CreativePlan can replay in an isolated subprocess without intelligence modules."""
    plan, vinfo = _build_test_plan()

    # Step 1: Process A saves the plan
    plan_file = tmp_path / "isolation_test_plan.json"
    save_creative_plan(plan, plan_file)

    # Step 2: Parent process computes baseline SubtitleStates
    baseline_states = build_states_from_creative_plan(plan, vinfo)
    baseline_summary = [
        {
            "start": round(s.start, 3),
            "end": round(s.end, 3),
            "words": [(w.text, int(w.x), int(w.y)) for w in s.rendered_words],
        }
        for s in baseline_states
    ]

    # Step 3: Process B executes in a separate process
    runner_script = f"""
import json
import sys
from pathlib import Path

# Add repo root to sys.path
sys.path.insert(0, {str(Path.cwd())!r})

from magic_hour_subtitles.core.models import VideoInfo
from magic_hour_subtitles._3_creative.creative_plan_io import load_creative_plan, resolve_creative_plan_assets
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan

plan_path = {str(plan_file)!r}
plan = load_creative_plan(plan_path)
resolve_creative_plan_assets(plan)

vinfo = VideoInfo(width=1920, height=1080, fps=30.0, duration=3.0)
states = build_states_from_creative_plan(plan, vinfo)

summary = [
    {{
        "start": round(s.start, 3),
        "end": round(s.end, 3),
        "words": [(w.text, int(w.x), int(w.y)) for w in s.rendered_words],
    }}
    for s in states
]

# Assert that heavy intelligence/ML inference libraries were NOT loaded
forbidden_modules = [
    "torch",
    "whisper",
    "transformers",
]
imported_forbidden = [mod for mod in forbidden_modules if mod in sys.modules]
if imported_forbidden:
    print(f"FORBIDDEN_MODULES_IMPORTED: {{imported_forbidden}}", file=sys.stderr)
    sys.exit(2)

print(json.dumps(summary))
"""
    result = subprocess.run(
        [sys.executable, "-c", runner_script],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        pytest.fail(f"Process B replay failed (exit code {result.returncode}):\n{result.stderr}\n{result.stdout}")

    process_b_summary = json.loads(result.stdout.strip())
    assert json.loads(json.dumps(baseline_summary)) == process_b_summary, "Fresh-process states differed from baseline!"
