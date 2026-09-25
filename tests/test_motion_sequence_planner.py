"""Phase 2D Stage 4: Motion Coherence, Transitions & Temporal Art Direction Tests.

Validates sequence-level motion planning, reset conditions, cadence modulation,
transition contrast, non-compounding invariant, determinism, speech timing preservation,
layer boundaries, and zero regression across placement, typography, and color.
"""
from dataclasses import replace
import math
from pathlib import Path
import pytest

from src.core.models import (
    Caption,
    CaptionPlan,
    FontRole,
    LayoutConfig,
    SemanticFontRole,
    StyleConfig,
    VideoInfo,
    Word,
)
from src._2_speech.prosody import CaptionMotionFactors
from src._4_layout.caption_composition import CaptionComposition
from src._3_creative.motion.motion_style_plan import (
    MotionProvenance,
    MotionResolutionSource,
    MotionStylePlan,
    resolve_motion_style_plan,
)
from src._3_creative.motion.motion_sequence_plan import (
    MOTION_SEQUENCE_PLAN_SCHEMA_VERSION,
    MotionTransition,
    MotionSequencePlan,
    resolve_motion_sequence_plan,
    plan_motion_sequence,
)
from src._3_creative.planning.caption_treatment_director import (
    AnimationProfileId,
    CaptionIntent,
    CaptionTreatmentPlan,
    ColorRole,
    EffectProfileId,
    TypographyRole,
)
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src._3_creative.planning.caption_analysis import analyze_captions


def _make_plan(words_timing, treatment=None):
    words = [Word(text, start, end) for text, start, end in words_timing]
    caption = Caption(words=words)
    plan = analyze_captions([caption])[0]
    if treatment is not None:
        plan = replace(plan, treatment_plan=treatment)
    return plan


def test_single_caption_sequence():
    """Verify single-caption sequence resolves cleanly as initial reset."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    plan = _make_plan([("Hello", 0.0, 0.5), ("world", 0.5, 1.0)])

    seq_plan = resolve_motion_sequence_plan([plan], style)
    assert len(seq_plan.plans) == 1
    assert len(seq_plan.transitions) == 1
    tr = seq_plan.transitions[0]
    assert tr.is_reset is True
    assert tr.transition_kind == "initial"
    assert tr.enter_multiplier == 1.0
    assert tr.reveal_multiplier == 1.0
    assert tr.settle_multiplier == 1.0

    mp = seq_plan.plans[0]
    assert mp.provenance.sequence_transition_kind == "initial"
    assert mp.caption_enter_duration_ms == 200.0


def test_empty_sequence_fallback():
    """Verify empty sequence handles cleanly without error."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    seq_plan = resolve_motion_sequence_plan([], style)
    assert seq_plan.video_caption_count == 0
    assert len(seq_plan.plans) == 0


def test_rapid_continuation():
    """Verify short gap (<200ms) triggers continuation transition with crisper entrance."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    p1 = _make_plan([("First", 0.0, 0.8), ("caption", 0.8, 1.4)])
    # Gap is 1.48 - 1.40 = 0.08s (80ms)
    p2 = _make_plan([("Second", 1.48, 1.9), ("caption", 1.9, 2.5)])

    seq_plan = resolve_motion_sequence_plan([p1, p2], style)
    assert len(seq_plan.transitions) == 2
    tr2 = seq_plan.transitions[1]
    assert tr2.is_reset is False
    assert tr2.transition_kind == "continuation"
    assert tr2.gap_ms == 80.0
    assert tr2.enter_multiplier == 0.96
    assert tr2.reveal_multiplier == 0.98
    assert tr2.settle_multiplier == 1.02

    mp2 = seq_plan.plans[1]
    assert mp2.provenance.sequence_applied is True
    assert mp2.provenance.sequence_transition_kind == "continuation"
    # Nominal enter is 200ms * 0.96 = 192ms
    assert abs(mp2.caption_enter_duration_ms - 192.0) < 1e-3


def test_long_pause_reset():
    """Verify long speech pause (>=800ms) triggers a clean sequence reset."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    p1 = _make_plan([("First", 0.0, 0.8), ("caption", 0.8, 1.4)])
    # Gap is 2.5 - 1.4 = 1.10s (1100ms >= 800ms)
    p2 = _make_plan([("Second", 2.5, 3.0), ("caption", 3.0, 3.5)])

    seq_plan = resolve_motion_sequence_plan([p1, p2], style)
    tr2 = seq_plan.transitions[1]
    assert tr2.is_reset is True
    assert tr2.transition_kind == "reset:pause"
    assert tr2.gap_ms == 1100.0
    assert tr2.enter_multiplier == 1.0
    assert tr2.reveal_multiplier == 1.0
    assert tr2.settle_multiplier == 1.0

    mp2 = seq_plan.plans[1]
    assert mp2.caption_enter_duration_ms == 200.0


def test_scene_cut_reset():
    """Verify cut timestamp between captions triggers an absolute cut reset."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    p1 = _make_plan([("First", 0.0, 0.8), ("caption", 0.8, 1.4)])
    # Gap is 1.5 - 1.4 = 100ms (would normally be continuation)
    p2 = _make_plan([("Second", 1.5, 2.0), ("caption", 2.0, 2.5)])

    # Scene cut occurs at 1.45s (between 1.4 and 1.5)
    seq_plan = resolve_motion_sequence_plan([p1, p2], style, cut_timestamps=[1.45])
    tr2 = seq_plan.transitions[1]
    assert tr2.is_reset is True
    assert tr2.transition_kind == "reset:cut"
    assert tr2.enter_multiplier == 1.0


def test_profile_contrast_energy_rise():
    """Verify calm -> impact transition contrast makes impact entrance snappier."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    t_calm = CaptionTreatmentPlan(
        intent=CaptionIntent.NEUTRAL_INFORMATION,
        emphasis_span=None,
        emphasis_role=SemanticFontRole.BASE,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.BASE_ONLY,
        effect_profile=EffectProfileId.NONE,
        animation_profile=AnimationProfileId.CALM_REVEAL,
        color_role=ColorRole.BASE_WHITE,
    )
    t_impact = CaptionTreatmentPlan(
        intent=CaptionIntent.EXCITED_REACTION,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.IMPACT,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_IMPACT,
        effect_profile=EffectProfileId.HERO_GLOW,
        animation_profile=AnimationProfileId.IMPACT,
        color_role=ColorRole.ACCENT_WARM,
    )
    p1 = _make_plan([("Calm", 0.0, 0.5), ("statement", 0.5, 1.0)], treatment=t_calm)
    # Gap is 1.3 - 1.0 = 300ms (conversational gap, not rapid continuation and not pause)
    p2 = _make_plan([("BOOM!", 1.3, 1.8)], treatment=t_impact)

    seq_plan = resolve_motion_sequence_plan([p1, p2], style, is_creative_engine=True)
    tr2 = seq_plan.transitions[1]
    assert tr2.is_reset is False
    assert tr2.transition_kind == "contrast:energy_rise"
    assert tr2.enter_multiplier == 0.95
    assert tr2.settle_multiplier == 1.04

    mp2 = seq_plan.plans[1]
    # IMPACT base enter = 200 * 0.90 = 180ms.
    # Sequence modulation: 180 * 0.95 = 171ms.
    assert abs(mp2.caption_enter_duration_ms - 171.0) < 1e-3


def test_profile_contrast_energy_release():
    """Verify impact -> emotional transition contrast allows gentle, softer landing."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    t_impact = CaptionTreatmentPlan(
        intent=CaptionIntent.EXCITED_REACTION,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.IMPACT,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_IMPACT,
        effect_profile=EffectProfileId.HERO_GLOW,
        animation_profile=AnimationProfileId.IMPACT,
        color_role=ColorRole.ACCENT_WARM,
    )
    t_emo = CaptionTreatmentPlan(
        intent=CaptionIntent.EMOTIONAL_CONFESSION,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.EMOTIONAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_EMOTIONAL,
        effect_profile=EffectProfileId.SOFT_WHITE_GLOW,
        animation_profile=AnimationProfileId.EMOTIONAL_LAND,
        color_role=ColorRole.ACCENT_EMOTIONAL,
    )
    p1 = _make_plan([("Shocking", 0.0, 0.5)], treatment=t_impact)
    p2 = _make_plan([("Vulnerable", 0.9, 1.5)], treatment=t_emo)

    seq_plan = resolve_motion_sequence_plan([p1, p2], style, is_creative_engine=True)
    tr2 = seq_plan.transitions[1]
    assert tr2.transition_kind == "contrast:energy_release"
    assert tr2.enter_multiplier == 1.04
    assert tr2.settle_multiplier == 0.96

    mp2 = seq_plan.plans[1]
    # EMOTIONAL_LAND base enter = min(260, 200 * 1.15) = 230ms.
    # Sequence modulation: 230 * 1.04 = 239.2ms.
    assert abs(mp2.caption_enter_duration_ms - 239.2) < 1e-3


def test_repetition_cadence_modulation():
    """Verify run of identical profiles receives deterministic harmonic cadence breaking robotic repetition."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    t_calm = CaptionTreatmentPlan(
        intent=CaptionIntent.NEUTRAL_INFORMATION,
        emphasis_span=None,
        emphasis_role=SemanticFontRole.BASE,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.BASE_ONLY,
        effect_profile=EffectProfileId.NONE,
        animation_profile=AnimationProfileId.CALM_REVEAL,
        color_role=ColorRole.BASE_WHITE,
    )
    plans = []
    # 5 consecutive calm captions separated by 400ms gaps
    t = 0.0
    for idx in range(5):
        plans.append(_make_plan([(f"Word{idx}", t, t + 0.6)], treatment=t_calm))
        t += 1.0

    seq_plan = resolve_motion_sequence_plan(plans, style, is_creative_engine=True)
    assert len(seq_plan.plans) == 5

    # Index 0: initial reset (k=0) -> mult=1.0
    assert seq_plan.transitions[0].is_reset is True
    # Index 1: cadence run 2 (k=1) -> sin(pi/2) = 1.0 -> enter_mult = 1.03
    assert seq_plan.transitions[1].transition_kind == "cadence"
    assert seq_plan.transitions[1].run_length == 2
    assert abs(seq_plan.transitions[1].enter_multiplier - 1.03) < 1e-3
    # Index 2: cadence run 3 (k=2) -> sin(pi) = 0.0 -> enter_mult = 1.00
    assert seq_plan.transitions[2].transition_kind == "cadence"
    assert seq_plan.transitions[2].run_length == 3
    assert abs(seq_plan.transitions[2].enter_multiplier - 1.00) < 1e-3
    # Index 3: cadence run 4 (k=3) -> sin(3pi/2) = -1.0 -> enter_mult = 0.97
    assert seq_plan.transitions[3].transition_kind == "cadence"
    assert seq_plan.transitions[3].run_length == 4
    assert abs(seq_plan.transitions[3].enter_multiplier - 0.97) < 1e-3
    # Index 4: cadence run 5 (k=4) -> sin(2pi) = 0.0 -> enter_mult = 1.00
    assert seq_plan.transitions[4].transition_kind == "cadence"
    assert seq_plan.transitions[4].run_length == 5
    assert abs(seq_plan.transitions[4].enter_multiplier - 1.00) < 1e-3


def test_no_cumulative_drift_long_sequence():
    """Verify a very long sequence (60 captions) experiences ZERO compounding drift."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    plans = []
    t = 0.0
    for idx in range(60):
        plans.append(_make_plan([(f"Word{idx}", t, t + 0.5)]))
        t += 0.8  # 300ms gap

    seq_plan = resolve_motion_sequence_plan(plans, style)
    assert len(seq_plan.plans) == 60

    # Base enter is 200.0 ms. Max cadence modulation is +/- 3%.
    # Therefore EVERY single enter duration must lie strictly between 194.0 ms and 206.0 ms!
    for i, mp in enumerate(seq_plan.plans):
        assert 194.0 <= mp.caption_enter_duration_ms <= 206.0, (
            f"Caption {i} drifted: {mp.caption_enter_duration_ms} ms"
        )
        assert 117.0 <= mp.word_reveal_duration_ms <= 123.0, (
            f"Caption {i} reveal drifted: {mp.word_reveal_duration_ms} ms"
        )


def test_determinism_full_sequence():
    """Verify 50 identical sequence runs produce 100% identical outputs."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    plans = [
        _make_plan([("A", 0.0, 0.4), ("B", 0.4, 0.8)]),
        _make_plan([("C", 0.88, 1.2), ("D", 1.2, 1.6)]),
        _make_plan([("E", 2.6, 3.0), ("F", 3.0, 3.4)]),  # pause
    ]

    baseline = resolve_motion_sequence_plan(plans, style)
    for _ in range(50):
        run = resolve_motion_sequence_plan(plans, style)
        assert run == baseline
        assert run.to_dict() == baseline.to_dict()


def test_prosody_plus_sequence_precedence():
    """Verify canonical precedence: Style -> Semantic -> Prosody -> Sequence -> Clamp."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())

    treatment = CaptionTreatmentPlan(
        intent=CaptionIntent.TECHNICAL_SPEC,
        emphasis_span=(0,),
        emphasis_role=SemanticFontRole.TECHNICAL,
        composition=CaptionComposition.INLINE,
        typography_role=TypographyRole.ACCENT_TECHNICAL,
        effect_profile=EffectProfileId.CRISP_TECH_GLOW,
        animation_profile=AnimationProfileId.TECH_SPEC,
        color_role=ColorRole.ACCENT_TECH,
        motion_factors=CaptionMotionFactors(entrance_duration=0.95),
    )
    p1 = _make_plan([("Intro", 0.0, 0.5)])
    # Gap is 0.10s (continuation, sequence_enter_mult = 0.96)
    p2 = _make_plan([("Tech", 0.6, 1.0)], treatment=treatment)

    seq_plan = resolve_motion_sequence_plan([p1, p2], style, is_creative_engine=True)
    mp2 = seq_plan.plans[1]

    # Precedence trace:
    # Nominal enter: 200 ms
    # Semantic TECH_SPEC: 200 * 0.85 = 170 ms
    # Prosody: 170 * 0.95 = 161.5 ms
    # Sequence continuation: 161.5 * 0.96 = 155.04 ms
    # Clamp: within [100, 300] ms -> 155.04 ms
    assert abs(mp2.caption_enter_duration_ms - 155.04) < 1e-3

    prov = mp2.provenance
    assert prov.semantic_enter_multiplier == 0.85
    assert prov.prosody_enter_multiplier == 0.95
    assert prov.sequence_enter_multiplier == 0.96
    assert "sequence:active" in prov.reasons
    assert "seq:continuation" in prov.reasons


def test_speech_timing_preservation_under_sequence_planning():
    """Verify sequence motion planning preserves exact speech onset and alignment truth."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, speech_anchored_reveal=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    p1 = _make_plan([("First", 0.0, 0.4), ("word", 0.4, 0.8)])
    p2 = _make_plan([("Second", 0.88, 1.2), ("word", 1.2, 1.6)])

    # Sequence planning attaches MotionStylePlans
    planned_plans = plan_motion_sequence([p1, p2], style)
    assert planned_plans[0].motion_style_plan is not None
    assert planned_plans[1].motion_style_plan is not None

    # Run Layer 4 LayoutEngine
    engine = LayoutEngine(video, style, layout)
    states = engine.build_dynamic_states(planned_plans)
    assert len(states) > 0

    # Check timing diagnostics
    diags = engine.timing_diagnostics
    assert len(diags) == 4
    # Exact speech onsets: 0.0, 0.4, 0.88, 1.2
    assert diags[0].aligned_start == 0.0
    assert diags[1].aligned_start == 0.4
    assert diags[2].aligned_start == 0.88
    assert diags[3].aligned_start == 1.2

    # Visual start offsets match perceptual offset (30ms)
    assert abs(diags[0].visual_start - 0.030) < 1e-3
    assert abs(diags[1].visual_start - 0.430) < 1e-3
    assert abs(diags[2].visual_start - 0.910) < 1e-3
    assert abs(diags[3].visual_start - 1.230) < 1e-3


def test_immutable_caption_plan():
    """Verify plan_motion_sequence does NOT mutate the original CaptionPlan objects."""
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    original = _make_plan([("Test", 0.0, 0.5)])
    assert original.motion_style_plan is None

    planned = plan_motion_sequence([original], style)
    assert original.motion_style_plan is None, "Original must not be mutated"
    assert planned[0].motion_style_plan is not None, "New plan must hold MotionStylePlan"


def test_layer4_semantic_isolation():
    """Verify Layer 4 does not perform semantic classification or inspect treatment intents."""
    layout_py = Path("src/_4_layout/layout.py")
    content = layout_py.read_text(encoding="utf-8")
    assert "AnimationProfileId" not in content
    assert "CaptionIntent" not in content
    assert "CaptionTreatmentDirector" not in content


def test_layer4_does_not_mutate_or_recompute_pre_resolved_plan():
    """Verify Layer 4 consumes pre-resolved MotionStylePlan directly without recomputing or mutating."""
    from unittest.mock import patch
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(style_v3=True, speech_anchored_reveal=True),
        LayoutConfig(position="bottom-center-safe"),
    )
    p1 = _make_plan([("Word", 0.0, 0.5)])
    planned = plan_motion_sequence([p1], style)[0]
    original_motion_plan = planned.motion_style_plan
    assert original_motion_plan is not None

    engine = LayoutEngine(video, style, layout)

    # Patch resolve_motion_style_plan to fail if called
    with patch("src._3_creative.motion.motion_style_plan.resolve_motion_style_plan") as mock_res:
        mock_res.side_effect = RuntimeError("Layer 4 must not recompute pre-resolved MotionStylePlan!")
        states = engine.build_dynamic_states([planned])
        assert len(states) > 0
        assert mock_res.call_count == 0, "resolve_motion_style_plan must not be called when motion_style_plan is present"

    # Verify CaptionPlan was not mutated
    assert planned.motion_style_plan is original_motion_plan


def test_motion_contracts_are_strictly_frozen():
    """Verify MotionStylePlan, MotionSequencePlan, MotionTransition, and MotionProvenance are immutable."""
    from dataclasses import FrozenInstanceError
    video = VideoInfo(720, 1280, 30.0, 5.0)
    style, _ = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    plan = _make_plan([("Test", 0.0, 0.5)])
    seq = resolve_motion_sequence_plan([plan], style)

    mp = seq.plans[0]
    tr = seq.transitions[0]
    prov = mp.provenance

    with pytest.raises(FrozenInstanceError):
        object.__setattr__(mp, "caption_enter_duration_ms", 999.0) if False else setattr(mp, "caption_enter_duration_ms", 999.0)

    with pytest.raises(FrozenInstanceError):
        setattr(seq, "reset_count", 999)

    with pytest.raises(FrozenInstanceError):
        setattr(tr, "enter_multiplier", 999.0)

    with pytest.raises(FrozenInstanceError):
        setattr(prov, "sequence_applied", True)
