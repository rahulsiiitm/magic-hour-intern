"""Unit tests for Layer 3 Placement Policy System."""

from __future__ import annotations

import numpy as np
import pytest

from magic_hour_subtitles.core.models import ContentCategory, FrameAnalysis, LayoutConfig, VideoInfo, Word
from magic_hour_subtitles._3_creative import (
    BOTTOM_CENTER_SAFE,
    LOWER_CENTER,
    LOWER_LEFT,
    LOWER_RIGHT,
    V1_CANDIDATE_ANCHORS,
    AestheticScorer,
    CaptionContext,
    EvidenceAggregator,
    HardSafetyFilter,
    PlacementArchetype,
    PlacementDecision,
    PlacementPolicyConfig,
    PlacementPolicyEngine,
    SceneEvidence,
    resolve_anchor_to_placement,
    resolve_placement_archetype,
)


# ---------------------------------------------------------------------------
# Test 1: Category -> Archetype Mapping
# ---------------------------------------------------------------------------
def test_category_mapping():
    assert resolve_placement_archetype(ContentCategory.PODCAST_INTERVIEW) == PlacementArchetype.DIALOGUE_SIDE_AWARE
    assert resolve_placement_archetype("podcast") == PlacementArchetype.DIALOGUE_SIDE_AWARE
    assert resolve_placement_archetype("interview") == PlacementArchetype.DIALOGUE_SIDE_AWARE

    assert resolve_placement_archetype(ContentCategory.TALKING_HEAD) == PlacementArchetype.BOTTOM_EDITORIAL
    assert resolve_placement_archetype(ContentCategory.SOCIAL_ENTERTAINMENT) == PlacementArchetype.BOTTOM_EDITORIAL
    assert resolve_placement_archetype("reel") == PlacementArchetype.BOTTOM_EDITORIAL

    assert resolve_placement_archetype(ContentCategory.PRODUCT_TECH) == PlacementArchetype.SUBJECT_OPPOSING
    assert resolve_placement_archetype("product-promo") == PlacementArchetype.SUBJECT_OPPOSING

    # Crucial User Requirement: OTHER / UNKNOWN must map to DEFAULT_SAFE
    assert resolve_placement_archetype(ContentCategory.OTHER) == PlacementArchetype.DEFAULT_SAFE
    assert resolve_placement_archetype("unknown") == PlacementArchetype.DEFAULT_SAFE
    assert resolve_placement_archetype(None) == PlacementArchetype.DEFAULT_SAFE


# ---------------------------------------------------------------------------
# Test 2: Conservative Vocabulary & Top-Anchor Invariant
# ---------------------------------------------------------------------------
def test_conservative_vocabulary_and_top_anchor_prohibition():
    assert set(V1_CANDIDATE_ANCHORS) == {
        "bottom-center-safe",
        "lower-left",
        "lower-right",
        "lower-center",
    }
    config = PlacementPolicyConfig()
    filter_ = HardSafetyFilter(config)
    empty_evidence = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=None, mean_person_map=None, max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=None,
        dominant_subject_cy=None, dominant_subject_area=0.0, detection_confidence=0.8,
        is_portrait=True,
    )

    # All top/upper variations must be hard rejected
    for forbidden in ("top", "top-center", "upper", "upper-left", "middle-left", "center"):
        is_safe, reason = filter_.evaluate(forbidden, empty_evidence)
        assert not is_safe
        assert "prohibited" in reason or "unsupported" in reason


# ---------------------------------------------------------------------------
# Test 3: Hard Safety Rejection (Face & Subject Overlap)
# ---------------------------------------------------------------------------
def test_hard_safety_face_and_subject_overlap():
    config = PlacementPolicyConfig(max_face_overlap=0.05, max_subject_overlap=0.20)
    filter_ = HardSafetyFilter(config)

    # Create a dummy 100x100 head map with a face strictly in lower-left margin (x: 5..14, y: 70..82)
    # This falls inside LOWER_LEFT (x: 5..45) and outside BOTTOM_CENTER_SAFE (x: 15..85)
    head_map = np.zeros((100, 100), dtype=np.uint8)
    head_map[70:82, 5:14] = 255

    evidence_with_face = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=head_map, mean_person_map=head_map.astype(np.float32),
        max_head_map=head_map, mean_clutter_map=None, mean_motion_map=None,
        dominant_subject_cx=0.10, dominant_subject_cy=0.75, dominant_subject_area=0.05,
        detection_confidence=0.9, is_portrait=False,
    )

    # lower-left should be rejected due to face overlap
    is_safe, reason = filter_.evaluate(LOWER_LEFT, evidence_with_face)
    assert not is_safe
    assert "severe_face_overlap" in reason

    # bottom-center-safe should be safe
    is_safe_bc, _ = filter_.evaluate(BOTTOM_CENTER_SAFE, evidence_with_face)
    assert is_safe_bc


# ---------------------------------------------------------------------------
# Test 4: Dialogue Side-Aware Aesthetic Preference
# ---------------------------------------------------------------------------
def test_dialogue_side_aware_aesthetic_preference():
    config = PlacementPolicyConfig()
    scorer = AestheticScorer(config)

    # Subject on the right side (cx = 0.70)
    evidence_right_speaker = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=np.ones((10, 10), dtype=np.uint8),
        mean_person_map=np.ones((10, 10), dtype=np.float32),
        max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=0.70,
        dominant_subject_cy=0.50, dominant_subject_area=0.25, detection_confidence=0.9,
        is_portrait=True,
    )
    context = CaptionContext(
        caption_id=1, text="Hello world", start=0.0, end=1.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
    )

    score_left = scorer.score(LOWER_LEFT, evidence_right_speaker, PlacementArchetype.DIALOGUE_SIDE_AWARE, context)
    score_right = scorer.score(LOWER_RIGHT, evidence_right_speaker, PlacementArchetype.DIALOGUE_SIDE_AWARE, context)

    # Score for LOWER_LEFT must be significantly higher than LOWER_RIGHT
    assert score_left > score_right + 0.30


# ---------------------------------------------------------------------------
# Test 5: Continuity and Hysteresis
# ---------------------------------------------------------------------------
def test_continuity_hysteresis_and_unsafe_escape():
    engine = PlacementPolicyEngine()

    dummy_person = np.ones((10, 10), dtype=np.uint8)
    evidence = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=dummy_person, mean_person_map=dummy_person.astype(np.float32),
        max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=0.70,
        dominant_subject_cy=0.50, dominant_subject_area=0.25, detection_confidence=0.9,
        is_portrait=False,
    )

    # 1. Initial selection
    c1 = CaptionContext(
        caption_id=1, text="First caption", start=0.0, end=1.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
    )
    d1 = engine.decide(c1, evidence, ContentCategory.PODCAST_INTERVIEW)
    assert d1.selected_anchor == LOWER_LEFT
    assert d1.reason == "initial_selection"

    # 2. Minor fluctuation in second caption (no cut, same shot)
    # Even if bottom-center-safe improves slightly, hysteresis must hold lower-left
    c2 = CaptionContext(
        caption_id=2, text="Second caption", start=1.0, end=2.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
        previous_decision=d1,
    )
    d2 = engine.decide(c2, evidence, ContentCategory.PODCAST_INTERVIEW)
    assert d2.selected_anchor == LOWER_LEFT
    assert d2.reason == "continuity_retained"
    assert not d2.switched_anchor

    # 3. Unsafe Escape: lower-left suddenly blocked by face
    head_map = np.zeros((100, 100), dtype=np.uint8)
    head_map[68:85, 5:45] = 255  # covers lower-left
    evidence_blocked = SceneEvidence(
        start_time=2.0, end_time=3.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=head_map, mean_person_map=head_map.astype(np.float32),
        max_head_map=head_map, mean_clutter_map=None, mean_motion_map=None,
        dominant_subject_cx=0.25, dominant_subject_cy=0.75, dominant_subject_area=0.25,
        detection_confidence=0.9, is_portrait=False,
    )
    c3 = CaptionContext(
        caption_id=3, text="Third caption", start=2.0, end=3.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
        previous_decision=d2,
    )
    d3 = engine.decide(c3, evidence_blocked, ContentCategory.PODCAST_INTERVIEW)
    # Must immediately switch away from LOWER_LEFT without waiting
    assert d3.selected_anchor != LOWER_LEFT
    assert d3.switched_anchor
    assert d3.switch_type == "safety_escape"


# ---------------------------------------------------------------------------
# Test 6: Low Confidence Fallback to DEFAULT_SAFE
# ---------------------------------------------------------------------------
def test_low_confidence_fallback():
    engine = PlacementPolicyEngine()

    # Evidence with 0 detection confidence
    empty_evidence = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=0,
        max_person_map=None, mean_person_map=None, max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=None,
        dominant_subject_cy=None, dominant_subject_area=0.0, detection_confidence=0.0,
        is_portrait=True,
    )
    context = CaptionContext(
        caption_id=1, text="Test", start=0.0, end=1.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
    )

    decision = engine.decide(context, empty_evidence, ContentCategory.PODCAST_INTERVIEW)
    assert decision.selected_anchor == BOTTOM_CENTER_SAFE
    assert decision.confidence == "LOW"
    assert "fallback" in decision.reason


# ---------------------------------------------------------------------------
# Test 7: Layout Geometry Resolution Boundary
# ---------------------------------------------------------------------------
def test_resolve_anchor_to_placement():
    video = VideoInfo(width=1080, height=1920, fps=30.0, duration=10.0)
    layout = LayoutConfig(margin_x=80, margin_y=120)
    caption_size = (400, 100)

    # 1. bottom-center-safe
    p_bc = resolve_anchor_to_placement(BOTTOM_CENTER_SAFE, caption_size, video, layout)
    assert p_bc.name == BOTTOM_CENTER_SAFE
    assert p_bc.width == 400
    assert p_bc.height == 100
    assert p_bc.x == (1080 - 400) // 2  # 340
    assert p_bc.y == 1920 - 120 - 100    # 1700

    # 2. lower-left
    p_ll = resolve_anchor_to_placement(LOWER_LEFT, caption_size, video, layout)
    assert p_ll.name == LOWER_LEFT
    assert p_ll.x == 80                  # left margin
    assert p_ll.y == round(1920 * 0.72 - 50)  # 1332

    # 3. lower-right
    p_lr = resolve_anchor_to_placement(LOWER_RIGHT, caption_size, video, layout)
    assert p_lr.name == LOWER_RIGHT
    assert p_lr.x == 1080 - 80 - 400     # 600
    assert p_lr.y == round(1920 * 0.72 - 50)  # 1332


# ---------------------------------------------------------------------------
# Test 8: Pipeline Opt-in Routing for Layer 3 Placement
# ---------------------------------------------------------------------------
def test_pipeline_layer3_placement_routing(tmp_path):
    from unittest.mock import patch
    from magic_hour_subtitles._1_understanding.analysis_cache import build_analysis_manifest
    from magic_hour_subtitles.core.models import PipelineConfig, StyleConfig, Word
    from magic_hour_subtitles.pipeline import run_pipeline

    video = VideoInfo(width=720, height=1280, fps=30.0, duration=2.0)
    words = [Word("test", 0.1, 0.5), Word("video", 0.6, 1.0)]
    source = tmp_path / "in.mp4"
    source.write_bytes(b"dummy")
    output = tmp_path / "out.mp4"

    def analyze_empty(analyzer, path, info):
        analyzer.analysis_manifest = build_analysis_manifest(path, info, analyzer.config)
        return []

    # 1. With layer3_placement=True
    cfg_l3 = PipelineConfig(
        source, output, StyleConfig(), LayoutConfig(),
        smart_placement=True, layer3_placement=True,
        content_category=ContentCategory.PRODUCT_TECH,
    )
    diagnostics = []
    with patch("magic_hour_subtitles.pipeline.extract_audio"), \
         patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
         patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
         patch("magic_hour_subtitles.pipeline.VisionAnalyzer.analyze", autospec=True, side_effect=analyze_empty), \
         patch("magic_hour_subtitles.pipeline.compose"):
        run_pipeline(cfg_l3, video_info=video, diagnostics_callback=diagnostics.append)
    assert len(diagnostics) == 1
    assert diagnostics[0].creative_diagnostics.get("planner_type", "").startswith("layer3-")

    # 2. With default layer3_placement=False, retains production general planner
    cfg_default = PipelineConfig(
        source, output, StyleConfig(), LayoutConfig(),
        smart_placement=True, layer3_placement=False,
        content_category=ContentCategory.PRODUCT_TECH,
    )
    diagnostics_default = []
    with patch("magic_hour_subtitles.pipeline.extract_audio"), \
         patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
         patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
         patch("magic_hour_subtitles.pipeline.VisionAnalyzer.analyze", autospec=True, side_effect=analyze_empty), \
         patch("magic_hour_subtitles.pipeline.compose"):
        run_pipeline(cfg_default, video_info=video, diagnostics_callback=diagnostics_default.append)
    assert len(diagnostics_default) == 1
    assert diagnostics_default[0].creative_diagnostics.get("planner_type") == "general"


# ---------------------------------------------------------------------------
# Test 9: Subject Opposing Aesthetic Preference & Product Penalty
# ---------------------------------------------------------------------------
def test_subject_opposing_product_penalty_and_opposing_preference():
    scorer = AestheticScorer(PlacementPolicyConfig())

    # Product on the right side (dominant_product_cx = 0.75)
    evidence_product_right = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=None, mean_person_map=None, max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=0.30,
        dominant_subject_cy=0.50, dominant_subject_area=0.15, detection_confidence=0.9,
        is_portrait=False,
        dominant_product_cx=0.75, dominant_product_cy=0.60, dominant_product_area=0.25,
    )
    context = CaptionContext(
        caption_id=1, text="Product review", start=0.0, end=1.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
    )

    score_left = scorer.score(LOWER_LEFT, evidence_product_right, PlacementArchetype.SUBJECT_OPPOSING, context)
    score_right = scorer.score(LOWER_RIGHT, evidence_product_right, PlacementArchetype.SUBJECT_OPPOSING, context)

    # LOWER_LEFT must score much higher than LOWER_RIGHT when product is on the right
    assert score_left > score_right + 0.50


# ---------------------------------------------------------------------------
# Test 10: Product Hard Safety Only on Severe Overlap with Dominant Product
# ---------------------------------------------------------------------------
def test_product_hard_safety_thresholds():
    filter_ = HardSafetyFilter(PlacementPolicyConfig())

    # 1. Product with 0.10 area (not dominant): moderate overlap must NOT hard-reject
    product_map = np.zeros((100, 100), dtype=np.uint8)
    product_map[68:84, 5:45] = 255  # covers lower-left
    evidence_small_product = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=None, mean_person_map=None, max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=None,
        dominant_subject_cy=None, dominant_subject_area=0.0, detection_confidence=0.9,
        is_portrait=False,
        max_product_map=product_map, dominant_product_area=0.10, dominant_product_cx=0.25,
    )
    is_safe, _ = filter_.evaluate(LOWER_LEFT, evidence_small_product, PlacementArchetype.SUBJECT_OPPOSING)
    assert is_safe, "Moderate/small product overlap should be handled by aesthetic scoring, not hard rejected"

    # 2. Dominant product (area 0.30) with severe overlap (> 0.65) MUST hard-reject
    evidence_dominant_product = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=None, mean_person_map=None, max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=None,
        dominant_subject_cy=None, dominant_subject_area=0.0, detection_confidence=0.9,
        is_portrait=False,
        max_product_map=product_map, dominant_product_area=0.30, dominant_product_cx=0.25,
    )
    is_safe_dom, reason = filter_.evaluate(LOWER_LEFT, evidence_dominant_product, PlacementArchetype.SUBJECT_OPPOSING)
    assert not is_safe_dom
    assert "severe_product_overlap" in reason


# ---------------------------------------------------------------------------
# Test 11: Continuous Normalized Box Collision Measurement
# ---------------------------------------------------------------------------
def test_measure_continuous_box_collision():
    from magic_hour_subtitles._3_creative import measure_continuous_box_collision

    cand_box = (0.10, 0.70, 0.40, 0.85)  # w: 0.30, h: 0.15, area: 0.045
    gt_face = [(0.20, 0.75, 0.30, 0.80)]  # w: 0.10, h: 0.05, inter: 0.005, overlap: 0.005/0.045 = 0.111

    collided, overlap = measure_continuous_box_collision(cand_box, gt_face, collision_threshold=0.05)
    assert collided
    assert abs(overlap - (0.005 / 0.045)) < 1e-4

    # Non-overlapping box
    gt_distant = [(0.60, 0.10, 0.80, 0.30)]
    collided_dist, overlap_dist = measure_continuous_box_collision(cand_box, gt_distant, collision_threshold=0.05)
    assert not collided_dist
    assert overlap_dist == 0.0



