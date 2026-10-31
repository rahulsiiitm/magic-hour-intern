"""Unit tests for SubtitleMode (NORMAL / CREATIVE) and portrait placement constraints.

Covers:
1. SubtitleMode enum definition and PipelineConfig parsing/default
2. NORMAL_SUBTITLE preset definition, isolation, and body-only properties
3. Geometry & placement anchors: MIDDLE_CENTER_SAFE whitelisting and positioning
4. Portrait candidate restrictions in PlacementPolicyEngine (CREATIVE portrait)
5. Face overlap safety for middle-center-safe
6. NORMAL mode pipeline guard: fixed bottom-center-safe, no smart placement,
   editorial_word_limit=0, category style bypass
7. Top/upper anchor prohibition invariant preserved across all modes
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from magic_hour_subtitles.core.models import (
    Caption,
    ContentCategory,
    FontRole,
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    SubtitleState,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.semantics.phrase_prominence import resolve_phrase_prominence
from magic_hour_subtitles._3_creative.style.content_style_policies import SubtitleMode
from magic_hour_subtitles._3_creative.style.caption_style_presets import (
    apply_caption_style_preset,
    CAPTION_STYLE_PRESETS,
    CaptionStylePresetName,
    FONT_FAMILY_BY_KEY,
    resolve_caption_style_preset,
)
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._4_layout.geometry import (
    BOTTOM_CENTER_SAFE,
    MIDDLE_CENTER_SAFE,
    POSITION_ANCHORS,
)
from magic_hour_subtitles._3_creative.placement.placement_policy import (
    CANDIDATE_ZONES_PROPORTIONAL,
    FORBIDDEN_PRODUCTION_PREFIXES,
    LOWER_CENTER,
    LOWER_LEFT,
    LOWER_RIGHT,
    PORTRAIT_CANDIDATE_ANCHORS,
    PRODUCTION_ANCHOR_WHITELIST,
    V1_CANDIDATE_ANCHORS,
    CaptionContext,
    HardSafetyFilter,
    PlacementArchetype,
    PlacementPolicyConfig,
    PlacementPolicyEngine,
    SceneEvidence,
)


def _make_config(**kwargs) -> PipelineConfig:
    defaults = {
        "input_video": "input.mp4",
        "output_video": "output.mp4",
        "style": StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        "layout": LayoutConfig(),
        "ai_creative": False,
    }
    defaults.update(kwargs)
    return PipelineConfig(**defaults)


# ---------------------------------------------------------------------------
# Test 1: SubtitleMode Enum and PipelineConfig Integration
# ---------------------------------------------------------------------------
def test_subtitle_mode_enum():
    assert SubtitleMode.CREATIVE == "creative"
    assert SubtitleMode.NORMAL == "normal"
    assert issubclass(SubtitleMode, str)


def test_pipeline_config_subtitle_mode():
    # Default is CREATIVE (preserves all backward compatibility)
    cfg_default = _make_config()
    assert cfg_default.subtitle_mode == SubtitleMode.CREATIVE

    # Explicit string normalization to SubtitleMode
    cfg_normal = _make_config(subtitle_mode="normal")
    assert cfg_normal.subtitle_mode == SubtitleMode.NORMAL

    cfg_creative = _make_config(subtitle_mode="creative")
    assert cfg_creative.subtitle_mode == SubtitleMode.CREATIVE

    with pytest.raises(ValueError):
        _make_config(subtitle_mode="invalid_mode")


# ---------------------------------------------------------------------------
# Test 2: Dedicated NORMAL_SUBTITLE Preset Identity
# ---------------------------------------------------------------------------
def test_normal_subtitle_preset_properties():
    assert CaptionStylePresetName.NORMAL_SUBTITLE == "normal-subtitle"
    preset = resolve_caption_style_preset("normal-subtitle")
    assert preset is not None
    assert preset.name == CaptionStylePresetName.NORMAL_SUBTITLE

    # Must have its own identity in registry
    assert CaptionStylePresetName.NORMAL_SUBTITLE in CAPTION_STYLE_PRESETS

    # Bundled Inter SemiBold for clean, neutral delivery that reads on a phone
    assert preset.primary_font == "library_inter_static_inter_24pt_semibold"
    assert preset.hero_font == preset.primary_font
    assert preset.hero_scale == 1.00
    assert preset.max_emphasis_words == 0
    # Fixed phone-readable sizes in both orientations.
    from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
    normal = TEMPLATE_CATALOG["normal-subtitle"]
    assert normal.version == 2
    assert (normal.font_height_ratio, normal.landscape_font_height_ratio) == (.05, .067)


def test_normal_mode_uses_inter_semibold_rather_than_montserrat():
    """Verify NORMAL mode resolves bundled Inter SemiBold and never Montserrat."""
    preset = resolve_caption_style_preset(CaptionStylePresetName.NORMAL_SUBTITLE)
    assert "montserrat" not in preset.primary_font.lower()

    from magic_hour_subtitles._3_creative.style.caption_style_presets import caption_style_preset_metadata
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
    style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC)
    meta = caption_style_preset_metadata(preset, style)
    assert meta["normal_font_family"] == meta["hero_font_family"] == "Inter"
    # Underlying file: Inter 24pt SemiBold (600), the neutral grotesque one step heavier than Medium.
    primary_config = FONT_REGISTRY[preset.primary_font]
    assert primary_config.path.name == "Inter_24pt-SemiBold.ttf"
    assert primary_config.weight == 600


# ---------------------------------------------------------------------------
# Test 3: Geometry & Proportional Candidate Zone
# ---------------------------------------------------------------------------
def test_middle_center_safe_geometry():
    assert MIDDLE_CENTER_SAFE in POSITION_ANCHORS
    assert POSITION_ANCHORS[MIDDLE_CENTER_SAFE] == 0.50

    assert MIDDLE_CENTER_SAFE in CANDIDATE_ZONES_PROPORTIONAL
    zone = CANDIDATE_ZONES_PROPORTIONAL[MIDDLE_CENTER_SAFE]
    x0, y0, x1, y1 = zone
    # Must be horizontally centered and vertically near 0.50
    assert 0.0 < x0 < 0.5
    assert 0.5 < x1 < 1.0
    assert y0 < 0.50 < y1


# ---------------------------------------------------------------------------
# Test 4: Whitelist Logic for middle-center-safe
# ---------------------------------------------------------------------------
def test_middle_center_safe_whitelist_and_forbidden_prefixes():
    # "middle" prefix is still in FORBIDDEN_PRODUCTION_PREFIXES
    assert "middle" in FORBIDDEN_PRODUCTION_PREFIXES

    # middle-center-safe is explicitly whitelisted
    assert MIDDLE_CENTER_SAFE in PRODUCTION_ANCHOR_WHITELIST

    config = PlacementPolicyConfig()
    filter_ = HardSafetyFilter(config)
    empty_evidence = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=None, mean_person_map=None, max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None, dominant_subject_cx=None,
        dominant_subject_cy=None, dominant_subject_area=0.0, detection_confidence=0.8,
        is_portrait=True,
    )

    # Whitelisted middle-center-safe passes prefix check
    is_safe, _ = filter_.evaluate(MIDDLE_CENTER_SAFE, empty_evidence)
    assert is_safe

    # Non-whitelisted middle anchors are still prohibited
    for forbidden in ("middle", "middle-left", "middle-right", "middle-center"):
        is_safe_f, reason = filter_.evaluate(forbidden, empty_evidence)
        assert not is_safe_f
        assert "prohibited" in reason or "unsupported" in reason


# ---------------------------------------------------------------------------
# Test 5: Portrait Candidate Set & Restriction
# ---------------------------------------------------------------------------
def test_portrait_candidate_anchors_definition():
    assert PORTRAIT_CANDIDATE_ANCHORS == (BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE)
    assert LOWER_LEFT not in PORTRAIT_CANDIDATE_ANCHORS
    assert LOWER_RIGHT not in PORTRAIT_CANDIDATE_ANCHORS
    assert LOWER_CENTER not in PORTRAIT_CANDIDATE_ANCHORS


def test_portrait_placement_never_produces_side_anchors():
    engine = PlacementPolicyEngine()

    portrait_evidence = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=np.zeros((10, 10), dtype=np.uint8),
        mean_person_map=np.zeros((10, 10), dtype=np.float32),
        max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None,
        dominant_subject_cx=0.80, dominant_subject_cy=0.50,
        dominant_subject_area=0.10, detection_confidence=0.9,
        is_portrait=True,
    )

    context = CaptionContext(
        caption_id=1, text="Test", start=0.0, end=1.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
    )

    decision = engine.decide(
        context,
        portrait_evidence,
        ContentCategory.PODCAST_INTERVIEW,
    )

    # In portrait, candidate pool is strictly (BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE)
    assert decision.selected_anchor in PORTRAIT_CANDIDATE_ANCHORS
    assert decision.selected_anchor not in (LOWER_LEFT, LOWER_RIGHT, LOWER_CENTER)


def test_landscape_placement_preserves_side_aware_candidates():
    engine = PlacementPolicyEngine()

    landscape_evidence = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=np.zeros((100, 100), dtype=np.uint8),
        mean_person_map=np.zeros((100, 100), dtype=np.float32),
        max_head_map=None,
        mean_clutter_map=None, mean_motion_map=None,
        dominant_subject_cx=0.80, dominant_subject_cy=0.60,
        dominant_subject_area=0.15, detection_confidence=0.95,
        is_portrait=False,
    )

    context = CaptionContext(
        caption_id=1, text="Test", start=0.0, end=1.0, words=[],
        estimated_width_ratio=0.35, estimated_height_ratio=0.05,
    )

    decision = engine.decide(
        context,
        landscape_evidence,
        ContentCategory.PODCAST_INTERVIEW,
    )

    # In landscape with speaker on right (cx=0.80), opposing side is lower-left
    assert decision.selected_anchor in (LOWER_LEFT, BOTTOM_CENTER_SAFE)


# ---------------------------------------------------------------------------
# Test 6: Face Safety for middle-center-safe
# ---------------------------------------------------------------------------
def test_middle_center_safe_face_overlap_rejection():
    config = PlacementPolicyConfig(max_face_overlap=0.05)
    filter_ = HardSafetyFilter(config)

    # Create a 100x100 head map with a face squarely in the center band: y: 45..55, x: 40..60
    # CANDIDATE_ZONES_PROPORTIONAL[MIDDLE_CENTER_SAFE] is (0.15, 0.44, 0.85, 0.56)
    head_map = np.zeros((100, 100), dtype=np.uint8)
    head_map[45:55, 40:60] = 255

    evidence_center_face = SceneEvidence(
        start_time=0.0, end_time=1.0, scene_cut=False, sampled_frame_count=1,
        max_person_map=head_map, mean_person_map=head_map.astype(np.float32),
        max_head_map=head_map, mean_clutter_map=None, mean_motion_map=None,
        dominant_subject_cx=0.50, dominant_subject_cy=0.50, dominant_subject_area=0.10,
        detection_confidence=0.9, is_portrait=True,
    )

    # middle-center-safe MUST be rejected due to face overlap
    is_safe_mid, reason = filter_.evaluate(MIDDLE_CENTER_SAFE, evidence_center_face)
    assert not is_safe_mid
    assert "severe_face_overlap" in reason

    # bottom-center-safe is outside the center face region and survives
    is_safe_bc, _ = filter_.evaluate(BOTTOM_CENTER_SAFE, evidence_center_face)
    assert is_safe_bc


# ---------------------------------------------------------------------------
# Test 7: Pipeline NORMAL Mode Guard
# ---------------------------------------------------------------------------
@patch("magic_hour_subtitles.pipeline.compose")
@patch("magic_hour_subtitles.pipeline.LayoutEngine")
@patch("magic_hour_subtitles.pipeline.align_words")
@patch("magic_hour_subtitles.pipeline.transcribe")
@patch("magic_hour_subtitles.pipeline.extract_audio")
def test_pipeline_normal_mode_bypasses_creative_routing(
    extract_audio, transcribe, align_words, layout_engine, compose, tmp_path
):
    """Verify that in NORMAL mode, pipeline forces bottom-center-safe,
    suppresses editorial_word_limit to 0, and applies NORMAL_SUBTITLE preset."""
    from magic_hour_subtitles.pipeline import run_pipeline

    input_path = tmp_path / "in.mp4"
    output_path = tmp_path / "out.mp4"
    input_path.write_bytes(b"dummy video")
    extract_audio.side_effect = lambda _in, out: Path(out).write_bytes(b"audio")
    words = [Word("hello", 0.0, 0.5)]
    transcribe.return_value = words
    align_words.return_value = words
    layout_engine.return_value.build_states.return_value = [
        SubtitleState(start=0.0, end=0.5)
    ]
    layout_engine.return_value.build_dynamic_states.return_value = [
        SubtitleState(start=0.0, end=0.5)
    ]

    config = _make_config(
        input_video=input_path,
        output_video=output_path,
        subtitle_mode="normal",
        smart_placement=True,
        content_category=ContentCategory.PODCAST_INTERVIEW,
    )
    video_info = VideoInfo(1080, 1920, 30.0, 1.0)
    run_pipeline(config, video_info=video_info)

    # Check layout engine call
    layout_engine.assert_called_once()
    call_args = layout_engine.call_args[0]
    called_style = call_args[1]
    called_layout = call_args[2]

    # 1. Fixed bottom-center-safe placement
    assert called_layout.position == BOTTOM_CENTER_SAFE

    # 2. Editorial word limit is 0 (no creative role promotion)
    assert called_style.editorial_word_limit == 0


# ---------------------------------------------------------------------------
# Test 8: Explicit NORMAL-Mode Regression for Prominence Spans
# ---------------------------------------------------------------------------
def test_normal_mode_caption_plan_with_primary_span_renders_body_only():
    """Verify that a CaptionPlan containing primary_span still renders all words
    using NORMAL/body typography in NORMAL mode (FontRole.PRIMARY, no hero promotion)."""
    words = [
        Word(w, i * 0.35, (i + 1) * 0.35, aligned_start=i * 0.35, aligned_end=(i + 1) * 0.35)
        for i, w in enumerate("We tested the new RTX 5090 today".split())
    ]
    caption = Caption(words)
    base_plan = analyze_captions([caption])[0]
    plan = resolve_phrase_prominence([base_plan], category=ContentCategory.PRODUCT_TECH)[0]
    assert plan.primary_span == (4, 5)

    # In NORMAL mode, preset is NORMAL_SUBTITLE and editorial_word_limit is forced to 0
    video = VideoInfo(1080, 1920, 30.0, 3.0)
    layout = LayoutConfig(position=BOTTOM_CENTER_SAFE, max_lines=2)
    preset = resolve_caption_style_preset(CaptionStylePresetName.NORMAL_SUBTITLE)
    base_style, base_layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout)
    style = apply_caption_style_preset(base_style, preset)
    style = replace(style, editorial_word_limit=0)

    engine = LayoutEngine(video, style, base_layout)
    states = engine.build_dynamic_states([plan])

    for state in states:
        for rw in state.rendered_words:
            assert rw.font_role == FontRole.PRIMARY, f"Word '{rw.text}' should have FontRole.PRIMARY, got {rw.font_role}"
            assert rw.scale == 1.0 or rw.scale <= 1.0

    # Ensure actual rendering succeeds without error
    renderer = SubtitleRenderer(video, style)
    rendered_image = renderer.render(states[-1])
    assert rendered_image.size == (1080, 1920)


def test_normal_mode_caption_plan_with_keyword_spans_renders_body_only():
    """Verify that a CaptionPlan containing keyword_spans still renders all words
    using NORMAL/body typography in NORMAL mode (FontRole.PRIMARY, no secondary accent)."""
    words = [
        Word(w, i * 0.35, (i + 1) * 0.35, aligned_start=i * 0.35, aligned_end=(i + 1) * 0.35)
        for i, w in enumerate("The remarkable OLED display and incredible battery life".split())
    ]
    caption = Caption(words)
    base_plan = analyze_captions([caption])[0]
    plan = resolve_phrase_prominence([base_plan], category=ContentCategory.PRODUCT_TECH)[0]
    # Ensure keyword_spans or keyword_indices exist on the plan
    assert plan.keyword_spans or plan.keyword_indices

    video = VideoInfo(1080, 1920, 30.0, 3.0)
    layout = LayoutConfig(position=BOTTOM_CENTER_SAFE, max_lines=2)
    preset = resolve_caption_style_preset(CaptionStylePresetName.NORMAL_SUBTITLE)
    base_style, base_layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout)
    style = apply_caption_style_preset(base_style, preset)
    style = replace(style, editorial_word_limit=0)

    engine = LayoutEngine(video, style, base_layout)
    states = engine.build_dynamic_states([plan])

    for state in states:
        for rw in state.rendered_words:
            assert rw.font_role == FontRole.PRIMARY, f"Word '{rw.text}' should have FontRole.PRIMARY, got {rw.font_role}"
            assert rw.scale == 1.0 or rw.scale <= 1.0

    renderer = SubtitleRenderer(video, style)
    rendered_image = renderer.render(states[-1])
    assert rendered_image.size == (1080, 1920)


def test_normal_mode_occupancy_escape():
    """Verify that in NORMAL mode, a high-confidence FORBIDDEN collision triggers
    an emergency escape to middle-center-safe while retaining body-only styling."""
    from magic_hour_subtitles._1_understanding.occupancy.track import (
        OccupancyClass,
        OccupancyRegion,
        OccupancyTrack,
        SCHEMA_VERSION,
        make_evidence,
    )
    from magic_hour_subtitles._3_creative.placement.placement import plan_normal_mode_placements

    words = [
        Word(w, i * 0.4, (i + 1) * 0.4, aligned_start=i * 0.4, aligned_end=(i + 1) * 0.4)
        for i, w in enumerate("This is a critical broadcast update".split())
    ]
    caption = Caption(words)
    plan = analyze_captions([caption])[0]

    video = VideoInfo(1080, 1920, 30.0, 5.0)
    layout = LayoutConfig(position=BOTTOM_CENTER_SAFE, max_lines=2)
    preset = resolve_caption_style_preset(CaptionStylePresetName.NORMAL_SUBTITLE)
    base_style, base_layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout)
    style = apply_caption_style_preset(base_style, preset)
    style = replace(style, editorial_word_limit=0)
    engine = LayoutEngine(video, style, base_layout)

    # Modal covering bottom-center-safe
    modal = OccupancyRegion(
        rect=(0.15, 0.75, 0.85, 0.98),
        kind="modal",
        cls=OccupancyClass.FORBIDDEN,
        confidence=0.92,
        t_start=0.0,
        t_end=4.0,
        detector_id="transient_card.v1",
        evidence=make_evidence(),
    )
    track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(modal,))

    placements = plan_normal_mode_placements([plan], video, base_layout, engine, occupancy_track=track)

    assert len(placements) == 1
    p = placements[0]
    assert p.placement.name == MIDDLE_CENTER_SAFE
    assert p.fallback_reason == "normal_mode_forbidden_escape"
    assert p.safety_override is True
    assert p.degraded is False

    # Verify states built from this placement retain FontRole.PRIMARY and body-only rendering
    states = engine.build_dynamic_states([plan], placements)
    for state in states:
        for rw in state.rendered_words:
            assert rw.font_role == FontRole.PRIMARY
            assert rw.scale == 1.0 or rw.scale <= 1.0
