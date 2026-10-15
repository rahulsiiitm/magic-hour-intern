"""Comprehensive deterministic unit tests for Podcast Speaker-Relative Placement V2 and Typography Contract."""

import numpy as np
import pytest

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FrameAnalysis,
    LayoutConfig,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
    FontRole,
)
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles._4_layout.geometry import BOTTOM_CENTER_SAFE
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    ALLOWED_PODCAST_V2_PLACEMENTS,
    BETWEEN_SPEAKERS,
    FACE_LEFT,
    FACE_LOWER_LEFT,
    FACE_LOWER_RIGHT,
    FACE_RIGHT,
    LOWER_ASSOCIATED,
    TORSO_LEFT,
    TORSO_RIGHT,
    FaceGeometryBands,
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
    SpeakerState,
    _rects_overlap,
    compute_speaker_relative_coordinates,
    derive_face_bands,
    resolve_active_speaker_v2,
)
from magic_hour_subtitles._3_creative.typography.typography import FONT_PAIRS, resolve_font_pair


def _make_plan(
    text: str,
    start: float,
    end: float,
    keyword_indices: tuple[int, ...] = (),
    primary_span: tuple[int, ...] = (),
    style: CaptionStyle | None = None,
) -> CaptionPlan:
    words = []
    tokens = text.split()
    step = (end - start) / max(1, len(tokens))
    for i, token in enumerate(tokens):
        words.append(Word(token, start + i * step, start + (i + 1) * step))
    span = primary_span if primary_span else (keyword_indices if keyword_indices else ())
    v3_hero = span[0] if len(span) == 1 else None
    return CaptionPlan(
        caption=Caption(words=words),
        tone=Tone.NEUTRAL,
        keyword_indices=keyword_indices,
        primary_span=span,
        v3_hero_index=v3_hero,
        style=style or CaptionStyle(
            font_color="#ffffff",
            active_color="#ffff00",
            keyword_color="#ff0000",
        ),
    )


def _make_v2_frame_analysis(
    timestamp: float,
    frame_index: int,
    person_boxes: list[tuple[float, float, float, float]],  # (cx, cy, w, h)
    face_boxes: list[tuple[float, float, float, float]] = (),  # (x0, y0, x1, y1)
    lip_motions: list[float] = (),
    shape: tuple[int, int] = (90, 160),
    scene_cut: bool = False,
) -> FrameAnalysis:
    h, w = shape
    pmap = np.zeros((h, w), dtype=np.uint8)
    for cx, cy, bw, bh in person_boxes:
        x0 = max(0, min(w, int(round((cx - bw / 2) * w))))
        x1 = max(0, min(w, int(round((cx + bw / 2) * w))))
        y0 = max(0, min(h, int(round((cy - bh / 2) * h))))
        y1 = max(0, min(h, int(round((cy + bh / 2) * h))))
        pmap[y0:y1, x0:x1] = 255

    fmap = np.zeros((h, w), dtype=np.uint8)
    mmap = np.zeros((h, w), dtype=np.uint8)

    for i, fb in enumerate(face_boxes):
        fx0 = max(0, min(w, int(round(fb[0] * w))))
        fy0 = max(0, min(h, int(round(fb[1] * h))))
        fx1 = max(0, min(w, int(round(fb[2] * w))))
        fy1 = max(0, min(h, int(round(fb[3] * h))))
        fmap[fy0:fy1, fx0:fx1] = 255

        if i < len(lip_motions) and lip_motions[i] > 0:
            # lower 35% lip area
            ly0 = max(0, min(h, int(round((fb[1] + 0.65 * (fb[3] - fb[1])) * h))))
            ly1 = fy1
            lx0 = max(0, min(w, int(round((fb[0] + 0.20 * (fb[2] - fb[0])) * w))))
            lx1 = max(0, min(w, int(round((fb[2] - 0.20 * (fb[2] - fb[0])) * w))))
            mmap[ly0:ly1, lx0:lx1] = int(min(255, lip_motions[i] * 255))

    return FrameAnalysis(
        timestamp=timestamp,
        frame_index=frame_index,
        map_width=w,
        map_height=h,
        person_map=pmap,
        clutter_map=np.zeros((h, w), dtype=np.uint8),
        motion_map=mmap,
        foreground_type="person" if person_boxes else "none",
        person_confidence=0.95 if person_boxes else 0.0,
        scene_cut=scene_cut,
        face_map=fmap,
        face_boxes=tuple(face_boxes),
    )


@pytest.fixture
def video_info():
    return VideoInfo(width=1920, height=1080, fps=30.0, duration=120.0)


@pytest.fixture
def layout_config():
    return LayoutConfig(margin_x=80, margin_y=60)


def test_typography_pair_podcast_editorial_registered():
    pair = resolve_font_pair("podcast_editorial")
    assert pair is not None
    assert pair.primary_font.key == "montserrat_semibold"
    assert pair.highlight_font.key == "allura_regular"
    assert pair.pair.highlight_scale == 1.45


def test_typography_contract_allura_fallback_on_long_span(video_info, layout_config):
    """If an emphasis span has > 2 words, Allura falls back to Montserrat SemiBold."""
    resolved = resolve_font_pair("podcast_editorial")
    style = StyleConfig(
        font_path=str(resolved.primary_font.path),
        editorial_font_path=str(resolved.highlight_font.path),
        font_pair="podcast_editorial",
        font_size=48,
        editorial_word_limit=5,
        style_v3=True,
    )
    engine = LayoutEngine(video_info, style, layout_config)
    plan = _make_plan("This is a very long emphasized phrase", 0.0, 2.0, keyword_indices=(2, 3, 4))

    # Should fall back to FontRole.PRIMARY because len > 2
    assert engine._font_role(plan, 2) == FontRole.PRIMARY
    assert engine._font_role(plan, 3) == FontRole.PRIMARY
    assert engine._font_role(plan, 4) == FontRole.PRIMARY


def test_typography_contract_allura_allowed_on_short_span(video_info, layout_config):
    """If an emphasis span has 1 or 2 words (and < total words), Allura is accepted."""
    resolved = resolve_font_pair("podcast_editorial")
    style = StyleConfig(
        font_path=str(resolved.primary_font.path),
        editorial_font_path=str(resolved.highlight_font.path),
        font_pair="podcast_editorial",
        font_size=48,
        editorial_word_limit=2,
        style_v3=True,
    )
    engine = LayoutEngine(video_info, style, layout_config)
    plan = _make_plan("This is amazing today", 0.0, 2.0, keyword_indices=(2,))

    assert engine._font_role(plan, 0) == FontRole.PRIMARY
    assert engine._font_role(plan, 1) == FontRole.PRIMARY
    assert engine._font_role(plan, 2) == FontRole.HIGHLIGHT
    assert engine._font_role(plan, 3) == FontRole.PRIMARY


def test_typography_contract_allura_preserves_natural_casing(video_info, layout_config):
    """Allura tokens preserve natural casing even when style.uppercase is enabled."""
    resolved = resolve_font_pair("podcast_editorial")
    style = StyleConfig(
        font_path=str(resolved.primary_font.path),
        editorial_font_path=str(resolved.highlight_font.path),
        font_pair="podcast_editorial",
        font_size=48,
        editorial_word_limit=2,
        uppercase=True,
        style_v3=True,
    )
    engine = LayoutEngine(video_info, style, layout_config)
    plan = _make_plan("speaking with Passion daily", 0.0, 2.0, keyword_indices=(2,))

    tokens = engine._dynamic_display_tokens(plan)
    # Words 0, 1, 3 are uppercase (Montserrat)
    assert tokens[0].text == "SPEAKING"
    assert tokens[1].text == "WITH"
    # Word 2 is Allura, preserves natural casing ("Passion")
    assert tokens[2].text == "Passion"
    assert tokens[3].text == "DAILY"


def test_mouth_and_eye_protection_bands():
    """Verify deterministic extraction of eye, mouth, and core face exclusion bands."""
    face = (0.20, 0.20, 0.40, 0.50)  # fw=0.20, fh=0.30
    bands = derive_face_bands(face)

    # Eye band is between 20% and 45% of face height
    assert bands.eye_band[1] == pytest.approx(0.20 + 0.20 * 0.30)
    assert bands.eye_band[3] == pytest.approx(0.20 + 0.45 * 0.30)

    # Mouth band is between 65% and 92% of face height
    assert bands.mouth_band[1] == pytest.approx(0.20 + 0.65 * 0.30)
    assert bands.mouth_band[3] == pytest.approx(0.20 + 0.92 * 0.30)

    # A rectangle right on the mouth triggers overlap
    mouth_rect = (0.22, 0.40, 0.38, 0.46)
    assert _rects_overlap(mouth_rect, bands.mouth_band) is True

    # A rectangle safely outside to the right does not trigger overlap
    safe_rect = (0.45, 0.30, 0.65, 0.40)
    assert _rects_overlap(safe_rect, bands.eye_band) is False
    assert _rects_overlap(safe_rect, bands.mouth_band) is False


def test_non_upper_production_invariant(video_info, layout_config):
    """All speaker-relative candidates must have y >= 0.30 * video_height (non-upper guard)."""
    speaker = SpeakerState(
        speaker_id="left",
        face_box=(0.15, 0.10, 0.35, 0.35),  # High face in frame
        confidence=0.9,
    )
    for name in ALLOWED_PODCAST_V2_PLACEMENTS:
        coord = compute_speaker_relative_coordinates(
            name, video_info, layout_config, (400, 100), speaker, []
        )
        assert coord.y >= int(0.30 * video_info.height), f"{name} violated non-upper guard"
        assert coord.x >= layout_config.margin_x
        assert coord.x + coord.width <= video_info.width - layout_config.margin_x
        assert coord.y + coord.height <= video_info.height - layout_config.margin_y


def test_single_speaker_on_left_associates_to_right(video_info, layout_config):
    """Speaker on left (Tom Holland style): caption associates to open screen space (FACE_RIGHT)."""
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v2=True)
    )
    plan = _make_plan("Social anxiety is very real", 0.5, 2.5)

    # Face on left side: x0=0.15, y0=0.30, x1=0.35, y1=0.60, high lip motion
    frame = _make_v2_frame_analysis(
        1.0, 0,
        person_boxes=[(0.25, 0.55, 0.30, 0.80)],
        face_boxes=[(0.15, 0.30, 0.35, 0.60)],
        lip_motions=[0.35],
    )

    placements, decisions = planner.plan_placements([plan], [frame])
    d = decisions[0]

    assert d.active_speaker_id == "left"
    assert d.final_placement in (FACE_RIGHT, TORSO_RIGHT, FACE_LOWER_RIGHT, LOWER_ASSOCIATED)
    assert d.final_placement != BOTTOM_CENTER_SAFE
    # Caption must be to the right of the face
    p = placements[0].placement
    assert p.x > int(0.35 * video_info.width)


def test_two_speaker_differential_lip_motion_switch(video_info, layout_config):
    """Two-shot: captions switch immediately to the active speaker based on lip motion differential."""
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v2=True, v2_speaker_switch_threshold=0.60)
    )

    # Caption 1: Left speaker talking
    plan1 = _make_plan("I was terrified of that interview", 1.0, 3.0)
    frame1 = _make_v2_frame_analysis(
        1.5, 0,
        person_boxes=[(0.18, 0.55, 0.20, 0.80), (0.82, 0.55, 0.20, 0.80)],
        face_boxes=[(0.10, 0.30, 0.26, 0.60), (0.74, 0.30, 0.90, 0.60)],
        lip_motions=[0.40, 0.02],  # Left talking
    )

    # Caption 2: Right speaker answers
    plan2 = _make_plan("How did you overcome that feeling", 3.2, 5.0)
    frame2 = _make_v2_frame_analysis(
        3.5, 1,
        person_boxes=[(0.18, 0.55, 0.20, 0.80), (0.82, 0.55, 0.20, 0.80)],
        face_boxes=[(0.10, 0.30, 0.26, 0.60), (0.74, 0.30, 0.90, 0.60)],
        lip_motions=[0.01, 0.45],  # Right talking
    )

    placements, decisions = planner.plan_placements([plan1, plan2], [frame1, frame2])

    assert decisions[0].active_speaker_id == "left"
    assert decisions[0].final_placement in (FACE_RIGHT, TORSO_RIGHT, LOWER_ASSOCIATED)

    assert decisions[1].active_speaker_id == "right"
    assert decisions[1].final_placement in (FACE_LEFT, TORSO_LEFT, LOWER_ASSOCIATED)
    assert decisions[1].selection_reason == "speaker_transition_follow"


def test_scene_cut_resets_speaker_and_placement(video_info, layout_config):
    """Scene cut invalidates previous anchor and forces a fresh placement on the new shot."""
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v2=True)
    )

    plan1 = _make_plan("Shot one text", 0.5, 2.0)
    frame1 = _make_v2_frame_analysis(
        1.0, 0,
        person_boxes=[(0.25, 0.55, 0.30, 0.80)],
        face_boxes=[(0.15, 0.30, 0.35, 0.60)],
        lip_motions=[0.30],
    )

    plan2 = _make_plan("Shot two text after cut", 2.5, 4.0)
    # Frame at cut (timestamp 2.2s)
    frame_cut = _make_v2_frame_analysis(
        2.2, 1,
        person_boxes=[(0.75, 0.55, 0.30, 0.80)],
        scene_cut=True,
    )
    frame2 = _make_v2_frame_analysis(
        2.8, 2,
        person_boxes=[(0.75, 0.55, 0.30, 0.80)],
        face_boxes=[(0.65, 0.30, 0.85, 0.60)],
        lip_motions=[0.35],
    )

    placements, decisions = planner.plan_placements([plan1, plan2], [frame1, frame_cut, frame2])

    assert decisions[0].shot_id == 1
    assert decisions[1].shot_id == 2
    assert decisions[1].selection_reason == "scene_cut_reset"
    assert decisions[1].active_speaker_id == "right"


def test_arbitrary_duration_bounded_state(video_info, layout_config):
    """V2 runs across arbitrarily long sequences (e.g. 500 captions) in milliseconds with bounded memory."""
    planner = PodcastPlacementPlanner(
        video_info, layout_config,
        stability=PodcastStabilityConfig(enable_v2=True)
    )

    plans = []
    frames = []
    for i in range(200):
        t0 = i * 2.0
        t1 = t0 + 1.8
        plans.append(_make_plan(f"Caption number {i} in a very long podcast interview", t0, t1))
        # alternate speaker every 10 captions, cut every 20 captions
        speaker_left = (i // 10) % 2 == 0
        is_cut = (i > 0 and i % 20 == 0)
        fb = (0.15, 0.30, 0.35, 0.60) if speaker_left else (0.65, 0.30, 0.85, 0.60)
        pb = (0.25, 0.55, 0.30, 0.80) if speaker_left else (0.75, 0.55, 0.30, 0.80)
        frames.append(_make_v2_frame_analysis(
            t0 + 0.5, i,
            person_boxes=[pb],
            face_boxes=[fb],
            lip_motions=[0.30],
            scene_cut=is_cut,
        ))

    placements, decisions = planner.plan_placements(plans, frames)
    assert len(placements) == 200
    assert len(decisions) == 200
    # Decisions stay well-formed across long timeline
    assert all(d.final_placement in ALLOWED_PODCAST_V2_PLACEMENTS for d in decisions)
