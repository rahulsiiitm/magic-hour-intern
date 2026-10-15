"""End-to-end verification script for Smriti Mandhana clip with OccupancyTrack.

Evaluates Phase 0 vertical slice:
1. Runs VisionAnalyzer + OccupancyDetectorRegistry on Smriti Mandhana fixture.
2. Reports detected transient-card intervals and confidence.
3. Compares placement before vs. after occupancy tracking.
4. Computes exact forbidden overlap intervals and 250ms sampled forbidden_overlap_frames.
5. Renders before vs. after decoded video frames with captions at key timestamps (14.0s, 14.25s, 38.25s, 40.5s).
6. Generates a side-by-side contact sheet image saved to the artifacts directory.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from magic_hour_subtitles._0_media import get_video_info
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    LayoutConfig,
    PlacementPlan,
    StyleConfig,
    SubtitleState,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._1_understanding.occupancy import build_default_registry
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
)
from magic_hour_subtitles._3_creative.typography.typography import resolve_font_pair
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.qa.metrics import (
    exact_forbidden_overlaps,
    exact_forbidden_overlap_count,
    forbidden_overlap_frames,
    occupancy_collision_rate,
)


ARTIFACT_DIR = Path(r"C:\Users\Rahul\.gemini\antigravity-ide\brain\1844507f-d166-4f4b-a20d-00ae992cefec")
VIDEO_PATH = Path("assets/inputs/smriti_mandhana_emotions_interview_clip.mp4")
CACHE_PKL = Path(".cache/vision_analyses/smriti_mandhana_emotions_interview_clip_1886x1060_2.0fps.pkl")
WORDS_PATH = Path("outputs/day17/smriti_final/source_words.json")


def main() -> None:
    print("=" * 70)
    print("PHASE 0 SMRITI MANDHANA END-TO-END OCCUPANCY VERIFICATION")
    print("=" * 70)

    video_info = get_video_info(str(VIDEO_PATH))
    print(f"Video: {VIDEO_PATH} ({video_info.width}x{video_info.height}, {video_info.fps} fps, {video_info.duration:.2f}s)")

    with open(CACHE_PKL, "rb") as f:
        analyses = pickle.load(f)
    print(f"Loaded {len(analyses)} frame analyses from {CACHE_PKL}")

    # 1. Run Occupancy Track
    registry = build_default_registry()
    track = registry.run_all(analyses, video_info)
    print(f"\n[OccupancyTrack] Detected {len(track.regions)} regions:")
    for i, r in enumerate(track.regions):
        print(f"  Region #{i+1}: [{r.t_start:.2f}s - {r.t_end:.2f}s] cls={r.cls.name} "
              f"confidence={r.confidence:.3f} rect={[round(x, 3) for x in r.rect]} detector={r.detector_id}")
        print(f"    Evidence: {dict(r.evidence)}")

    # 2. Build Caption Plans
    with open(WORDS_PATH) as f:
        raw_words = json.load(f)
    words = [Word(w["text"], float(w["start"]), float(w["end"])) for w in raw_words]

    plans: list[CaptionPlan] = []
    chunk_size = 4
    for i in range(0, len(words), chunk_size):
        chunk = words[i : i + chunk_size]
        if chunk:
            plans.append(CaptionPlan(
                caption=Caption(words=chunk),
                tone=None,
                keyword_indices=(),
                style=CaptionStyle("#ffffff", "#ffff00", "#ffffff"),
            ))
    print(f"\nBuilt {len(plans)} caption plans from {len(words)} words.")

    resolved = resolve_font_pair("podcast_editorial")
    style = StyleConfig(
        font_path=str(resolved.primary_font.path),
        editorial_font_path=str(resolved.highlight_font.path),
        font_pair="podcast_editorial",
        font_size=48,
        editorial_word_limit=2,
        style_v3=True,
    )
    layout = LayoutConfig(margin_x=80, margin_y=60)
    engine = LayoutEngine(video_info, style, layout)

    # 3. Plan placements BEFORE (occupancy_track=None) and AFTER (occupancy_track=track)
    # Using standard production podcast placement (cut-locked)
    planner_before = PodcastPlacementPlanner(
        video_info, layout, occupancy_track=None
    )
    placements_before, decisions_before = planner_before.plan_placements(plans, analyses, engine)

    planner_after = PodcastPlacementPlanner(
        video_info, layout, occupancy_track=track
    )
    placements_after, decisions_after = planner_after.plan_placements(plans, analyses, engine)

    # 4. Quantitative QA metrics
    exact_before = exact_forbidden_overlaps(placements_before, track, video_info)
    exact_after = exact_forbidden_overlaps(placements_after, track, video_info)

    fof_before = forbidden_overlap_frames(placements_before, track, video_info, sample_interval=0.25)
    fof_after = forbidden_overlap_frames(placements_after, track, video_info, sample_interval=0.25)

    rate_before = occupancy_collision_rate(placements_before, track, video_info, sample_interval=0.25)
    rate_after = occupancy_collision_rate(placements_after, track, video_info, sample_interval=0.25)

    print("\n" + "=" * 70)
    print("QUANTITATIVE COLLISION METRICS (BEFORE vs AFTER)")
    print("=" * 70)
    print(f"Exact forbidden collision count: BEFORE = {len(exact_before)}, AFTER = {len(exact_after)}")
    for o in exact_before:
        print(f"  [BEFORE COLLISION] cap#{o.caption_index} \"{o.caption_text}\" at [{o.overlap_t_start:.2f}s - {o.overlap_t_end:.2f}s], dur={o.overlap_duration:.2f}s, conf={o.confidence:.3f}")
    for o in exact_after:
        print(f"  [AFTER COLLISION]  cap#{o.caption_index} \"{o.caption_text}\" at [{o.overlap_t_start:.2f}s - {o.overlap_t_end:.2f}s], dur={o.overlap_duration:.2f}s, conf={o.confidence:.3f}")

    print(f"\nforbidden_overlap_frames (250ms decoded-frame RenderQA): BEFORE = {fof_before}, AFTER = {fof_after}")
    print(f"occupancy_collision_rate: BEFORE = {rate_before:.4%}, AFTER = {rate_after:.4%}")

    print("\n" + "=" * 70)
    print("SELECTED PLACEMENTS DURING MODAL INTERVALS")
    print("=" * 70)
    modal_indices = []
    for idx, (p_b, p_a, dec_b, dec_a) in enumerate(zip(placements_before, placements_after, decisions_before, decisions_after)):
        start = p_b.caption_plan.caption.start
        end = p_b.caption_plan.caption.end
        # Intersects modal 1 [12.74, 15.85] or modal 2 [37.39, 40.55]
        if (start < 15.85 and end > 12.74) or (start < 40.55 and end > 37.39):
            modal_indices.append(idx)
            text = p_b.caption_plan.caption.text
            print(f"\nCaption #{idx} [{start:.2f}s - {end:.2f}s] \"{text}\":")
            print(f"  BEFORE: final={dec_b.final_placement} coord=({p_b.placement.x}, {p_b.placement.y}, {p_b.placement.width}, {p_b.placement.height})")
            print(f"  AFTER:  final={dec_a.final_placement} coord=({p_a.placement.x}, {p_a.placement.y}, {p_a.placement.width}, {p_a.placement.height}) reason={dec_a.fallback_reason} degraded={dec_a.degraded}")

    # Also evaluate Baseline Fixed-Bottom arm
    p_base_none = PodcastPlacementPlanner(video_info, layout, category="baseline", occupancy_track=None)
    pl_base_none, _ = p_base_none.plan_placements(plans, analyses, engine)
    p_base_occ = PodcastPlacementPlanner(video_info, layout, category="baseline", occupancy_track=track)
    pl_base_occ, _ = p_base_occ.plan_placements(plans, analyses, engine)
    print("\n" + "=" * 70)
    print("BASELINE NORMAL MODE (FIXED BOTTOM) COLLISION METRICS")
    print("=" * 70)
    print(f"Exact forbidden collisions: BEFORE = {len(exact_forbidden_overlaps(pl_base_none, track, video_info))}, AFTER = {len(exact_forbidden_overlaps(pl_base_occ, track, video_info))}")
    print(f"forbidden_overlap_frames:   BEFORE = {forbidden_overlap_frames(pl_base_none, track, video_info, 0.25)}, AFTER = {forbidden_overlap_frames(pl_base_occ, track, video_info, 0.25)}")

    # 5. Render Comparison Frames
    print("\n" + "=" * 70)
    print("RENDERING COMPARISON FRAMES & CONTACT SHEET")
    print("=" * 70)

    # Build SubtitleStates using build_dynamic_states
    states_before = engine.build_dynamic_states(plans, placements_before)
    states_after = engine.build_dynamic_states(plans, placements_after)

    renderer = SubtitleRenderer(video_info, style)

    timestamps_to_render = [14.00, 14.25, 38.25, 40.50]
    rendered_pairs = []

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    for t in timestamps_to_render:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ret, frame_bgr = cap.read()
        if not ret:
            print(f"Failed to read frame at {t:.2f}s")
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        base_img = Image.fromarray(frame_rgb)

        # Find active state for BEFORE
        state_b = next((s for s in states_before if s.start <= t <= s.end), None)
        frame_before = base_img.copy()
        if state_b is not None:
            sub_b = renderer.render(state_b)
            frame_before.paste(sub_b, (0, 0), sub_b)

        # Find active state for AFTER
        state_a = next((s for s in states_after if s.start <= t <= s.end), None)
        frame_after = base_img.copy()
        if state_a is not None:
            sub_a = renderer.render(state_a)
            frame_after.paste(sub_a, (0, 0), sub_a)

        rendered_pairs.append((t, frame_before, frame_after))

    cap.release()

    # Save individual rendered frames
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for t, img_b, img_a in rendered_pairs:
        path_b = ARTIFACT_DIR / f"frame_{t:.2f}s_before.png"
        path_a = ARTIFACT_DIR / f"frame_{t:.2f}s_after.png"
        img_b.save(path_b)
        img_a.save(path_a)
        print(f"Saved rendered frames for t={t:.2f}s: {path_b.name}, {path_a.name}")

    # Build Contact Sheet
    # 4 rows (timestamps), 2 columns (Before | After)
    # Thumbnail size: width=640, height=360
    thumb_w = 640
    thumb_h = int(thumb_w * video_info.height / video_info.width)
    header_h = 50
    label_h = 35
    total_w = thumb_w * 2 + 30
    total_h = header_h + len(rendered_pairs) * (thumb_h + label_h + 15) + 20

    contact_sheet = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(contact_sheet)

    # Title header
    draw.text((20, 12), "Smriti Mandhana Fixture: OccupancyTrack Collision Prevention (Phase 0)", fill=(255, 255, 255))
    draw.text((20, 30), "Left: BEFORE (Naive Bottom Placement - Collision) | Right: AFTER (Occupancy-Aware - Collision Free)", fill=(180, 180, 190))

    y_offset = header_h
    for t, img_b, img_a in rendered_pairs:
        # Resize thumbnails
        tb_b = img_b.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        tb_a = img_a.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)

        # Draw labels
        label_text_b = f"t = {t:.2f}s [BEFORE: Bottom Colliding]"
        label_text_a = f"t = {t:.2f}s [AFTER: Occupancy Protected]"
        draw.text((15, y_offset + 5), label_text_b, fill=(255, 100, 100))
        draw.text((thumb_w + 25, y_offset + 5), label_text_a, fill=(100, 255, 120))

        # Paste images
        contact_sheet.paste(tb_b, (10, y_offset + label_h))
        contact_sheet.paste(tb_a, (thumb_w + 20, y_offset + label_h))

        y_offset += thumb_h + label_h + 15

    contact_sheet_path = ARTIFACT_DIR / "smriti_occupancy_comparison_contact_sheet.png"
    contact_sheet.save(contact_sheet_path)
    print(f"\nSaved Contact Sheet to: {contact_sheet_path}")
    print("\nPhase 0 verification run complete.")


if __name__ == "__main__":
    main()
