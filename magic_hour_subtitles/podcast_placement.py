"""Evaluation-only placement policy strictly for podcast and interview videos.

Places captions reactively based on person presence and positions in the frame:
- One person on RIGHT  -> LEFT_MIDDLE
- One person on LEFT   -> RIGHT_MIDDLE
- Two people, center clear -> CENTER_MIDDLE
- Two people, center occupied -> BOTTOM_CENTER_SAFE
- Person centered      -> BOTTOM_CENTER_SAFE
- Uncertain detection  -> BOTTOM_CENTER_SAFE

Supports cut-locked placement persistence: placement remains fixed across
a continuous camera shot, ignoring transient gestures, and only recomputes
at actual camera cuts or when sustained unsafe conditions occur.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .layout import BOTTOM_CENTER_SAFE, BOTTOM_CENTER_SAFE_ANCHOR_Y, LayoutEngine
from .models import CaptionPlan, FrameAnalysis, LayoutConfig, Placement, PlacementPlan, VideoInfo

LEFT_MIDDLE = "LEFT_MIDDLE"
RIGHT_MIDDLE = "RIGHT_MIDDLE"
CENTER_MIDDLE = "CENTER_MIDDLE"
ALLOWED_PODCAST_PLACEMENTS = (
    LEFT_MIDDLE,
    RIGHT_MIDDLE,
    CENTER_MIDDLE,
    BOTTOM_CENTER_SAFE,
)

PODCAST_CATEGORIES = frozenset({
    "podcast-interview",
    "podcast",
    "interview",
})


def is_podcast_category(category: str | None) -> bool:
    """Gate policy exclusively to podcast/interview content."""
    if not category:
        return False
    normalized = category.lower().strip()
    return normalized in PODCAST_CATEGORIES or "podcast" in normalized or "interview" in normalized


@dataclass(frozen=True)
class PodcastPlacementDecision:
    """Metadata recorded per caption decision for audit and evaluation."""

    timestamp: float
    detected_person_count: int
    coarse_person_centers: list[float]
    center_gap_safe: bool
    candidate_placement: str
    previous_placement: str | None
    final_placement: str
    confidence: float
    fallback_reason: str = ""
    shot_id: int = 0
    shot_locked_placement: str = ""


def extract_frame_persons(
    person_map: np.ndarray,
    min_area_ratio: float = 0.025,
) -> list[dict]:
    """Extract person components and coarse positions from a reduced person map."""
    if person_map is None or person_map.size == 0 or not person_map.any():
        return []
    maximum = 255.0 if np.issubdtype(person_map.dtype, np.integer) else 1.0
    binary = np.where(person_map.astype(np.float32) >= maximum * 0.5, 1, 0).astype(np.uint8)
    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    map_h, map_w = person_map.shape[:2]
    total_area = max(1, map_h * map_w)
    persons: list[dict] = []
    for label in range(1, component_count):
        x, y, w, h, area = stats[label]
        if area < total_area * min_area_ratio:
            continue
        cx = float(centroids[label][0]) / max(1, map_w)
        cy = float(centroids[label][1]) / max(1, map_h)
        persons.append({
            "cx": round(cx, 3),
            "cy": round(cy, 3),
            "x0": x / map_w,
            "y0": y / map_h,
            "x1": (x + w) / map_w,
            "y1": (y + h) / map_h,
            "w": w / map_w,
            "h": h / map_h,
            "area_ratio": area / total_area,
        })
    persons.sort(key=lambda p: p["area_ratio"], reverse=True)
    return persons


def compute_placement_coordinates(
    placement_name: str,
    video: VideoInfo,
    layout: LayoutConfig,
    caption_size: tuple[int, int],
) -> Placement:
    """Compute exact pixel coordinates for one of the 4 allowed placements."""
    width = min(max(1, int(caption_size[0])), video.width - 2 * layout.margin_x)
    height = min(max(1, int(caption_size[1])), video.height - 2 * layout.margin_y)

    middle_y = (video.height - height) // 2
    bottom_center_y = int(round(video.height * BOTTOM_CENTER_SAFE_ANCHOR_Y - height / 2))
    bottom_center_y = max(
        layout.margin_y,
        min(bottom_center_y, video.height - layout.margin_y - height),
    )
    center_x = (video.width - width) // 2

    if placement_name == LEFT_MIDDLE:
        target_cx = video.width * 0.25
        x = round(target_cx - width / 2)
        x = max(layout.margin_x, min(x, video.width // 2 - width))
        y = middle_y
    elif placement_name == RIGHT_MIDDLE:
        target_cx = video.width * 0.75
        x = round(target_cx - width / 2)
        x = max(video.width // 2, min(x, video.width - layout.margin_x - width))
        y = middle_y
    elif placement_name == CENTER_MIDDLE:
        x = center_x
        y = middle_y
    else:  # BOTTOM_CENTER_SAFE
        x = center_x
        y = bottom_center_y

    return Placement(
        name=placement_name,
        x=int(x),
        y=int(y),
        width=int(width),
        height=int(height),
    )


def measure_region_occupancy(
    person_map: np.ndarray,
    placement: Placement,
    video: VideoInfo,
) -> float:
    """Compute mean person-occupancy ratio inside the placement rectangle."""
    if person_map is None or person_map.size == 0 or not person_map.any():
        return 0.0
    map_h, map_w = person_map.shape[:2]
    x0 = max(0, min(map_w - 1, int(placement.x * map_w / video.width)))
    y0 = max(0, min(map_h - 1, int(placement.y * map_h / video.height)))
    x1 = max(x0 + 1, min(map_w, int(np.ceil((placement.x + placement.width) * map_w / video.width))))
    y1 = max(y0 + 1, min(map_h, int(np.ceil((placement.y + placement.height) * map_h / video.height))))
    region = person_map[y0:y1, x0:x1]
    if region.size == 0:
        return 0.0
    maximum = 255.0 if np.issubdtype(region.dtype, np.integer) else 1.0
    return float(np.clip(region.astype(np.float32).mean() / maximum, 0.0, 1.0))


class PodcastPlacementPlanner:
    """Deterministic placement planner for podcast/interview videos with cut-locked persistence."""

    OVERLAP_THRESHOLD = 0.05
    SUSTAINED_OVERLAP_THRESHOLD = 0.15
    MIN_SHOT_CONFIDENCE = 0.66
    SIDE_BOUNDARY_LEFT = 0.45
    SIDE_BOUNDARY_RIGHT = 0.55
    SUSTAINED_UNSAFE_CAPTION_COUNT = 2

    def __init__(
        self,
        video: VideoInfo,
        layout: LayoutConfig,
        category: str = "podcast-interview",
        cut_locked: bool = True,
    ) -> None:
        self.video = video
        self.layout = layout
        self.category = category
        self.is_podcast = is_podcast_category(category)
        self.cut_locked = cut_locked

    def sample_caption_analyses(
        self,
        plan: CaptionPlan,
        analyses: Sequence[FrameAnalysis],
    ) -> list[FrameAnalysis]:
        """Sample approximately 3 representative frames for a caption window."""
        if not analyses:
            return []
        start = plan.caption.start
        duration = max(0.0, plan.caption.end - start)
        target_timestamps = [start + duration * fraction for fraction in (0.25, 0.50, 0.75)]
        sorted_analyses = sorted(analyses, key=lambda f: f.timestamp)
        selected: list[FrameAnalysis] = []
        seen_indices: set[int] = set()
        for target in target_timestamps:
            nearest = min(sorted_analyses, key=lambda f: abs(f.timestamp - target))
            if nearest.frame_index not in seen_indices:
                selected.append(nearest)
                seen_indices.add(nearest.frame_index)
        return selected

    def _is_new_shot(
        self,
        prev_plan: CaptionPlan | None,
        curr_plan: CaptionPlan,
        analyses: Sequence[FrameAnalysis],
        cut_timestamps: list[float],
        curr_shot_type: str | None = None,
        prev_shot_type: str | None = None,
    ) -> bool:
        """Detect if a camera cut occurred between previous caption and current caption."""
        if prev_plan is None:
            return True
        prev_start = prev_plan.caption.start
        curr_end = curr_plan.caption.end
        # 1. Explicit cut timestamps
        for cut in cut_timestamps:
            if prev_start < cut <= curr_end:
                return True
        # 2. FrameAnalysis scene_cut flags
        for f in analyses:
            if prev_start < f.timestamp <= curr_end and getattr(f, "scene_cut", False):
                return True
        # 3. Deterministic heuristic fallback: clear structural shot change
        if (
            curr_shot_type in ("single-left", "single-right", "two-shot")
            and prev_shot_type in ("single-left", "single-right", "two-shot")
            and curr_shot_type != prev_shot_type
        ):
            return True
        return False

    def _resolve_shot_composition(
        self,
        sampled_frames: list[FrameAnalysis],
        caption_size: tuple[int, int],
    ) -> tuple[str, str, list[float], bool, str]:
        """Resolve preferred placement, shot type, coarse centers, center safety, and fallback reason."""
        if not sampled_frames:
            return BOTTOM_CENTER_SAFE, "uncertain", [], False, "no_visual_samples"

        per_frame_persons = [extract_frame_persons(f.person_map) for f in sampled_frames]
        counts = [len(p) for p in per_frame_persons]
        majority_count = Counter(counts).most_common(1)[0][0] if counts else 0
        count_confidence = counts.count(majority_count) / len(counts) if counts else 0.0

        if count_confidence < 0.5 or majority_count == 0:
            return BOTTOM_CENTER_SAFE, "uncertain", [], False, "uncertain_detection"

        if majority_count == 1:
            valid_frames = [p for p in per_frame_persons if len(p) >= 1]
            median_cx = float(np.median([p[0]["cx"] for p in valid_frames]))
            coarse_centers = [round(median_cx, 2)]

            if median_cx >= self.SIDE_BOUNDARY_RIGHT:
                return LEFT_MIDDLE, "single-right", coarse_centers, False, ""
            elif median_cx <= self.SIDE_BOUNDARY_LEFT:
                return RIGHT_MIDDLE, "single-left", coarse_centers, False, ""
            else:
                return BOTTOM_CENTER_SAFE, "centered", coarse_centers, False, "person_centered"

        elif majority_count == 2:
            valid_frames = [p for p in per_frame_persons if len(p) >= 2]
            left_cxs = [sorted(p[:2], key=lambda x: x["cx"])[0]["cx"] for p in valid_frames]
            right_cxs = [sorted(p[:2], key=lambda x: x["cx"])[1]["cx"] for p in valid_frames]
            median_left = float(np.median(left_cxs)) if left_cxs else 0.25
            median_right = float(np.median(right_cxs)) if right_cxs else 0.75
            coarse_centers = [round(median_left, 2), round(median_right, 2)]

            # Check center region occupancy across representative frames
            test_size = (
                (min(caption_size[0], int(self.video.width * 0.28)), caption_size[1])
                if self.cut_locked
                else caption_size
            )
            center_placement = compute_placement_coordinates(
                CENTER_MIDDLE, self.video, self.layout, test_size
            )
            center_occs = [
                measure_region_occupancy(f.person_map, center_placement, self.video)
                for f in sampled_frames
            ]
            median_occ = float(np.median(center_occs)) if center_occs else 0.0

            if median_occ <= self.OVERLAP_THRESHOLD:
                return CENTER_MIDDLE, "two-shot", coarse_centers, True, ""
            else:
                return BOTTOM_CENTER_SAFE, "two-shot", coarse_centers, False, "center_occupied"

        return BOTTOM_CENTER_SAFE, "uncertain_or_many_people", [], False, "uncertain_detection"

    def plan_placements(
        self,
        plans: list[CaptionPlan],
        frame_analyses: Sequence[FrameAnalysis] | None = None,
        layout_engine: LayoutEngine | None = None,
    ) -> tuple[list[PlacementPlan], list[PodcastPlacementDecision]]:
        """Plan stable, cut-locked placements across continuous caption plans."""
        placement_plans: list[PlacementPlan] = []
        decisions: list[PodcastPlacementDecision] = []

        analyses = list(frame_analyses or [])
        cut_timestamps = sorted({
            round(float(f.timestamp), 3)
            for f in analyses
            if getattr(f, "scene_cut", False)
        })

        prev_plan: CaptionPlan | None = None
        prev_placement: str | None = None
        current_shot_type: str = "uncertain"
        shot_id = 0
        shot_locked_placement: str = BOTTOM_CENTER_SAFE
        consecutive_unsafe = 0

        for plan in plans:
            caption_size = (
                layout_engine.measure_dynamic_caption(plan)
                if layout_engine is not None
                else (int(self.video.width * 0.32), int(self.video.height * 0.08))
            )

            # 1. Non-podcast category check
            if not self.is_podcast:
                placement = compute_placement_coordinates(
                    BOTTOM_CENTER_SAFE, self.video, self.layout, caption_size
                )
                decision = PodcastPlacementDecision(
                    timestamp=round(plan.caption.start, 3),
                    detected_person_count=0,
                    coarse_person_centers=[],
                    center_gap_safe=True,
                    candidate_placement=BOTTOM_CENTER_SAFE,
                    previous_placement=prev_placement,
                    final_placement=BOTTOM_CENTER_SAFE,
                    confidence=1.0,
                    fallback_reason="non_podcast_category",
                    shot_id=shot_id,
                    shot_locked_placement=BOTTOM_CENTER_SAFE,
                )
                placement_plans.append(PlacementPlan(caption_plan=plan, placement=placement))
                decisions.append(decision)
                prev_placement = BOTTOM_CENTER_SAFE
                prev_plan = plan
                continue

            # 2. Sample ~3 frames for this caption
            sampled = self.sample_caption_analyses(plan, analyses)
            if not sampled:
                placement = compute_placement_coordinates(
                    BOTTOM_CENTER_SAFE, self.video, self.layout, caption_size
                )
                decision = PodcastPlacementDecision(
                    timestamp=round(plan.caption.start, 3),
                    detected_person_count=0,
                    coarse_person_centers=[],
                    center_gap_safe=False,
                    candidate_placement=BOTTOM_CENTER_SAFE,
                    previous_placement=prev_placement,
                    final_placement=BOTTOM_CENTER_SAFE,
                    confidence=0.0,
                    fallback_reason="no_visual_samples",
                    shot_id=shot_id,
                    shot_locked_placement=BOTTOM_CENTER_SAFE,
                )
                placement_plans.append(PlacementPlan(caption_plan=plan, placement=placement))
                decisions.append(decision)
                prev_placement = BOTTOM_CENTER_SAFE
                prev_plan = plan
                continue

            # 3. Detect caption-level composition
            cand_raw, shot_type_raw, centers_raw, center_safe_raw, fallback_raw = (
                self._resolve_shot_composition(sampled, caption_size)
            )

            # Extract current caption frame metrics
            per_frame_persons = [extract_frame_persons(f.person_map) for f in sampled]
            counts = [len(p) for p in per_frame_persons]
            majority_count = Counter(counts).most_common(1)[0][0] if counts else 0
            count_confidence = counts.count(majority_count) / len(counts) if counts else 0.0

            # 4. Handle shot transition
            new_shot = self._is_new_shot(
                prev_plan, plan, analyses, cut_timestamps, shot_type_raw, current_shot_type
            )
            if new_shot:
                shot_id += 1
                consecutive_unsafe = 0
                current_shot_type = shot_type_raw
                shot_locked_placement = cand_raw
                shot_initial_fallback = fallback_raw
            else:
                shot_initial_fallback = ""

            # 5. Resolve candidate and safety override
            candidate = shot_locked_placement
            fallback_reason = shot_initial_fallback

            if not self.cut_locked:
                # Caption-by-caption behavior
                final_placement = cand_raw
                fallback_reason = fallback_raw
            else:
                # Cut-locked behavior: inherit shot_locked_placement
                if shot_locked_placement in (LEFT_MIDDLE, RIGHT_MIDDLE, CENTER_MIDDLE):
                    locked_coord = compute_placement_coordinates(
                        shot_locked_placement, self.video, self.layout, caption_size
                    )
                    occs = [
                        measure_region_occupancy(f.person_map, locked_coord, self.video)
                        for f in sampled
                    ]
                    # Caption is genuinely unsafe if all frames exhibit sustained heavy overlap
                    caption_unsafe = (
                        len(occs) > 0 and all(o > self.SUSTAINED_OVERLAP_THRESHOLD for o in occs)
                    )
                    if caption_unsafe:
                        consecutive_unsafe += 1
                    else:
                        consecutive_unsafe = 0

                    if consecutive_unsafe >= self.SUSTAINED_UNSAFE_CAPTION_COUNT:
                        # Override to safe bottom-center for the remainder of this shot
                        shot_locked_placement = BOTTOM_CENTER_SAFE
                        final_placement = BOTTOM_CENTER_SAFE
                        fallback_reason = "sustained_unsafe_override"
                    else:
                        final_placement = shot_locked_placement
                        if any(o > self.OVERLAP_THRESHOLD for o in occs):
                            fallback_reason = "temporary_gesture_suppressed"
                else:
                    final_placement = BOTTOM_CENTER_SAFE
                    if not fallback_reason:
                        fallback_reason = fallback_raw

            final_coord = compute_placement_coordinates(
                final_placement, self.video, self.layout, caption_size
            )
            placement_plans.append(PlacementPlan(caption_plan=plan, placement=final_coord))

            decision = PodcastPlacementDecision(
                timestamp=round(plan.caption.start, 3),
                detected_person_count=majority_count,
                coarse_person_centers=centers_raw,
                center_gap_safe=center_safe_raw,
                candidate_placement=candidate,
                previous_placement=prev_placement,
                final_placement=final_placement,
                confidence=round(count_confidence, 2),
                fallback_reason=fallback_reason,
                shot_id=shot_id,
                shot_locked_placement=shot_locked_placement,
            )
            decisions.append(decision)

            prev_placement = final_placement
            prev_plan = plan

        return placement_plans, decisions
