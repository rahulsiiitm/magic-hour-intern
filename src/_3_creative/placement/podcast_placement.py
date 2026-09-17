"""Evaluation-only placement policy strictly for podcast and interview videos.

Pass PodcastStabilityConfig to opt into V1 scored hysteresis. Without it,
the original per-caption/cut-locked modes remain available for replay comparison.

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
from dataclasses import dataclass, field, replace
from typing import Sequence

import cv2
import numpy as np

from ..._4_layout.geometry import (BOTTOM_CENTER_SAFE, BOTTOM_CENTER_SAFE_ANCHOR_Y,
                     LEFT_MIDDLE, RIGHT_MIDDLE, CENTER_MIDDLE)
from src.core.models import (CaptionPlan, FrameAnalysis, LayoutConfig, Placement, PlacementPlan,
                     SubtitleState, VideoInfo)
from src._1_understanding.vision import derive_upper_person_region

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
    "talking-head",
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
    candidate_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    selection_reason: str = ""
    score_improvement: float = 0.0
    held_seconds: float = 0.0
    zero_sample_recovered: bool = False
    retained_during_uncertainty: bool = False
    stale_evidence_fallback: bool = False


@dataclass(frozen=True)
class PodcastStabilityConfig:
    """Opt-in V1/V1.1 thresholds; costs and overlaps are normalized, time is seconds."""

    min_hold_seconds: float = 3.0
    improvement_threshold: float = 0.20
    person_unsafe_threshold: float = 0.15
    head_unsafe_threshold: float = 0.05
    min_detection_confidence: float = 0.66
    preference_bonus: float = 0.04
    enable_v1_1: bool = False
    max_borrow_sample_distance_seconds: float = 0.50
    max_stale_evidence_seconds: float = 2.0
    clip_tails_at_cuts: bool = False

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if isinstance(value, bool):
                continue
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid podcast stability {name}: {value}")
            if name in ("improvement_threshold", "person_unsafe_threshold", "head_unsafe_threshold", "min_detection_confidence", "preference_bonus") and value > 1:
                raise ValueError(f"Invalid podcast stability {name}: {value}")


def select_stable_anchor(
    metrics: dict[str, dict[str, float]], candidate: str, previous: str | None,
    held_seconds: float, config: PodcastStabilityConfig,
) -> tuple[str, str]:
    """Retain acceptable anchors; safety escapes bypass the temporal hold."""
    if previous is None:
        return candidate, "initial_selection"
    if candidate == previous:
        return previous, "current_best"
    current, alternative = metrics[previous], metrics[candidate]
    if current["unsafe"] and (not alternative["unsafe"] or alternative["risk"] < current["risk"] - 1e-6):
        return candidate, "unsafe_escape"
    if held_seconds < config.min_hold_seconds:
        return previous, "minimum_hold"
    if current["score"] - alternative["score"] < config.improvement_threshold:
        return previous, "insufficient_improvement"
    return candidate, "meaningful_improvement"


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
        stability: PodcastStabilityConfig | None = None,
        speaker_adjacent: bool = False,
    ) -> None:
        self.video = video
        self.layout = layout
        self.category = category
        self.is_podcast = is_podcast_category(category)
        self.cut_locked = cut_locked
        self.stability = stability
        self.speaker_adjacent = speaker_adjacent

    def _speaker_adjacent_coordinate(
        self,
        placement_name: str,
        caption_size: tuple[int, int],
        sampled: Sequence[FrameAnalysis],
    ) -> Placement:
        """Place a long-form side caption beside the detected speaker.

        Segmentation provides a person envelope, not face or mouth landmarks.
        This deliberately uses the upper-middle portion of that envelope as a
        conservative proximity target. The returned rectangle is subsequently
        scored against person and upper-person maps before it can be selected.
        """

        fallback = compute_placement_coordinates(
            placement_name, self.video, self.layout, caption_size
        )
        if not self.speaker_adjacent or placement_name not in (LEFT_MIDDLE, RIGHT_MIDDLE):
            return fallback

        people = []
        for frame in sampled:
            frame_people = extract_frame_persons(frame.person_map)
            if frame_people:
                people.append((frame, frame_people[0]))
        if not people:
            return fallback

        x0 = float(np.median([person["x0"] for _, person in people])) * self.video.width
        x1 = float(np.median([person["x1"] for _, person in people])) * self.video.width
        y0 = float(np.median([person["y0"] for _, person in people])) * self.video.height
        height_fraction = float(np.median([person["h"] for _, person in people]))
        head_envelopes = []
        for frame, person in people:
            maximum = 255.0 if np.issubdtype(frame.person_map.dtype, np.integer) else 1.0
            binary = frame.person_map.astype(np.float32) >= maximum * 0.5
            map_h, map_w = binary.shape[:2]
            person_x0 = max(0, int(round(person["x0"] * map_w)))
            person_x1 = min(map_w, int(round(person["x1"] * map_w)))
            person_y0 = max(0, int(round(person["y0"] * map_h)))
            person_h = max(1, int(round(person["h"] * map_h)))
            # The 10–40% band generally isolates head/neck from the much wider
            # torso and equipment silhouette. It is a geometry proxy, not face
            # detection; the subsequent occupancy checks remain authoritative.
            band_y0 = min(map_h, person_y0 + max(1, round(person_h * 0.10)))
            band_y1 = min(map_h, person_y0 + max(2, round(person_h * 0.40)))
            band = binary[band_y0:band_y1, person_x0:person_x1]
            if not band.any():
                continue
            support = band.sum(axis=0)
            supported = np.flatnonzero(support >= max(1, round(band.shape[0] * 0.12)))
            if supported.size:
                head_envelopes.append((
                    (person_x0 + supported[0]) / map_w,
                    (person_x0 + supported[-1] + 1) / map_w,
                ))
        if head_envelopes:
            x0 = float(np.median([envelope[0] for envelope in head_envelopes])) * self.video.width
            x1 = float(np.median([envelope[1] for envelope in head_envelopes])) * self.video.width
        width, height = fallback.width, fallback.height
        gap = max(24, round(self.video.width * 0.025))

        if placement_name == LEFT_MIDDLE:
            x = round(x0 - gap - width)
        else:
            x = round(x1 + gap)
        # Approximate a speaker-adjacent caption height without treating a
        # person mask as a face detector. The occupancy gate below remains
        # authoritative if this would intrude into a person/head region.
        # A speaking mouth sits below the head's visual midpoint. Keep the
        # caption centered near that level rather than floating by the hairline.
        target_center_y = y0 + self.video.height * height_fraction * 0.42
        y = round(target_center_y - height / 2)
        x = max(self.layout.margin_x, min(x, self.video.width - self.layout.margin_x - width))
        y = max(self.layout.margin_y, min(y, self.video.height - self.layout.margin_y - height))
        return Placement(
            placement_name,
            x,
            y,
            width,
            height,
            # A block placed to a speaker's right must start at its near edge;
            # screen-edge right alignment creates the visible empty gap we are
            # trying to remove. Mirror this for a speaker on the right.
            text_alignment=("left" if placement_name == RIGHT_MIDDLE else "right"),
        )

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
        """Plan V1/V1.1 hysteresis when configured, otherwise preserve legacy modes."""
        if self.stability is not None:
            if self.stability.enable_v1_1:
                return self._plan_v1_1(plans, frame_analyses, layout_engine)
            return self._plan_v1(plans, frame_analyses, layout_engine)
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

    def v1_samples(self, plan: CaptionPlan, analyses: Sequence[FrameAnalysis]) -> list[FrameAnalysis]:
        """Use evidence within this caption only; absent coverage is uncertainty."""
        local = [f for f in analyses if plan.caption.start <= f.timestamp < plan.caption.end]
        return self.sample_caption_analyses(plan, local)

    def v1_metrics(
        self, sampled: Sequence[FrameAnalysis], caption_size: tuple[int, int],
        preferred: str = BOTTOM_CENTER_SAFE,
    ) -> tuple[dict[str, Placement], dict[str, dict[str, float]]]:
        """Score full rendered rectangles, including a conservative upper-person proxy.

        The proxy is shared with the general placement planner; it is not a face detector.
        Median body occupancy suppresses isolated gestures, while peak upper-person
        occupancy protects short potential face intrusions.
        """
        config = self.stability or PodcastStabilityConfig()
        width, height = map(int, caption_size)
        head_maps = [derive_upper_person_region(f.person_map) for f in sampled]
        metrics, coordinates = {}, {}
        for name in ALLOWED_PODCAST_PLACEMENTS:
            coord = self._speaker_adjacent_coordinate(name, caption_size, sampled)
            # LayoutEngine uses the measured size, not Placement.width to wrap text.
            # Never score a truncated rectangle as if it represented rendered text.
            x = max(self.layout.margin_x, min(coord.x, self.video.width-self.layout.margin_x-width))
            y = max(self.layout.margin_y, min(coord.y, self.video.height-self.layout.margin_y-height))
            coord = Placement(name, x, y, width, height, coord.text_alignment)
            coordinates[name] = coord
            body = [measure_region_occupancy(f.person_map, coord, self.video) for f in sampled]
            heads = [measure_region_occupancy(m, coord, self.video) for m in head_maps]
            foreground = [measure_region_occupancy(f.foreground_map, coord, self.video) for f in sampled]
            person = float(np.median(body)) if body else 0.0
            head = max(heads, default=0.0)
            subject = float(np.median(foreground)) if foreground else 0.0
            clearance = min(x-self.layout.margin_x, y-self.layout.margin_y,
                            self.video.width-self.layout.margin_x-x-width,
                            self.video.height-self.layout.margin_y-y-height)
            risk = person + 3 * head + 0.25 * subject + (10 if clearance < 0 else 0)
            metrics[name] = dict(person=person, head_proxy=head, subject=subject,
                                 peak_person=max(body, default=0.0), edge_clearance_px=clearance,
                                 risk=risk, score=risk-config.preference_bonus*(name == preferred),
                                 unsafe=bool(person > config.person_unsafe_threshold or
                                             head > config.head_unsafe_threshold or clearance < 0))
        return coordinates, metrics

    def _plan_v1(
        self, plans: list[CaptionPlan], frame_analyses: Sequence[FrameAnalysis] | None,
        layout_engine: LayoutEngine | None,
    ) -> tuple[list[PlacementPlan], list[PodcastPlacementDecision]]:
        config = self.stability
        assert config is not None
        analyses = sorted(frame_analyses or [], key=lambda f: f.timestamp)
        results, decisions = [], []
        previous, previous_start, switched_at, shot_id = None, None, 0.0, 0
        for plan in plans:
            start = plan.caption.start
            size = (layout_engine.measure_dynamic_caption(plan) if layout_engine else
                    (int(self.video.width*.32), int(self.video.height*.08)))
            sampled = self.v1_samples(plan, analyses)
            preferred, _, centers, _, _ = self._resolve_shot_composition(sampled, size)
            counts = [len(extract_frame_persons(f.person_map)) for f in sampled]
            count = Counter(counts).most_common(1)[0][0] if counts else 0
            agreement = counts.count(count)/len(counts) if counts else 0.0
            detection_confidence = float(np.median([f.person_confidence for f in sampled])) if sampled else 0.0
            confidence = min(agreement, detection_confidence)
            uncertain = (not sampled or confidence < config.min_detection_confidence or count not in (1, 2))
            # Only explicit cuts advance shot metadata. Composition jitter is not a cut,
            # and each cut belongs to exactly one interval between caption starts.
            if previous_start is None or any(previous_start < f.timestamp <= start and f.scene_cut for f in analyses):
                shot_id += 1
            coordinates, metrics = self.v1_metrics(sampled, size, preferred)
            safe = [n for n in ALLOWED_PODCAST_PLACEMENTS if not metrics[n]["unsafe"]]
            eligible = safe or list(ALLOWED_PODCAST_PLACEMENTS)
            # Stable tie order: normal fallback, composition preference, then registry order.
            order = list(dict.fromkeys([BOTTOM_CENTER_SAFE, preferred, *ALLOWED_PODCAST_PLACEMENTS]))
            candidate = min(eligible, key=lambda n: (metrics[n]["score"], order.index(n)))
            held = max(0.0, start-switched_at) if previous else 0.0
            if (self.is_podcast and uncertain and previous is not None and count in (1, 2)
                    and detection_confidence >= config.min_detection_confidence
                    and not metrics[previous]["unsafe"]):
                # Count disagreement is not evidence that a previously safe region
                # became occupied. Keep reliable spatial evidence separate from composition.
                candidate, final, reason = BOTTOM_CENTER_SAFE, previous, "uncertain_composition_retained"
            elif not self.is_podcast or uncertain:
                candidate = final = BOTTOM_CENTER_SAFE
                reason = ("non_podcast_category" if not self.is_podcast else
                          "no_visual_samples" if not sampled else "uncertain_detection")
            else:
                final, reason = select_stable_anchor(metrics, candidate, previous, held, config)
            improvement = metrics[previous]["score"]-metrics[candidate]["score"] if previous else 0.0
            results.append(PlacementPlan(caption_plan=plan, placement=coordinates[final],
                                         scores={n: m["score"] for n, m in metrics.items()}))
            decisions.append(PodcastPlacementDecision(
                timestamp=round(start, 3), detected_person_count=count,
                coarse_person_centers=centers, center_gap_safe=not metrics[CENTER_MIDDLE]["unsafe"],
                candidate_placement=candidate, previous_placement=previous, final_placement=final,
                confidence=confidence, fallback_reason=reason if uncertain or not self.is_podcast else "",
                shot_id=shot_id, shot_locked_placement=final, candidate_metrics=metrics,
                selection_reason=reason, score_improvement=improvement, held_seconds=held))
            if final != previous:
                switched_at = start
            previous, previous_start = final, start
        return results, decisions

    def _plan_v1_1(
        self, plans: list[CaptionPlan], frame_analyses: Sequence[FrameAnalysis] | None,
        layout_engine: LayoutEngine | None,
    ) -> tuple[list[PlacementPlan], list[PodcastPlacementDecision]]:
        config = self.stability
        assert config is not None
        analyses = sorted(frame_analyses or [], key=lambda f: f.timestamp)
        cuts = [round(float(f.timestamp), 3) for f in analyses if getattr(f, "scene_cut", False)]
        results, decisions = [], []
        previous, previous_start, switched_at, shot_id = None, None, 0.0, 0
        last_reliable_time = None
        last_reliable_anchor_safe = False

        for plan in plans:
            start = plan.caption.start
            end = plan.caption.end
            midpoint = (start + end) / 2
            size = (layout_engine.measure_dynamic_caption(plan) if layout_engine else
                    (int(self.video.width * .32), int(self.video.height * .08)))

            sampled = self.v1_samples(plan, analyses)
            zero_sample_recovered = False
            retained_during_uncertainty = False
            stale_evidence_fallback = False

            if not sampled:
                # Step 1 & 2: Locate nearest valid sample within max_borrow_sample_distance_seconds
                candidates = [
                    f for f in analyses
                    if not getattr(f, "scene_cut", False)
                    and abs(f.timestamp - midpoint) <= config.max_borrow_sample_distance_seconds
                    and f.person_confidence >= config.min_detection_confidence
                    and not any(min(f.timestamp, start) <= c <= max(f.timestamp, end) for c in cuts)
                ]
                if candidates:
                    nearest = min(candidates, key=lambda f: abs(f.timestamp - midpoint))
                    sampled = [nearest]
                    zero_sample_recovered = True

            if sampled:
                preferred, _, centers, _, _ = self._resolve_shot_composition(sampled, size)
                counts = [len(extract_frame_persons(f.person_map)) for f in sampled]
                count = Counter(counts).most_common(1)[0][0] if counts else 0
                agreement = counts.count(count) / len(counts) if counts else 0.0
                detection_confidence = float(np.median([f.person_confidence for f in sampled])) if sampled else 0.0
                confidence = min(agreement, detection_confidence)
                uncertain = (confidence < config.min_detection_confidence or count not in (1, 2))
                coordinates, metrics = self.v1_metrics(sampled, size, preferred)
            else:
                preferred, centers, count, agreement, detection_confidence, confidence = BOTTOM_CENTER_SAFE, [], 0, 0.0, 0.0, 0.0
                uncertain = True
                coordinates, metrics = self.v1_metrics([], size, preferred)

            if previous_start is None or any(previous_start < f.timestamp <= start and f.scene_cut for f in analyses):
                shot_id += 1

            safe = [n for n in ALLOWED_PODCAST_PLACEMENTS if not metrics[n]["unsafe"]]
            eligible = safe or list(ALLOWED_PODCAST_PLACEMENTS)
            order = list(dict.fromkeys([BOTTOM_CENTER_SAFE, preferred, *ALLOWED_PODCAST_PLACEMENTS]))
            candidate = min(eligible, key=lambda n: (metrics[n]["score"], order.index(n)))
            held = max(0.0, start - switched_at) if previous else 0.0

            staleness = (start - last_reliable_time) if last_reliable_time is not None else 999.0

            if not self.is_podcast:
                candidate = final = BOTTOM_CENTER_SAFE
                reason = "non_podcast_category"
            elif not sampled:
                # Step 3: Attempt to retain previous anchor if recent evidence was safe
                if (previous is not None and last_reliable_time is not None
                        and staleness <= config.max_stale_evidence_seconds
                        and last_reliable_anchor_safe):
                    candidate, final = BOTTOM_CENTER_SAFE, previous
                    reason = "retained_previous_anchor_zero_samples"
                    retained_during_uncertainty = True
                else:
                    candidate = final = BOTTOM_CENTER_SAFE
                    reason = "no_visual_samples"
            elif uncertain:
                # Confirmed unsafe requires reliable detection of person in previous anchor
                confirmed_unsafe = (
                    previous is not None
                    and count in (1, 2)
                    and detection_confidence >= config.min_detection_confidence
                    and metrics[previous]["unsafe"]
                )
                if confirmed_unsafe:
                    final, reason = select_stable_anchor(metrics, candidate, previous, held, config)
                elif (self.is_podcast and previous is not None and count in (1, 2)
                      and detection_confidence >= config.min_detection_confidence
                      and not metrics[previous]["unsafe"]):
                    candidate, final, reason = BOTTOM_CENTER_SAFE, previous, "uncertain_composition_retained"
                elif (previous is not None and last_reliable_time is not None
                      and staleness <= config.max_stale_evidence_seconds
                      and last_reliable_anchor_safe):
                    candidate, final = BOTTOM_CENTER_SAFE, previous
                    reason = "uncertainty_retained_safe_anchor"
                    retained_during_uncertainty = True
                elif staleness > config.max_stale_evidence_seconds and previous is not None and previous != BOTTOM_CENTER_SAFE:
                    candidate = final = BOTTOM_CENTER_SAFE
                    reason = "stale_evidence_fallback"
                    stale_evidence_fallback = True
                else:
                    candidate = final = BOTTOM_CENTER_SAFE
                    reason = "uncertain_detection"
            else:
                final, reason = select_stable_anchor(metrics, candidate, previous, held, config)
                if zero_sample_recovered and reason in ("current_best", "initial_selection"):
                    reason = "borrowed_sample_selection"

            # Update reliable state tracking
            if sampled and detection_confidence >= config.min_detection_confidence and count in (1, 2):
                last_reliable_time = max(f.timestamp for f in sampled)
                last_reliable_anchor_safe = not metrics[final]["unsafe"]

            improvement = metrics[previous]["score"] - metrics[candidate]["score"] if previous else 0.0
            results.append(PlacementPlan(caption_plan=plan, placement=coordinates[final],
                                         scores={n: m["score"] for n, m in metrics.items()}))
            decisions.append(PodcastPlacementDecision(
                timestamp=round(start, 3), detected_person_count=count,
                coarse_person_centers=centers, center_gap_safe=not metrics[CENTER_MIDDLE]["unsafe"],
                candidate_placement=candidate, previous_placement=previous, final_placement=final,
                confidence=confidence, fallback_reason=reason if uncertain or not self.is_podcast else "",
                shot_id=shot_id, shot_locked_placement=final, candidate_metrics=metrics,
                selection_reason=reason, score_improvement=improvement, held_seconds=held,
                zero_sample_recovered=zero_sample_recovered,
                retained_during_uncertainty=retained_during_uncertainty,
                stale_evidence_fallback=stale_evidence_fallback))

            if final != previous:
                switched_at = start
            previous, previous_start = final, start

        return results, decisions


def trim_post_speech_tails_at_cuts(
    states: list[SubtitleState],
    plans: list[CaptionPlan],
    cut_timestamps: Sequence[float],
) -> tuple[list[SubtitleState], list[dict]]:
    """Expire silent visual holds at cut boundaries; speech is never truncated."""
    if not states or not plans or not cut_timestamps:
        return states, []

    owners = {(w.start, w.end): i for i, p in enumerate(plans) for w in p.caption.words}
    speech_ends = {
        i: max((w.end for w in p.caption.words), default=p.caption.end)
        for i, p in enumerate(plans)
    }

    cuts = sorted(cut_timestamps)
    trimmed_states: list[SubtitleState] = []
    trim_records: list[dict] = []

    for state in states:
        indices = {owners[(w.raw_start, w.raw_end)] for w in state.rendered_words if (w.raw_start, w.raw_end) in owners}
        if len(indices) != 1:
            trimmed_states.append(state)
            continue

        plan_idx = indices.pop()
        speech_end = speech_ends[plan_idx]

        if state.end > speech_end:
            post_cut = next((c for c in cuts if speech_end <= c < state.end), None)
            if post_cut is not None:
                if state.start < post_cut:
                    trimmed_states.append(replace(state, end=post_cut))
                    trim_records.append({
                        "plan_index": plan_idx,
                        "caption_text": plans[plan_idx].caption.text,
                        "speech_end": speech_end,
                        "original_state_start": state.start,
                        "original_state_end": state.end,
                        "trimmed_end": post_cut,
                        "cut_timestamp": post_cut,
                        "clipped_duration": state.end - post_cut,
                    })
                continue

        trimmed_states.append(state)

    return trimmed_states, trim_records
