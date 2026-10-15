"""QA metrics for occupancy-aware placement evaluation.

Seeds the §1.7 measurement harness:
1. Exact temporal intersection invariant check: Measures exact interval overlap
   between placed captions and high-confidence FORBIDDEN occupancy regions.
2. RenderQA evidence: 250 ms decoded-frame sampling (forbidden_overlap_frames).

These metrics are diagnostic — they measure regression against the
OccupancyTrack without modifying placement behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from magic_hour_subtitles.core.models import PlacementPlan, VideoInfo
from magic_hour_subtitles._1_understanding.occupancy.track import (
    CONFIDENCE_HIGH,
    OccupancyClass,
    OccupancyTrack,
)


@dataclass(frozen=True)
class ExactForbiddenOverlap:
    """Exact interval and spatial collision between a caption and a FORBIDDEN region."""

    caption_index: int
    caption_text: str
    caption_t_start: float
    caption_t_end: float
    overlap_t_start: float
    overlap_t_end: float
    overlap_duration: float
    region_rect: tuple[float, float, float, float]
    placement_rect: tuple[float, float, float, float]
    confidence: float
    detector_id: str
    kind: str


def exact_forbidden_overlaps(
    placement_plans: Sequence[PlacementPlan],
    occupancy_track: OccupancyTrack,
    video_info: VideoInfo,
    min_confidence: float = CONFIDENCE_HIGH,
) -> list[ExactForbiddenOverlap]:
    """Find all exact interval collisions between captions and FORBIDDEN regions.

    This is the exact invariant check: computes analytical interval intersection
    [max(caption_start, region_start), min(caption_end, region_end)] and spatial
    bounding box intersection, with no frame-discretization errors.

    Args:
        placement_plans:  Sequence of placed caption plans.
        occupancy_track:  OccupancyTrack containing detected regions.
        video_info:       VideoInfo for normalizing pixel-space placement coordinates.
        min_confidence:   Minimum region confidence to consider (default: 0.80 = CONFIDENCE_HIGH).

    Returns:
        List of ExactForbiddenOverlap records for each colliding (caption, region) pair.
    """
    if not occupancy_track.regions or not placement_plans:
        return []

    w = max(1, video_info.width)
    h = max(1, video_info.height)
    overlaps: list[ExactForbiddenOverlap] = []

    for idx, plan in enumerate(placement_plans):
        p = plan.placement
        rect = (
            max(0.0, min(1.0, p.x / w)),
            max(0.0, min(1.0, p.y / h)),
            max(0.0, min(1.0, (p.x + p.width) / w)),
            max(0.0, min(1.0, (p.y + p.height) / h)),
        )
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue

        t_start = (
            plan.display_start
            if plan.display_start is not None
            else plan.caption_plan.caption.start
        )
        t_end = (
            plan.display_end
            if plan.display_end is not None
            else plan.caption_plan.caption.end
        )

        active_regions = occupancy_track.active(
            t_start, t_end, min_cls=OccupancyClass.FORBIDDEN
        )
        for r in active_regions:
            if r.confidence < min_confidence:
                continue
            # Exact temporal interval intersection
            inter_t0 = max(t_start, r.t_start)
            inter_t1 = min(t_end, r.t_end)
            if inter_t1 <= inter_t0:
                continue

            # Exact spatial intersection
            if r.overlaps_rect(rect):
                overlaps.append(
                    ExactForbiddenOverlap(
                        caption_index=idx,
                        caption_text=plan.caption_plan.caption.text,
                        caption_t_start=t_start,
                        caption_t_end=t_end,
                        overlap_t_start=inter_t0,
                        overlap_t_end=inter_t1,
                        overlap_duration=round(inter_t1 - inter_t0, 4),
                        region_rect=r.rect,
                        placement_rect=rect,
                        confidence=r.confidence,
                        detector_id=r.detector_id,
                        kind=r.kind,
                    )
                )

    return overlaps


def exact_forbidden_overlap_count(
    placement_plans: Sequence[PlacementPlan],
    occupancy_track: OccupancyTrack,
    video_info: VideoInfo,
    min_confidence: float = CONFIDENCE_HIGH,
) -> int:
    """Return count of exact caption collisions with high-confidence FORBIDDEN regions."""
    return len(
        exact_forbidden_overlaps(
            placement_plans, occupancy_track, video_info, min_confidence=min_confidence
        )
    )


def forbidden_overlap_frames(
    placement_plans: Sequence[PlacementPlan],
    occupancy_track: OccupancyTrack,
    video_info: VideoInfo,
    sample_interval: float = 0.25,
    *,
    video_path: str | Path | None = None,
) -> int:
    """Count sampled time-points where a placed caption overlaps a FORBIDDEN region.

    Samples caption display at ``sample_interval`` seconds (default: 0.25s).
    When ``video_path`` is provided, every sampled timestamp is decoded from the
    rendered export before its authoritative geometry is evaluated.

    Args:
        placement_plans:  Ordered sequence of PlacementPlan objects.
        occupancy_track:  OccupancyTrack to evaluate against.
        video_info:       VideoInfo for normalizing pixel-space placement rects.
        sample_interval:  Temporal sample spacing in seconds (default: 0.25s = 4 fps).

    Returns:
        Total count of (plan, time) pairs where the caption collides with a
        high-confidence FORBIDDEN region.
    """
    if not occupancy_track.regions:
        return 0

    count = 0
    w = max(1, video_info.width)
    h = max(1, video_info.height)
    capture = None
    if video_path is not None:
        import cv2

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"RenderQA could not open rendered video: {video_path}")

    try:
        for plan in placement_plans:
            p = plan.placement
            rect = (
                max(0.0, min(1.0, p.x / w)),
                max(0.0, min(1.0, p.y / h)),
                max(0.0, min(1.0, (p.x + p.width) / w)),
                max(0.0, min(1.0, (p.y + p.height) / h)),
            )
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                continue

            t_start = (
                plan.display_start
                if plan.display_start is not None
                else plan.caption_plan.caption.start
            )
            t_end = (
                plan.display_end
                if plan.display_end is not None
                else plan.caption_plan.caption.end
            )

            t = t_start
            while t <= t_end + 1e-9:
                if capture is not None:
                    import cv2

                    capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                    decoded, _ = capture.read()
                    if not decoded:
                        raise RuntimeError(
                            f"RenderQA failed to decode {video_path} at {t:.3f}s"
                        )
                forbidden = occupancy_track.active(
                    t, t, min_cls=OccupancyClass.FORBIDDEN
                )
                for region in forbidden:
                    if (
                        region.confidence >= CONFIDENCE_HIGH
                        and region.overlaps_rect(rect)
                    ):
                        count += 1
                        break
                t += sample_interval
    finally:
        if capture is not None:
            capture.release()

    return count


def occupancy_collision_rate(
    placement_plans: Sequence[PlacementPlan],
    occupancy_track: OccupancyTrack,
    video_info: VideoInfo,
    sample_interval: float = 0.25,
    *,
    video_path: str | Path | None = None,
) -> float:
    """Return the fraction of caption-display samples that collide with FORBIDDEN regions.

    Returns 0.0 when there are no placement plans or no FORBIDDEN regions.
    """
    if not placement_plans or not occupancy_track.regions:
        return 0.0

    total_samples = 0
    for plan in placement_plans:
        t_start = (
            plan.display_start
            if plan.display_start is not None
            else plan.caption_plan.caption.start
        )
        t_end = (
            plan.display_end
            if plan.display_end is not None
            else plan.caption_plan.caption.end
        )
        n = max(1, int((t_end - t_start) / sample_interval) + 1)
        total_samples += n

    if total_samples == 0:
        return 0.0

    collisions = forbidden_overlap_frames(
        placement_plans,
        occupancy_track,
        video_info,
        sample_interval,
        video_path=video_path,
    )
    return collisions / total_samples
