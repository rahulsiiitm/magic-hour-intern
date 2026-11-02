"""PersistentOverlayDetector — Layer 1 occupancy detector.

Detects persistent overlays that appear across multiple camera shots:
disclosure cards, sponsor/branding bugs, channel branding, watermarks.
All evidence comes from gray_map on FrameAnalysis; no second video decode.

Shot-aware confidence ladder from the historical occupancy design:
  High confidence (>= 0.80, FORBIDDEN):
      Stable geometry (IoU >= 0.70) across >= 2 distinct camera shots,
      with strong flatness + luminance discontinuity.
  Medium confidence (0.50–0.79, COSTLY):
      Stable within a single shot with reasonable flatness + border contrast.
  Low confidence (< 0.50):
      Not emitted.

Static-wall discrimination:
  Large-area flat regions (> STATIC_WALL_AREA_MAX) are rejected regardless
  of shot recurrence — studio backgrounds are large, overlay cards are bounded.
  Regions without a clear luminance discontinuity at their boundary are not
  promoted to cross-shot FORBIDDEN because static walls have no border step.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from magic_hour_subtitles.core.models import FrameAnalysis, VideoInfo

from ..track import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    OccupancyClass,
    OccupancyRegion,
    make_evidence,
    rect_iou,
)
from .transient_card import (
    AREA_MAX,
    AREA_MIN,
    ASPECT_MAX,
    ASPECT_MIN,
    BORDER_DILATION_PX,
    GRADIENT_THRESHOLD_NORM,
    LUM_DISC_MIN,
    RECT_THRESHOLD,
    _detect_flat_regions,
    _luminance_discontinuity,
)

_log = logging.getLogger(__name__)

# ── Detector identity ──────────────────────────────────────────────────────────
DETECTOR_ID = "persistent_overlay.v1"
DETECTOR_VERSION = "1.0.0"

# ── Static-wall discrimination ────────────────────────────────────────────────
# Regions larger than this fraction of the frame are assumed to be background
# studio walls rather than bounded overlay cards.
STATIC_WALL_AREA_MAX = 0.30

# Cross-shot match: minimum IoU for a region to be considered the "same"
# overlay across two different shots.
CROSS_SHOT_IOU = 0.60

# Minimum fraction of a shot's sampled frames in which a candidate must appear
# to be considered "stable within that shot".
SHOT_STABILITY_FRACTION = 0.60

# Minimum number of distinct shots a region must appear in for high confidence.
MIN_CROSS_SHOT_COUNT = 2


class PersistentOverlayDetector:
    """Detects persistent overlay elements using gray_map and scene_cut evidence.

    Implements the OccupancyDetector protocol.
    """

    id: str = DETECTOR_ID
    version: str = DETECTOR_VERSION

    def detect(
        self,
        frames: Sequence[FrameAnalysis],
        video_info: VideoInfo,
    ) -> list[OccupancyRegion]:
        """Detect persistent overlays via cross-shot stable region analysis.

        Returns an empty list when gray_map is unavailable on all frames.
        """
        frames_with_gray = [f for f in frames if f.gray_map is not None]
        if not frames_with_gray:
            return []

        # Group frames into shots using scene_cut flags
        shots = _group_into_shots(list(frames_with_gray))
        if not shots:
            return []

        # Compute stable regions per shot
        shot_regions: list[list[dict]] = []
        for shot_frames in shots:
            stable = _stable_regions_in_shot(shot_frames)
            shot_regions.append(stable)

        # Find regions that recur across shots (cross-shot match)
        regions: list[OccupancyRegion] = []

        for shot_idx, current_shot_regions in enumerate(shot_regions):
            for candidate in current_shot_regions:
                # Check if this candidate also appears in any other shot
                cross_shot_matches: list[dict] = []
                for other_idx, other_shot_regions in enumerate(shot_regions):
                    if other_idx == shot_idx:
                        continue
                    for other_cand in other_shot_regions:
                        if rect_iou(candidate["rect"], other_cand["rect"]) >= CROSS_SHOT_IOU:
                            cross_shot_matches.append(other_cand)
                            break  # one match per shot

                cross_shot_count = len(cross_shot_matches)
                region = _build_region(candidate, cross_shot_count)
                if region is not None:
                    regions.append(region)

        # Deduplicate: if two regions from different shots describe the same overlay,
        # keep only the one with the highest confidence and the widest t_start–t_end.
        regions = _deduplicate(regions)
        return regions


# ── Shot grouping ──────────────────────────────────────────────────────────────

def _group_into_shots(frames: list[FrameAnalysis]) -> list[list[FrameAnalysis]]:
    """Split frame list into shots at scene_cut boundaries."""
    if not frames:
        return []
    shots: list[list[FrameAnalysis]] = []
    current_shot: list[FrameAnalysis] = []
    for frame in frames:
        if frame.scene_cut and current_shot:
            shots.append(current_shot)
            current_shot = []
        current_shot.append(frame)
    if current_shot:
        shots.append(current_shot)
    return shots


# ── Per-shot stable region detection ──────────────────────────────────────────

def _stable_regions_in_shot(shot_frames: list[FrameAnalysis]) -> list[dict]:
    """Return regions stable in >= SHOT_STABILITY_FRACTION of this shot's frames.

    Each returned region dict:
        rect        (x0, y0, x1, y1) normalized, median across frames
        area_ratio  median area fraction
        gradient    median mean_gradient_norm
        lum_disc    median luminance discontinuity
        rectangularity  median
        frame_count  number of frames in which it appeared
        shot_span   (t_start, t_end) of the shot
        t_start     first timestamp of appearance
        t_end       last timestamp of appearance
    """
    n_frames = len(shot_frames)
    min_count = max(1, int(np.ceil(n_frames * SHOT_STABILITY_FRACTION)))

    if n_frames == 0:
        return []

    t_shot_start = shot_frames[0].timestamp
    t_shot_end = shot_frames[-1].timestamp

    # Per-frame candidates
    per_frame_cands: list[tuple[float, list[dict]]] = []
    for frame in shot_frames:
        cands = _detect_flat_regions(frame.gray_map)
        per_frame_cands.append((frame.timestamp, cands))

    # Accumulate candidate appearances by rect fingerprint (greedy IoU grouping)
    groups: list[dict] = []

    for timestamp, cands in per_frame_cands:
        for cand in cands:
            matched = False
            for group in groups:
                if rect_iou(cand["rect_norm"], group["rect"]) >= 0.50:
                    group["appearances"].append({"timestamp": timestamp, **cand})
                    matched = True
                    break
            if not matched:
                groups.append({
                    "rect": cand["rect_norm"],
                    "appearances": [{"timestamp": timestamp, **cand}],
                })

    stable: list[dict] = []
    for group in groups:
        app = group["appearances"]
        if len(app) < min_count:
            continue

        rects = [a["rect_norm"] for a in app]
        area_ratios = [a["area_ratio"] for a in app]
        # Static-wall rejection: reject if area too large
        mean_area = float(np.mean(area_ratios))
        if mean_area > STATIC_WALL_AREA_MAX:
            continue

        stable.append({
            "rect": (
                float(np.median([r[0] for r in rects])),
                float(np.median([r[1] for r in rects])),
                float(np.median([r[2] for r in rects])),
                float(np.median([r[3] for r in rects])),
            ),
            "area_ratio": mean_area,
            "gradient": float(np.mean([a["gradient_norm"] for a in app])),
            "lum_disc": float(np.mean([a["lum_disc"] for a in app])),
            "rectangularity": float(np.mean([a["rectangularity"] for a in app])),
            "frame_count": len(app),
            "t_start": float(app[0]["timestamp"]),
            "t_end": float(app[-1]["timestamp"]),
            "shot_span": (t_shot_start, t_shot_end),
        })

    return stable


# ── Region emission ────────────────────────────────────────────────────────────

def _build_region(candidate: dict, cross_shot_count: int) -> OccupancyRegion | None:
    """Build an OccupancyRegion from a shot-stable candidate and its cross-shot matches."""
    # Static-wall rejection: no significant luminance boundary → likely background
    if candidate["lum_disc"] < LUM_DISC_MIN * 0.8:
        return None

    flatness = max(0.0, 1.0 - candidate["gradient"] / GRADIENT_THRESHOLD_NORM)
    rect_score = min(1.0, max(0.0, (candidate["rectangularity"] - RECT_THRESHOLD) / (1.0 - RECT_THRESHOLD)))
    lum_score = min(1.0, candidate["lum_disc"] / (LUM_DISC_MIN * 2.0))

    if cross_shot_count >= MIN_CROSS_SHOT_COUNT:
        # Cross-shot bonus: recurrence across shots is strong evidence
        cross_shot_bonus = min(0.15, 0.05 * cross_shot_count)
        raw_confidence = (
            0.35 * flatness
            + 0.20 * rect_score
            + 0.30 * lum_score
            + cross_shot_bonus
        )
    else:
        # Single-shot: medium confidence only
        raw_confidence = (
            0.30 * flatness
            + 0.20 * rect_score
            + 0.25 * lum_score
        )
        # Single-shot cannot be hard FORBIDDEN
        raw_confidence = min(CONFIDENCE_HIGH - 0.01, raw_confidence)

    confidence = max(0.0, min(1.0, raw_confidence))

    if confidence < CONFIDENCE_MEDIUM:
        return None

    cls = (
        OccupancyClass.FORBIDDEN
        if confidence >= CONFIDENCE_HIGH
        else OccupancyClass.COSTLY
    )

    x0, y0, x1, y1 = candidate["rect"]
    x0 = max(0.0, min(x0, 1.0))
    y0 = max(0.0, min(y0, 1.0))
    x1 = max(0.0, min(x1, 1.0))
    y1 = max(0.0, min(y1, 1.0))
    if x1 <= x0 or y1 <= y0:
        return None

    return OccupancyRegion(
        rect=(x0, y0, x1, y1),
        kind="persistent_overlay",
        cls=cls,
        confidence=confidence,
        t_start=float(candidate["t_start"]),
        t_end=float(candidate["t_end"]),
        detector_id=DETECTOR_ID,
        evidence=make_evidence(
            area_ratio=round(candidate["area_ratio"], 4),
            cross_shot_count=cross_shot_count,
            flatness_score=round(flatness, 4),
            frame_count=candidate["frame_count"],
            gradient_norm=round(candidate["gradient"], 4),
            lum_disc=round(candidate["lum_disc"], 4),
            rect_score=round(rect_score, 4),
        ),
    )


def _deduplicate(regions: list[OccupancyRegion]) -> list[OccupancyRegion]:
    """Collapse near-duplicate regions (same overlay seen from multiple shots) into one.

    Two regions are considered duplicates if their rects have IoU >= CROSS_SHOT_IOU.
    We keep the highest-confidence one and extend its time interval.
    """
    if len(regions) <= 1:
        return regions

    merged: list[dict] = []
    used = [False] * len(regions)

    for i, r_i in enumerate(regions):
        if used[i]:
            continue
        group = [r_i]
        used[i] = True
        for j in range(i + 1, len(regions)):
            if used[j]:
                continue
            r_j = regions[j]
            if rect_iou(r_i.rect, r_j.rect) >= CROSS_SHOT_IOU:
                group.append(r_j)
                used[j] = True

        # Among the group, keep the highest-confidence region's attributes
        best = max(group, key=lambda r: r.confidence)
        t_start = min(r.t_start for r in group)
        t_end = max(r.t_end for r in group)

        merged.append({
            "region": best,
            "t_start": t_start,
            "t_end": t_end,
        })

    result: list[OccupancyRegion] = []
    for m in merged:
        r = m["region"]
        # Reconstruct with extended time interval if needed
        if m["t_start"] != r.t_start or m["t_end"] != r.t_end:
            from dataclasses import replace as dc_replace
            r = dc_replace(r, t_start=m["t_start"], t_end=m["t_end"])
        result.append(r)

    return result
