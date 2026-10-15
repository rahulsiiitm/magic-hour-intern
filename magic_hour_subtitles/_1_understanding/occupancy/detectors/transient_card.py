"""TransientCardDetector — Layer 1 occupancy detector.

Detects transient modal/card overlays (subscribe buttons, lower-thirds,
sponsor bugs, call-to-action cards) using a five-signal conjunction.
All evidence comes from gray_map on FrameAnalysis; no second video decode.

Five-signal conjunction from the historical occupancy design:
  1. Flat interior:     low mean Sobel gradient over the candidate region
  2. Rectangular:      bounding-box fill ratio >= RECT_THRESHOLD (0.82)
  3. Plausible geometry: normalized area [AREA_MIN, AREA_MAX], aspect [ASPECT_MIN, ASPECT_MAX]
  4. Temporal support:  candidate appears in >= MIN_FRAME_COUNT sampled frames
  5. Corroboration:     luminance discontinuity >= LUM_DISC_MIN at region boundary

Confidence tiers (§5.4):
  >= CONFIDENCE_HIGH (0.80)   → OccupancyClass.FORBIDDEN  (hard exclusion)
  >= CONFIDENCE_MEDIUM (0.50) → OccupancyClass.COSTLY     (strong cost penalty)
  < CONFIDENCE_MEDIUM         → region not emitted

Single-frame guard: regions seen in only one sampled frame are capped at 0.65
(cannot reach hard FORBIDDEN regardless of signal strength). This prevents
false positives from single bright frames (glare, flash).
"""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np

from magic_hour_subtitles.core.models import FrameAnalysis, VideoInfo

from ..track import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    OccupancyClass,
    OccupancyRegion,
    make_evidence,
)

_log = logging.getLogger(__name__)

# ── Detector identity ──────────────────────────────────────────────────────────
DETECTOR_ID = "transient_card.v1"
DETECTOR_VERSION = "1.0.0"

# ── Detection thresholds ───────────────────────────────────────────────────────
# Flat interior: mean absolute Sobel gradient inside the candidate region,
# normalized to [0, 1] (dividing raw gradient by 255). Cards have very low
# interior gradients (near-solid color fill). Threshold chosen conservatively
# to avoid misclassifying textured objects.
GRADIENT_THRESHOLD_NORM = 0.12   # <= 30.6 / 255

# Rectangular fill: component area / bounding-box area. Cards are geometrically
# clean rectangles; natural regions are irregular.
RECT_THRESHOLD = 0.70

# Plausible size as fraction of total frame pixels.
AREA_MIN = 0.004    # 0.4 % — smaller would be an icon or badge
AREA_MAX = 0.25     # 25 % — larger is a screen takeover (different class)

# Aspect ratio (width / height). Typical overlay cards are wider-than-tall.
ASPECT_MIN = 1.2
ASPECT_MAX = 12.0

# Temporal: minimum number of distinct sampled frames in which the candidate
# must appear before it can be emitted at any confidence level.
MIN_FRAME_COUNT = 2

# Maximum gap between appearances before a temporal track is closed.
MAX_TRACK_GAP_SECONDS = 1.5

# Maximum duration for a transient card before it is considered persistent.
MAX_TRANSIENT_DURATION_SECONDS = 15.0

# Single-frame confidence cap: a region seen in only one frame is capped here
# even if signals are perfect (prevents glare / flash false positives).
SINGLE_FRAME_CONFIDENCE_CAP = 0.65

# Luminance discontinuity: mean |inside gray - outside gray| / 255 at the
# expanded border region. Cards have a strong luminance step at their edge.
LUM_DISC_MIN = 0.10   # at least 25.5 / 255 difference

# Morphological closing kernel size for filling text-stroke gaps inside cards.
CLOSE_KERNEL_SIZE = 3

# Border dilation size for measuring luminance discontinuity.
BORDER_DILATION_PX = 5

# IoU threshold for matching candidate rects across frames into temporal tracks.
IOU_MATCH_THRESHOLD = 0.45

# Morphological opening to remove isolated noise before component analysis.
OPEN_KERNEL_SIZE = 2


class TransientCardDetector:
    """Detects transient modal/card overlays using gray_map.

    Implements the OccupancyDetector protocol.
    """

    id: str = DETECTOR_ID
    version: str = DETECTOR_VERSION

    def detect(
        self,
        frames: Sequence[FrameAnalysis],
        video_info: VideoInfo,
    ) -> list[OccupancyRegion]:
        """Detect transient card overlays in the sampled frames.

        Returns an empty list when gray_map is unavailable on all frames
        (backward compatibility with legacy FrameAnalysis objects).
        """
        frames_with_gray = [f for f in frames if f.gray_map is not None]
        if not frames_with_gray:
            return []

        # Per-frame flat-region candidates
        per_frame: list[tuple[float, list[dict]]] = []
        for frame in frames_with_gray:
            candidates = _detect_flat_regions(frame.gray_map)
            per_frame.append((frame.timestamp, candidates))

        # Merge candidates across frames into temporal tracks
        tracks = _build_temporal_tracks(per_frame)

        # Convert tracks to OccupancyRegions
        regions: list[OccupancyRegion] = []
        for track in tracks:
            region = _track_to_region(track)
            if region is not None:
                regions.append(region)

        # Corroboration: recurrence of the same geometry elsewhere in the timeline (§5.4 signal 5)
        # When two distinct occurrences share near-identical geometry (IoU >= 0.70) separated
        # by >= 3 seconds, that confirms a programmed template/modal and boosts confidence.
        if len(regions) >= 2:
            recurrent_indices: set[int] = set()
            for i, r1 in enumerate(regions):
                for j, r2 in enumerate(regions):
                    if i != j and abs(r1.t_start - r2.t_start) >= 3.0:
                        if _iou(r1.rect, r2.rect) >= 0.70:
                            recurrent_indices.add(i)
                            recurrent_indices.add(j)

            boosted: list[OccupancyRegion] = []
            for idx, r in enumerate(regions):
                if idx in recurrent_indices:
                    new_conf = min(1.0, r.confidence + 0.10)
                    new_cls = (
                        OccupancyClass.FORBIDDEN
                        if new_conf >= CONFIDENCE_HIGH
                        else OccupancyClass.COSTLY
                    )
                    ev_dict = dict(r.evidence)
                    ev_dict["recurrence_corroborated"] = 1
                    boosted.append(
                        OccupancyRegion(
                            rect=r.rect,
                            kind=r.kind,
                            cls=new_cls,
                            confidence=new_conf,
                            t_start=r.t_start,
                            t_end=r.t_end,
                            detector_id=r.detector_id,
                            evidence=make_evidence(**ev_dict),
                        )
                    )
                else:
                    boosted.append(r)
            regions = boosted

        return regions


# ── Per-frame detection ────────────────────────────────────────────────────────

def _detect_flat_regions(gray_map: np.ndarray) -> list[dict]:
    """Return flat-region and overlay-card candidates in one frame.

    Extracts candidates via two complementary passes:
      1. Low-gradient flat mask (uniform rectangular plates without text)
      2. High-contrast thresholding with morphological closing (cards/modals
         containing text, logos, or call-to-action buttons)

    Each candidate is a dict with keys:
        rect_norm       (x0, y0, x1, y1) normalized to [0, 1]
        area_ratio      fraction of frame pixels
        rectangularity  component_area / bbox_area
        gradient_norm   mean Sobel gradient / 255 inside the region
        uniform_fraction fraction of pixels near median luminance
        lum_disc        luminance discontinuity at region boundary / 255
    """
    if gray_map is None or gray_map.size == 0:
        return []

    map_h, map_w = gray_map.shape[:2]
    total_pixels = map_h * map_w

    candidates: list[dict] = []
    seen_rects: list[tuple[float, float, float, float]] = []

    # Compute Sobel gradient magnitude
    sobel_x = cv2.Sobel(gray_map, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_map, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    def _eval_components(mask: np.ndarray) -> None:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            area_ratio = area / total_pixels

            if area_ratio < AREA_MIN or area_ratio > AREA_MAX:
                continue

            bx = int(stats[label_idx, cv2.CC_STAT_LEFT])
            by = int(stats[label_idx, cv2.CC_STAT_TOP])
            bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])

            if bh == 0 or bw == 0:
                continue

            aspect = bw / bh
            if aspect < ASPECT_MIN or aspect > ASPECT_MAX:
                continue

            bbox_area = bw * bh
            rectangularity = area / bbox_area
            if rectangularity < RECT_THRESHOLD:
                continue

            rect_norm = (
                bx / map_w,
                by / map_h,
                (bx + bw) / map_w,
                (by + bh) / map_h,
            )

            # Deduplicate near-identical rects within the frame
            is_dup = False
            for r in seen_rects:
                if max(abs(rect_norm[k] - r[k]) for k in range(4)) < 0.04:
                    is_dup = True
                    break
            if is_dup:
                continue

            comp_mask = labels == label_idx
            lum_disc = _luminance_discontinuity(gray_map, comp_mask, BORDER_DILATION_PX)
            if lum_disc < LUM_DISC_MIN:
                continue

            eroded = cv2.erode(comp_mask.astype(np.uint8), np.ones((3, 3), np.uint8))
            interior_mask = (eroded > 0) if eroded.any() else comp_mask
            region_gradient = gradient[interior_mask]
            mean_gradient_norm = (
                float(region_gradient.mean()) / 255.0 if region_gradient.size else 1.0
            )

            in_vals = gray_map[comp_mask]
            median_val = float(np.median(in_vals)) if in_vals.size else 0.0
            uniform_fraction = (
                float(np.mean(abs(in_vals - median_val) <= 15.0)) if in_vals.size else 0.0
            )

            seen_rects.append(rect_norm)
            candidates.append({
                "rect_norm": rect_norm,
                "area_ratio": area_ratio,
                "aspect": aspect,
                "rectangularity": rectangularity,
                "gradient_norm": mean_gradient_norm,
                "uniform_fraction": uniform_fraction,
                "lum_disc": lum_disc,
            })

    # Pass 1: Low-gradient flat mask (uniform solid plates)
    raw_threshold = GRADIENT_THRESHOLD_NORM * 255.0
    flat_mask = (gradient < raw_threshold).astype(np.uint8)
    open_k = np.ones((OPEN_KERNEL_SIZE, OPEN_KERNEL_SIZE), np.uint8)
    flat_mask = cv2.morphologyEx(flat_mask, cv2.MORPH_OPEN, open_k)
    close_k = np.ones((CLOSE_KERNEL_SIZE, CLOSE_KERNEL_SIZE), np.uint8)
    flat_closed = cv2.morphologyEx(flat_mask, cv2.MORPH_CLOSE, close_k)
    _eval_components(flat_closed)

    # Pass 2: High-contrast thresholding with morphological closing (cards with internal text/icons)
    close_rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    for t_val in (170, 190, 210):
        bright_mask = (gray_map > t_val).astype(np.uint8) * 255
        bright_closed = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, close_rect_k)
        _eval_components(bright_closed)

    for t_val in (50, 70):
        dark_mask = (gray_map < t_val).astype(np.uint8) * 255
        dark_closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, close_rect_k)
        _eval_components(dark_closed)

    return candidates


def _luminance_discontinuity(
    gray_map: np.ndarray,
    region_mask: np.ndarray,
    border_px: int,
) -> float:
    """Mean |interior gray - border gray| / 255 at the expanded boundary."""
    dilation_k = np.ones((border_px, border_px), np.uint8)
    dilated = cv2.dilate(region_mask.astype(np.uint8), dilation_k, iterations=1)
    border_mask = dilated.astype(bool) & ~region_mask

    interior_gray = gray_map[region_mask]
    if interior_gray.size == 0:
        return 0.0
    mean_interior = float(interior_gray.mean())

    border_gray = gray_map[border_mask]
    if border_gray.size == 0:
        return 0.0
    mean_border = float(border_gray.mean())

    return abs(mean_interior - mean_border) / 255.0


# ── Temporal tracking ──────────────────────────────────────────────────────────

def _iou(rect_a: tuple, rect_b: tuple) -> float:
    ax0, ay0, ax1, ay1 = rect_a
    bx0, by0, bx1, by1 = rect_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - intersection
    return intersection / union if union > 1e-9 else 0.0


def _build_temporal_tracks(
    per_frame: list[tuple[float, list[dict]]],
) -> list[dict]:
    """Group per-frame candidates into temporal tracks via greedy IoU matching.

    Tracks age out when absent for > MAX_TRACK_GAP_SECONDS, ensuring t_start
    and t_end accurately delimit individual transient occurrences.
    """
    active: list[dict] = []
    completed: list[dict] = []

    for timestamp, candidates in per_frame:
        # Age out tracks whose last appearance is older than MAX_TRACK_GAP_SECONDS
        still_active: list[dict] = []
        for track in active:
            if timestamp - track["t_end"] > MAX_TRACK_GAP_SECONDS:
                completed.append(track)
            else:
                still_active.append(track)
        active = still_active

        matched_track_indices: set[int] = set()

        for cand in candidates:
            best_iou = 0.0
            best_idx = -1
            for i, track in enumerate(active):
                if i in matched_track_indices:
                    continue
                iou = _iou(cand["rect_norm"], track["rect"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_iou >= IOU_MATCH_THRESHOLD and best_idx >= 0:
                track = active[best_idx]
                n = len(track["frames"])
                old_rect = track["rect"]
                new_rect = tuple(
                    (old_rect[i] * n + cand["rect_norm"][i]) / (n + 1)
                    for i in range(4)
                )
                track["rect"] = new_rect
                track["t_end"] = timestamp
                track["frames"].append({"timestamp": timestamp, **cand})
                matched_track_indices.add(best_idx)
            else:
                active.append({
                    "rect": cand["rect_norm"],
                    "t_start": timestamp,
                    "t_end": timestamp,
                    "frames": [{"timestamp": timestamp, **cand}],
                })

    return completed + active


# ── Region emission ────────────────────────────────────────────────────────────

def _track_to_region(track: dict) -> OccupancyRegion | None:
    """Convert a temporal track to an OccupancyRegion, or None if below threshold."""
    frames = track["frames"]
    frame_count = len(frames)

    if frame_count < MIN_FRAME_COUNT:
        # Signal 4: temporal support requirement — not met
        return None

    duration = float(track["t_end"]) - float(track["t_start"])
    # Transient cards have bounded duration; longer ones belong to PersistentOverlayDetector
    if duration > MAX_TRANSIENT_DURATION_SECONDS:
        return None

    # Aggregate signal means across all track frames
    mean_gradient = float(np.mean([f["gradient_norm"] for f in frames]))
    mean_uniform = float(np.mean([f.get("uniform_fraction", 0.0) for f in frames]))
    mean_rect = float(np.mean([f["rectangularity"] for f in frames]))
    mean_lum = float(np.mean([f["lum_disc"] for f in frames]))
    mean_area = float(np.mean([f["area_ratio"] for f in frames]))

    # Flatness score: either low interior gradient (solid bar) OR high uniform background fraction (card with text)
    flatness = max(
        max(0.0, 1.0 - mean_gradient / GRADIENT_THRESHOLD_NORM),
        min(1.0, mean_uniform),
    )

    # Rectangularity score: normalized to [0, 1] in range [RECT_THRESHOLD, 1]
    rect_score = min(1.0, max(0.0, (mean_rect - RECT_THRESHOLD) / (1.0 - RECT_THRESHOLD)))

    # Luminance discontinuity score
    lum_score = min(1.0, mean_lum / (LUM_DISC_MIN * 2.0))

    # Temporal score: more frames → more confident, saturates at 6
    temporal_score = min(1.0, frame_count / 6.0)

    # Size plausibility: optimal size 1–15 % of frame
    size_score = 1.0 if 0.01 <= mean_area <= 0.15 else 0.75

    raw_confidence = (
        0.35 * flatness
        + 0.20 * rect_score
        + 0.25 * lum_score
        + 0.10 * temporal_score
        + 0.10 * size_score
    )

    # Single-frame cap (safety invariant — already checked above, but defensive)
    if frame_count < 2:
        raw_confidence = min(SINGLE_FRAME_CONFIDENCE_CAP, raw_confidence)

    confidence = max(0.0, min(1.0, raw_confidence))

    if confidence < CONFIDENCE_MEDIUM:
        return None  # below minimum useful threshold — do not emit

    cls = (
        OccupancyClass.FORBIDDEN
        if confidence >= CONFIDENCE_HIGH
        else OccupancyClass.COSTLY
    )

    # Compute median rect for stability (running mean can drift with IoU gaps)
    all_rects = [f["rect_norm"] for f in frames]
    stable_rect: tuple[float, float, float, float] = (
        float(np.median([r[0] for r in all_rects])),
        float(np.median([r[1] for r in all_rects])),
        float(np.median([r[2] for r in all_rects])),
        float(np.median([r[3] for r in all_rects])),
    )

    # Clamp to valid normalized range
    x0, y0, x1, y1 = stable_rect
    x0 = max(0.0, min(x0, 1.0))
    y0 = max(0.0, min(y0, 1.0))
    x1 = max(0.0, min(x1, 1.0))
    y1 = max(0.0, min(y1, 1.0))
    if x1 <= x0 or y1 <= y0:
        return None

    return OccupancyRegion(
        rect=(x0, y0, x1, y1),
        kind="modal",
        cls=cls,
        confidence=confidence,
        t_start=float(track["t_start"]),
        t_end=float(track["t_end"]),
        detector_id=DETECTOR_ID,
        evidence=make_evidence(
            frame_count=frame_count,
            gradient_norm=round(mean_gradient, 4),
            uniform_fraction=round(mean_uniform, 4),
            lum_disc=round(mean_lum, 4),
            rectangularity=round(mean_rect, 4),
            area_ratio=round(mean_area, 4),
            flatness_score=round(flatness, 4),
            rect_score=round(rect_score, 4),
            lum_score=round(lum_score, 4),
            temporal_score=round(temporal_score, 4),
            size_score=round(size_score, 4),
        ),
    )
