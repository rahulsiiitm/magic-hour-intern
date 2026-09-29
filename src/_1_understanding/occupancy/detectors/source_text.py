"""Geometry-only source-text occupancy detection from cached frame maps.

This detector deliberately identifies text-like structure without OCR.  It
groups small contrast edges into horizontal lines, groups compatible lines
into bounded blocks, and requires temporal geometry support before a block can
become hard-forbidden.  It never decodes video or loads a model.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from src.core.models import FrameAnalysis, VideoInfo

from ..track import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    OccupancyClass,
    OccupancyRegion,
    make_evidence,
)


DETECTOR_ID = "source_text_region.v1"
DETECTOR_VERSION = "1.0.0"

MIN_COMPONENTS = 4
MIN_LINE_WIDTH_RATIO = 0.12
MIN_BLOCK_AREA_RATIO = 0.004
FORBIDDEN_MIN_AREA_RATIO = 0.008
MAX_BLOCK_AREA_RATIO = 0.35
MAX_PERSON_OVERLAP = 0.55
SINGLE_FRAME_CONFIDENCE_CAP = 0.72


class SourceTextRegionDetector:
    """Detect bounded source-text regions using existing low-resolution maps."""

    id: str = DETECTOR_ID
    version: str = DETECTOR_VERSION

    def detect(
        self,
        frames: Sequence[FrameAnalysis],
        video_info: VideoInfo,
    ) -> list[OccupancyRegion]:
        del video_info  # Geometry is normalized from each cached map.
        usable = [
            frame for frame in frames
            if isinstance(frame.gray_map, np.ndarray) and frame.gray_map.size
        ]
        if not usable:
            return []

        tracks: list[dict] = []
        active: list[dict] = []
        shot_position = 0

        for frame in usable:
            if frame.scene_cut and active:
                tracks.extend(active)
                active = []
                shot_position = 0

            candidates = _detect_text_blocks(frame)
            matched_tracks: set[int] = set()
            matched_candidates: set[int] = set()
            ranked_matches: list[tuple[float, int, int]] = []
            for track_index, track in enumerate(active):
                for candidate_index, candidate in enumerate(candidates):
                    score = _geometry_match(track["last"]["rect"], candidate["rect"])
                    if score >= 0.45:
                        ranked_matches.append((-score, track_index, candidate_index))

            for negative_score, track_index, candidate_index in sorted(ranked_matches):
                if track_index in matched_tracks or candidate_index in matched_candidates:
                    continue
                track = active[track_index]
                candidate = candidates[candidate_index]
                if shot_position - track["last_position"] > 1:
                    continue
                track["observations"].append({
                    **candidate,
                    "timestamp": float(frame.timestamp),
                    "position": shot_position,
                    "match_score": -negative_score,
                })
                track["last"] = candidate
                track["last_position"] = shot_position
                matched_tracks.add(track_index)
                matched_candidates.add(candidate_index)

            still_active: list[dict] = []
            for track_index, track in enumerate(active):
                if track_index in matched_tracks or shot_position - track["last_position"] <= 1:
                    still_active.append(track)
                else:
                    tracks.append(track)
            active = still_active

            for candidate_index, candidate in enumerate(candidates):
                if candidate_index in matched_candidates:
                    continue
                observation = {
                    **candidate,
                    "timestamp": float(frame.timestamp),
                    "position": shot_position,
                    "match_score": 1.0,
                }
                active.append({
                    "observations": [observation],
                    "last": candidate,
                    "last_position": shot_position,
                })
            shot_position += 1

        tracks.extend(active)
        regions = [region for track in tracks if (region := _track_to_region(track))]
        return sorted(regions, key=lambda region: (region.t_start, region.rect))


def _detect_text_blocks(frame: FrameAnalysis) -> list[dict]:
    gray = frame.gray_map
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.uint8, copy=False)
    height, width = gray.shape[:2]
    if height < 8 or width < 16:
        return []

    if (
        isinstance(frame.clutter_map, np.ndarray)
        and frame.clutter_map.shape[:2] == gray.shape[:2]
        and frame.clutter_map.size
    ):
        supplied_edges = frame.clutter_map > 0
    else:
        supplied_edges = np.zeros_like(gray, dtype=bool)
    canny = cv2.Canny(gray, 60, 160) > 0
    edges = np.where(supplied_edges | canny, 255, 0).astype(np.uint8)

    contours, _hierarchy = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    glyphs: list[tuple[int, int, int, int, float, float]] = []
    for contour in contours:
        x, y, component_width, component_height = cv2.boundingRect(contour)
        if component_width * component_height < 2 or component_height < 1:
            continue
        if component_width > width * 0.25 or component_height > height * 0.18:
            continue
        aspect = component_width / max(1, component_height)
        if not 0.08 <= aspect <= 5.0:
            continue
        glyphs.append((
            x, y, component_width, component_height,
            x + component_width / 2, y + component_height / 2,
        ))
    # MSER recovers character interiors when Canny strokes touch a board line,
    # while remaining deterministic and bounded on the cached 160px luma map.
    mser = cv2.MSER_create(
        3, 2, max(20, int(width * height * 0.03)),
        0.25, 0.20, 100, 1.01, 0.003, 5,
    )
    _regions, mser_boxes = mser.detectRegions(gray)
    for x, y, component_width, component_height in mser_boxes:
        if component_width * component_height < 2 or component_height < 2:
            continue
        if component_width > width * 0.15 or component_height > height * 0.18:
            continue
        aspect = component_width / max(1, component_height)
        if not 0.08 <= aspect <= 4.0:
            continue
        glyphs.append((
            int(x), int(y), int(component_width), int(component_height),
            float(x + component_width / 2), float(y + component_height / 2),
        ))
    glyphs = _deduplicate_glyphs(glyphs)
    if len(glyphs) < MIN_COMPONENTS:
        return []

    glyph_mask = np.zeros_like(edges)
    for x, y, component_width, component_height, _cx, _cy in glyphs:
        cv2.rectangle(
            glyph_mask,
            (x, y),
            (min(width - 1, x + component_width), min(height - 1, y + component_height)),
            255,
            thickness=-1,
        )
    horizontal_gap = max(4, int(round(width * 0.04)))
    line_mask = cv2.dilate(
        glyph_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_gap, 1)),
        iterations=1,
    )
    line_count, _line_labels, line_stats, _ = cv2.connectedComponentsWithStats(
        line_mask, connectivity=8
    )
    lines: list[dict] = []
    for line in range(1, line_count):
        x, y, line_width, line_height, _area = line_stats[line]
        if line_width < width * MIN_LINE_WIDTH_RATIO or line_height < 2:
            continue
        if line_height > height * 0.22 or line_width / max(1, line_height) < 1.4:
            continue
        contained = [
            glyph for glyph in glyphs
            if x - 1 <= glyph[4] <= x + line_width + 1
            and y - 1 <= glyph[5] <= y + line_height + 1
        ]
        if len(contained) < MIN_COMPONENTS:
            continue
        raw = edges[y:y + line_height, x:x + line_width]
        edge_density = float(np.count_nonzero(raw)) / max(1, raw.size)
        values = gray[y:y + line_height, x:x + line_width]
        contrast = float(np.percentile(values, 90) - np.percentile(values, 10))
        if not 0.025 <= edge_density <= 0.55 or contrast < 30.0:
            continue
        lines.append({
            "rect_px": (x, y, x + line_width, y + line_height),
            "component_count": len(contained),
            "edge_density": edge_density,
        })

    groups: list[list[dict]] = []
    for line in sorted(lines, key=lambda item: (item["rect_px"][1], item["rect_px"][0])):
        for group in groups:
            if _line_compatible(group[-1]["rect_px"], line["rect_px"], width):
                group.append(line)
                break
        else:
            groups.append([line])

    bounded_groups: list[list[dict]] = []
    for group in groups:
        gx0 = min(line["rect_px"][0] for line in group)
        gy0 = min(line["rect_px"][1] for line in group)
        gx1 = max(line["rect_px"][2] for line in group)
        gy1 = max(line["rect_px"][3] for line in group)
        group_area = ((gx1 - gx0) * (gy1 - gy0)) / max(1, width * height)
        if group_area > MAX_BLOCK_AREA_RATIO and len(group) > 1:
            bounded_groups.extend([[line] for line in group])
        else:
            bounded_groups.append(group)

    blocks: list[dict] = []
    person = frame.person_map if isinstance(frame.person_map, np.ndarray) else None
    for group in bounded_groups:
        x0 = min(line["rect_px"][0] for line in group)
        y0 = min(line["rect_px"][1] for line in group)
        x1 = max(line["rect_px"][2] for line in group)
        y1 = max(line["rect_px"][3] for line in group)
        pad_x = max(1, int(round(width * 0.0125)))
        pad_y = max(1, int(round(height * 0.015)))
        x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        x1, y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
        area_ratio = ((x1 - x0) * (y1 - y0)) / max(1, width * height)
        if not MIN_BLOCK_AREA_RATIO <= area_ratio <= MAX_BLOCK_AREA_RATIO:
            continue
        block_height_ratio = (y1 - y0) / max(1, height)
        if len(group) == 1 and block_height_ratio < 0.13 and (x1 - x0) / max(1, y1 - y0) < 3.0:
            continue
        person_overlap = 0.0
        if person is not None and person.shape[:2] == gray.shape[:2]:
            person_region = person[y0:y1, x0:x1]
            if person_region.size:
                person_overlap = float(np.mean(person_region >= 128))
        blocks.append({
            "rect": (x0 / width, y0 / height, x1 / width, y1 / height),
            "component_count": sum(line["component_count"] for line in group),
            "line_count": len(group),
            "area_ratio": area_ratio,
            "edge_density": float(np.mean([line["edge_density"] for line in group])),
            "aspect_ratio": (x1 - x0) / max(1, y1 - y0),
            "person_overlap": person_overlap,
        })
    return _deduplicate_blocks(blocks)


def _deduplicate_glyphs(
    glyphs: list[tuple[int, int, int, int, float, float]],
) -> list[tuple[int, int, int, int, float, float]]:
    result: list[tuple[int, int, int, int, float, float]] = []
    for glyph in sorted(glyphs, key=lambda item: (item[1], item[0], item[2] * item[3])):
        x, y, width, height, cx, cy = glyph
        duplicate = False
        for existing in result:
            ex, ey, ew, eh, ecx, ecy = existing
            if abs(cx - ecx) <= 1.5 and abs(cy - ecy) <= 1.5:
                duplicate = True
                break
            if (
                ex <= x and ey <= y and ex + ew >= x + width and ey + eh >= y + height
                and width * height >= 0.60 * ew * eh
            ):
                duplicate = True
                break
        if not duplicate:
            result.append(glyph)
    return result


def _line_compatible(
    previous: tuple[int, int, int, int],
    current: tuple[int, int, int, int],
    frame_width: int,
) -> bool:
    px0, py0, px1, py1 = previous
    cx0, cy0, cx1, cy1 = current
    vertical_gap = cy0 - py1
    max_height = max(py1 - py0, cy1 - cy0)
    horizontal_overlap = max(0, min(px1, cx1) - max(px0, cx0))
    min_width = max(1, min(px1 - px0, cx1 - cx0))
    centers_close = abs((px0 + px1) / 2 - (cx0 + cx1) / 2) <= frame_width * 0.18
    horizontal_gap = max(0, max(cx0 - px1, px0 - cx1))
    same_band = (
        min(py1, cy1) - max(py0, cy0) >= max(1, int(round(max_height * 0.35)))
        and horizontal_gap <= max(4, int(round(frame_width * 0.10)))
    )
    return (
        same_band
        or (
            0 <= vertical_gap <= max(3, int(round(max_height * 1.8)))
            and (horizontal_overlap / min_width >= 0.20 or centers_close)
        )
    )


def _deduplicate_blocks(blocks: list[dict]) -> list[dict]:
    result: list[dict] = []
    for block in sorted(blocks, key=lambda item: (item["rect"][1], item["rect"][0])):
        if any(_rect_iou(block["rect"], existing["rect"]) >= 0.75 for existing in result):
            continue
        result.append(block)
    return result


def _geometry_match(rect_a: tuple[float, ...], rect_b: tuple[float, ...]) -> float:
    iou = _rect_iou(rect_a, rect_b)
    ay0, ay1 = rect_a[1], rect_a[3]
    by0, by1 = rect_b[1], rect_b[3]
    vertical_overlap = max(0.0, min(ay1, by1) - max(ay0, by0))
    vertical_union = max(ay1, by1) - min(ay0, by0)
    band_overlap = vertical_overlap / vertical_union if vertical_union > 0 else 0.0
    center_distance = abs((rect_a[0] + rect_a[2]) / 2 - (rect_b[0] + rect_b[2]) / 2)
    width_a, width_b = rect_a[2] - rect_a[0], rect_b[2] - rect_b[0]
    width_ratio = min(width_a, width_b) / max(width_a, width_b, 1e-6)
    band_score = min(band_overlap, width_ratio) if center_distance <= 0.15 else 0.0
    return max(iou, band_score)


def _rect_iou(rect_a: tuple[float, ...], rect_b: tuple[float, ...]) -> float:
    ix0, iy0 = max(rect_a[0], rect_b[0]), max(rect_a[1], rect_b[1])
    ix1, iy1 = min(rect_a[2], rect_b[2]), min(rect_a[3], rect_b[3])
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (rect_a[2] - rect_a[0]) * (rect_a[3] - rect_a[1])
    area_b = (rect_b[2] - rect_b[0]) * (rect_b[3] - rect_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _track_to_region(track: dict) -> OccupancyRegion | None:
    observations = track["observations"]
    support = len(observations)
    positions = sorted(observation["position"] for observation in observations)
    longest_run = 1
    current_run = 1
    for previous, current in zip(positions, positions[1:]):
        current_run = current_run + 1 if current == previous + 1 else 1
        longest_run = max(longest_run, current_run)
    span = max(1, positions[-1] - positions[0] + 1)
    persistence_fraction = support / span

    rects = [observation["rect"] for observation in observations]
    rect = tuple(float(np.median([item[index] for item in rects])) for index in range(4))
    component_count = int(round(float(np.median([
        observation["component_count"] for observation in observations
    ]))))
    line_count = int(round(float(np.median([
        observation["line_count"] for observation in observations
    ]))))
    area_ratio = float(np.median([observation["area_ratio"] for observation in observations]))
    edge_density = float(np.median([observation["edge_density"] for observation in observations]))
    aspect_ratio = float(np.median([observation["aspect_ratio"] for observation in observations]))
    person_overlap = float(np.median([observation["person_overlap"] for observation in observations]))
    stability = float(np.mean([observation["match_score"] for observation in observations[1:]])) if support > 1 else 0.0

    component_score = min(1.0, component_count / 8.0)
    line_score = min(1.0, 0.65 + 0.20 * max(0, line_count - 1))
    size_score = min(1.0, area_ratio / 0.015)
    edge_score = min(1.0, edge_density / 0.12)
    temporal_score = min(1.0, support / 3.0)
    confidence = (
        0.22 * component_score
        + 0.13 * line_score
        + 0.14 * size_score
        + 0.12 * edge_score
        + 0.18 * temporal_score
        + 0.16 * stability
        + 0.05 * persistence_fraction
    )
    if (
        support >= 2 and component_count >= 6 and aspect_ratio >= 2.2
        and person_overlap < MAX_PERSON_OVERLAP
    ):
        confidence += 0.02
    if support == 1:
        confidence = min(confidence, SINGLE_FRAME_CONFIDENCE_CAP)
    person_attached = person_overlap >= MAX_PERSON_OVERLAP
    if person_attached:
        confidence = min(confidence, CONFIDENCE_HIGH - 0.01)
    confidence = float(np.clip(confidence, 0.0, 1.0))
    if confidence < max(CONFIDENCE_MEDIUM, 0.65):
        return None
    # A torso-sized cluster with only a short, squat "line" is usually face,
    # clothing, or microphone detail.  Wide subtitle-like bands remain COSTLY.
    if person_attached and aspect_ratio < 3.0 and line_count < 2:
        return None
    # One-frame candidates are useful only when the glyph evidence is unusually
    # strong; otherwise they create broad pressure from arbitrary scene texture.
    if support == 1 and (
        component_count < 8 or area_ratio < 0.012 or aspect_ratio < 2.0
    ):
        return None

    strong_geometry = (
        component_count >= 6
        and line_count >= 1
        and (aspect_ratio >= 2.2 or line_count >= 2)
    )
    stable_temporal = longest_run >= 2 and stability >= 0.45
    meaningful_size = area_ratio >= 0.06
    forbidden = (
        confidence >= CONFIDENCE_HIGH
        and support >= 2
        and stable_temporal
        and strong_geometry
        and meaningful_size
        and person_overlap < MAX_PERSON_OVERLAP
    )
    cls = OccupancyClass.FORBIDDEN if forbidden else OccupancyClass.COSTLY
    return OccupancyRegion(
        rect=rect,
        kind="source_text",
        cls=cls,
        confidence=confidence,
        t_start=float(observations[0]["timestamp"]),
        t_end=float(observations[-1]["timestamp"]),
        detector_id=DETECTOR_ID,
        evidence=make_evidence(
            area_ratio=round(area_ratio, 4),
            aspect_ratio=round(aspect_ratio, 4),
            component_count=component_count,
            edge_density=round(edge_density, 4),
            line_count=line_count,
            person_overlap=round(person_overlap, 4),
            persistence_fraction=round(persistence_fraction, 4),
            temporal_support=support,
        ),
    )
