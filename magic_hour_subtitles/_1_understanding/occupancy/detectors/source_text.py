"""Geometry-only source-text occupancy detection from cached frame maps.

This detector identifies text-like structure without OCR. It groups contrasting,
baseline-aligned glyphs into bounded blocks and requires temporal support before
creating an exclusion. It never decodes video or loads a model.
"""

from __future__ import annotations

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


DETECTOR_ID = "source_text_region.v1"
DETECTOR_VERSION = "2.0.0"

MIN_COMPONENTS = 4
MAX_BLOCK_AREA_RATIO = 0.35
MAX_PERSON_OVERLAP = 0.55


class SourceTextRegionDetector:
    """Track glyph-aligned regions on sampled luma without OCR or a model."""

    id: str = DETECTOR_ID
    version: str = DETECTOR_VERSION

    def detect(
        self,
        frames: Sequence[FrameAnalysis],
        video_info: VideoInfo,
    ) -> list[OccupancyRegion]:
        usable = [
            frame for frame in frames
            if any(isinstance(m, np.ndarray) and m.size for m in (frame.text_gray_map, frame.gray_map))
        ]
        if not usable:
            return []

        tracks: list[dict] = []
        active: list[dict] = []
        shot_position = 0

        for index, frame in enumerate(usable):
            previous = usable[index-1] if index else None
            following = usable[index+1] if index+1 < len(usable) else None
            sample_start = ((previous.timestamp + frame.timestamp)/2
                            if previous is not None and not frame.scene_cut else frame.timestamp)
            if following is not None:
                sample_end = (frame.timestamp if following.scene_cut else
                              (frame.timestamp + following.timestamp)/2)
            elif previous is not None:
                sample_end = min(video_info.duration,
                                 frame.timestamp + (frame.timestamp-previous.timestamp)/2)
            else:
                sample_end = frame.timestamp
            if frame.scene_cut and active:
                tracks.extend(active)
                active = []
                shot_position = 0

            candidates = [dict(c, sample_start=sample_start, sample_end=sample_end)
                          for c in _detect_text_blocks(frame)]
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
                if shot_position - track["last_position"] > 2:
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
    """Find aligned light/dark glyph runs, rather than arbitrary edge clusters.

    Components of similar height must share a baseline, close spacing and a
    consistent polarity. Joined thin letters count by their width. This keeps
    faces, hands, checkerboards and long structural edges out of text evidence.
    """
    gray = frame.text_gray_map if frame.text_gray_map is not None else frame.gray_map
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.uint8, copy=False)
    height, width = gray.shape[:2]
    if height < 8 or width < 16:
        return []
    minimum_height = max(6, round(max(width, height) * .006))
    maximum_height = max(minimum_height, round(height * .18))
    lines = []
    for light_ink, mask in ((True, gray >= (210 if frame.text_gray_map is not None else 180)),
                            (False, gray <= 65)):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        glyphs = []
        for x, y, w, h, area in stats[1:]:
            if not (minimum_height <= h <= maximum_height and 1 <= w <= h * 7):
                continue
            if not (.10 <= area / (w * h) <= .92):
                continue
            ink = mask[y:y+h,x:x+w]
            columns = np.sum(ink, axis=0)
            if w > h*1.8 and np.std(columns) < .3*np.mean(columns):
                continue  # Long bars and mechanical highlights.
            # A real glyph contrasts with its surrounding pixels. Flat scene
            # blobs and solid rectangles do not form character evidence.
            patch = gray[max(0,y-2):min(height,y+h+2), max(0,x-2):min(width,x+w+2)]
            if float(np.percentile(patch,90)-np.percentile(patch,10)) < 55:
                continue
            if not light_ink and float(np.mean(patch[patch > 65])) < 170:
                continue  # Dark lettering needs a light backing, not scene shadows.
            glyphs.append((int(x), int(y), int(w), int(h)))
        groups = []
        for glyph in sorted(glyphs, key=lambda g:g[0]):
            x,y,w,h = glyph
            for group in groups:
                gx,gy,gw,gh = group[-1]
                typical_height = gh
                baseline = gy+gh
                if (0 <= x-(gx+gw) <= typical_height * 1.8
                        and .55 <= h/typical_height <= 1.8
                        and abs(y+h-baseline) <= typical_height * .22):
                    group.append(glyph)
                    break
            else:
                groups.append([glyph])
        for group in groups:
            typical_height = float(np.median([g[3] for g in group]))
            count = sum(max(1, round(g[2]/(typical_height*.75))) for g in group)
            if len(group) < 2 or count < MIN_COMPONENTS:
                continue
            x0=min(g[0] for g in group); y0=min(g[1] for g in group)
            x1=max(g[0]+g[2] for g in group); y1=max(g[1]+g[3] for g in group)
            if (x1-x0 < width*.055 or (x1-x0)/(y1-y0) < 2.2
                    or np.std([g[1]+g[3] for g in group]) > typical_height*.15):
                continue
            # Reject repetitive texture: identical narrow bars are not glyphs.
            widths = [g[2] for g in group]
            if len(group) >= 5 and max(widths)-min(widths) < 2:
                continue
            shapes = []
            for gx,gy,gw,gh in group:
                shape = cv2.resize(mask[gy:gy+gh,gx:gx+gw].astype(np.uint8),
                                   (16,16), interpolation=cv2.INTER_NEAREST)
                if not any(np.mean(shape != other) < .15 for other in shapes):
                    shapes.append(shape)
            if len(group) >= 4 and len(shapes) < max(3, len(group)*.5):
                continue  # Repeated ribs, fences and screen grids.
            lines.append(dict(rect_px=(x0,y0,x1,y1), component_count=count,
                              edge_density=float(np.mean(cv2.Canny(
                                  gray[y0:y1,x0:x1],60,160)>0))))
    groups = []
    for line in sorted(lines, key=lambda item:(item['rect_px'][1],item['rect_px'][0])):
        for group in groups:
            if _line_compatible(group[-1]['rect_px'],line['rect_px'],width):
                group.append(line)
                break
        else:
            groups.append([line])
    bounded = []
    for group in groups:
        area = ((max(line['rect_px'][2] for line in group)-min(line['rect_px'][0] for line in group))
                * (max(line['rect_px'][3] for line in group)-min(line['rect_px'][1] for line in group)))
        if area/(width*height) > MAX_BLOCK_AREA_RATIO:
            bounded.extend([[line] for line in group])
        else:
            bounded.append(group)
    blocks = []
    for group in bounded:
        x0=min(line['rect_px'][0] for line in group)
        y0=min(line['rect_px'][1] for line in group)
        x1=max(line['rect_px'][2] for line in group)
        y1=max(line['rect_px'][3] for line in group)
        pad=max(1,round(max(line['rect_px'][3]-line['rect_px'][1] for line in group)*.4))
        x0=max(0,x0-pad);y0=max(0,y0-pad);x1=min(width,x1+pad);y1=min(height,y1+pad)
        area=(x1-x0)*(y1-y0)/(width*height)
        if not .002 <= area <= MAX_BLOCK_AREA_RATIO:
            continue
        person_overlap = 0.0
        if isinstance(frame.person_map, np.ndarray) and frame.person_map.size:
            person = cv2.resize(frame.person_map, (width,height), interpolation=cv2.INTER_NEAREST)
            person_overlap = float(np.mean(person[y0:y1,x0:x1] >= 128))
        blocks.append(dict(rect=(x0/width,y0/height,x1/width,y1/height),
            component_count=sum(line['component_count'] for line in group),
            line_count=len(group),area_ratio=area,
            edge_density=float(np.mean([line['edge_density'] for line in group])),
            aspect_ratio=(x1-x0)/(y1-y0),person_overlap=person_overlap))
    return _deduplicate_blocks(blocks)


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
    if support < 2:
        return None  # An isolated scene edge must not displace a caption.
    positions = sorted(observation["position"] for observation in observations)
    longest_run = 1
    current_run = 1
    for previous, current in zip(positions, positions[1:]):
        current_run = current_run + 1 if current == previous + 1 else 1
        longest_run = max(longest_run, current_run)
    span = max(1, positions[-1] - positions[0] + 1)
    persistence_fraction = support / span

    rects = [observation["rect"] for observation in observations]
    rect = (min(r[0] for r in rects), min(r[1] for r in rects),
            max(r[2] for r in rects), max(r[3] for r in rects))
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
    size_score = min(1.0, area_ratio / 0.005)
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
    strong_geometry = (
        component_count >= 6
        and line_count >= 1
        and (aspect_ratio >= 2.2 or line_count >= 2)
    )
    stable_temporal = longest_run >= 2 and stability >= 0.45
    meaningful_size = area_ratio >= .002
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
        t_start=float(observations[0]["sample_start"]),
        t_end=float(observations[-1]["sample_end"]),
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
