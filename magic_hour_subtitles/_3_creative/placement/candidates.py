"""Bounded structural proposals, measured exclusively by Layer 4.

Low-resolution evidence chooses proposal regions; it never supplies final text
geometry. Creative callers can supply bounded normalized proposal points through
the same consumed interface. All measured candidates still require constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, isfinite
from typing import TYPE_CHECKING, Iterable

import numpy as np

from magic_hour_subtitles._4_layout.geometry import (
    BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE, LEFT_MIDDLE, RIGHT_MIDDLE,
    is_forbidden_anchor,
)
from .compatibility import measure_legacy_placement
from .contracts import PlacementCandidate, PlacementScene
from .podcast_placement import compute_placement_coordinates, extract_frame_persons

if TYPE_CHECKING:
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from magic_hour_subtitles.core.models import CaptionPlan, FrameAnalysis


@dataclass(frozen=True)
class CandidateConfig:
    """Evaluation bounds, not permanent product vocabulary restrictions."""

    max_candidates: int = 24
    max_free_space: int = 4
    min_subject_confidence: float = .5
    experimental_portrait_candidates: bool = True

    def __post_init__(self) -> None:
        if type(self.max_candidates) is not int or not 2 <= self.max_candidates <= 128:
            raise ValueError("max_candidates must be an integer between 2 and 128")
        if type(self.max_free_space) is not int or not 0 <= self.max_free_space <= 9:
            raise ValueError("max_free_space must be an integer between 0 and 9")
        if (isinstance(self.min_subject_confidence, bool)
                or not isinstance(self.min_subject_confidence, (int, float))
                or not isfinite(self.min_subject_confidence)
                or not 0 <= self.min_subject_confidence <= 1):
            raise ValueError("min_subject_confidence must be finite and in [0, 1]")
        if type(self.experimental_portrait_candidates) is not bool:
            raise ValueError("experimental_portrait_candidates must be boolean")


@dataclass(frozen=True)
class CandidateProposal:
    """A normalized composition suggestion, never authoritative pixel geometry."""

    candidate_id: str
    source: str
    center_x: float
    center_y: float
    alignment: str = "center"

    def __post_init__(self) -> None:
        for field in ("candidate_id", "source"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip() or ";" in value:
                raise ValueError(f"{field} must be nonempty and may not contain ';'")
        for field in ("center_x", "center_y"):
            value = getattr(self, field)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{field} must be finite and in [0, 1]")
        if self.alignment not in ("auto", "left", "center", "right"):
            raise ValueError("unsupported proposal alignment")
        if is_forbidden_anchor(self.candidate_id) or self.center_y < .5:
            raise ValueError("top/upper production proposals are prohibited")


def _tile_mean(frame_map, bounds: tuple[float, float, float, float]) -> float | None:
    """Read one coarse evidence tile without modifying or copying its map."""
    if frame_map is None or frame_map.ndim != 2 or not frame_map.size:
        return None
    height, width = frame_map.shape
    x0, y0, x1, y1 = bounds
    tile = frame_map[int(y0 * height):max(int(y0 * height) + 1, ceil(y1 * height)),
                     int(x0 * width):max(int(x0 * width) + 1, ceil(x1 * width))]
    if not tile.size or not np.isfinite(tile).all():
        return None
    scale = 255 if np.issubdtype(tile.dtype, np.integer) else 1
    return float(np.clip(np.mean(tile) / scale, 0, 1))


def _free_space_proposals(
    frames: tuple[FrameAnalysis, ...], count: int,
) -> tuple[CandidateProposal, ...]:
    # Nine deliberately coarse regions, independent of resolution. Worst-sample
    # interference avoids proposing a transient hole as persistent empty space.
    observed = []
    for row, (y0, y1) in enumerate(((.43, .61), (.61, .77), (.77, .93))):
        for column, (x0, x1) in enumerate(((.05, .35), (.35, .65), (.65, .95))):
            costs = []
            for frame in frames:
                channels = [value for field in (
                    "person_map", "face_map", "product_map", "clutter_map", "motion_map",
                ) if (value := _tile_mean(getattr(frame, field), (x0, y0, x1, y1))) is not None]
                if channels:
                    costs.append(sum(channels) / len(channels))
            if costs:
                proposal = CandidateProposal(
                    f"free-space:{row}-{column}", "structural:free-space",
                    (x0 + x1) / 2, (y0 + y1) / 2,
                )
                observed.append((max(costs), proposal.candidate_id, proposal))
    return tuple(item[2] for item in sorted(observed)[:count])


def _valid_box(box) -> bool:
    return (len(box) == 4 and all(isfinite(value) and 0 <= value <= 1 for value in box)
            and box[0] < box[2] and box[1] < box[3])


def _relational_proposals(
    frames: tuple[FrameAnalysis, ...], confidence: float,
) -> tuple[CandidateProposal, ...]:
    proposals = []
    credible = [frame for frame in frames if frame.person_confidence >= confidence]
    if credible:
        # Reuse proven V2 component extraction; screen side never becomes speaker
        # identity. Earlier samples win equal-confidence evidence ties.
        frame = max(credible, key=lambda frame: (frame.person_confidence, -frame.timestamp))
        persons = extract_frame_persons(frame.person_map)
        if persons:
            primary = persons[0]
            center_y = max(.52, min(.8, primary["cy"]))
            relations = (
                ("subject-left", primary["x0"] / 2, center_y, "right"),
                ("subject-right", (primary["x1"] + 1) / 2, center_y, "left"),
                ("subject-below", primary["cx"], max(.52, (primary["y1"] + 1) / 2), "center"),
                ("opposite-subject", .75 if primary["cx"] < .5 else .25, .65, "center"),
            )
            for relation, cx, cy, alignment in relations:
                proposals.append(CandidateProposal(
                    f"relational:{relation}", "structural:subject-relative", cx, cy, alignment,
                ))
            if len(persons) >= 2:
                left, right = sorted(persons[:2], key=lambda person: person["cx"])
                if left["x1"] < right["x0"]:
                    proposals.append(CandidateProposal(
                        "relational:between-subjects", "structural:subject-relative",
                        (left["x1"] + right["x0"]) / 2, .6,
                    ))
    # Product boxes are accepted detections from existing analysis, not inferred
    # from a filename, genre, or foreground-minus-person heuristic.
    products = [box for frame in frames for box in frame.product_boxes if _valid_box(box)]
    if products:
        primary = max(products, key=lambda box: ((box[2] - box[0]) * (box[3] - box[1]), tuple(box)))
        proposals.append(CandidateProposal(
            "relational:opposite-product", "structural:product-relative",
            .75 if (primary[0] + primary[2]) / 2 < .5 else .25, .7,
        ))
    return tuple(proposals)


def deduplicate_candidates(
    candidates: Iterable[PlacementCandidate], *, limit: int = 24,
) -> tuple[PlacementCandidate, ...]:
    """Keep first stable identity per measured footprint/alignment; merge origins.

    A retained source contains sorted unique origins separated by semicolons.
    Exact measured equality deliberately avoids collapsing merely nearby boxes.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("candidate limit must be a positive integer")
    result = []
    by_geometry = {}
    identities = set()
    for candidate in candidates:
        if candidate.candidate_id in identities:
            raise ValueError(f"duplicate candidate identity: {candidate.candidate_id}")
        identities.add(candidate.candidate_id)
        key = (candidate.visual_bbox, candidate.placement.text_alignment)
        if key in by_geometry:
            index = by_geometry[key]
            sources = set(result[index].source.split(";")) | set(candidate.source.split(";"))
            result[index] = replace(result[index], source=";".join(sorted(sources)))
        elif len(result) < limit:
            by_geometry[key] = len(result)
            result.append(candidate)
    return tuple(result)


def _clamp_proposal_center(
    center_x: float,
    center_y: float,
    engine: LayoutEngine,
    text_width: int,
    text_height: int,
) -> tuple[float, float, bool]:
    """Adjust proposal center so the resolved Layer 4 text box fits the legal region.

    Uses actual measured caption text dimensions, video boundaries, layout margins,
    and effect padding. Never clips outside the frame, enforces cy >= 0.50, and
    preserves the candidate's intended region as much as possible.
    """
    from magic_hour_subtitles._3_creative.typography.typography import shadow_padding

    width = engine.video.width
    height = engine.video.height
    margin_x = engine.layout.margin_x
    margin_y = engine.layout.margin_y
    pad = shadow_padding(engine.style) + 4
    offset = max(0, getattr(engine.style, "shadow_offset", 0))

    # Horizontal bounds: prefer staying within safe margins
    min_x = max(float(margin_x), pad + text_width / 2.0)
    max_x = min(float(width - margin_x), width - pad - offset - text_width / 2.0)
    if min_x > max_x:
        # Caption wider than margin bounds: clamp to frame bounds
        min_x = pad + text_width / 2.0
        max_x = width - pad - offset - text_width / 2.0

    if min_x <= max_x:
        target_x = max(min_x, min(center_x * width, max_x))
        clamped_cx = target_x / width
    else:
        clamped_cx = 0.5

    # Vertical bounds (production candidate generation excludes top/upper, cy >= 0.50)
    min_y = max(0.50 * height, max(float(margin_y), pad + text_height / 2.0))
    max_y = min(float(height - margin_y), height - pad - offset - text_height / 2.0)
    if min_y > max_y:
        # Caption taller than margin bounds: clamp to frame bounds
        min_y = max(0.50 * height, pad + text_height / 2.0)
        max_y = height - pad - offset - text_height / 2.0

    if min_y <= max_y:
        target_y = max(min_y, min(center_y * height, max_y))
        clamped_cy = target_y / height
    else:
        clamped_cy = max(0.50, (height - pad - offset - text_height / 2.0) / height)

    was_clamped = (abs(clamped_cx - center_x) > 1e-4 or abs(clamped_cy - center_y) > 1e-4)
    return clamped_cx, clamped_cy, was_clamped


def generate_placement_candidates(
    plan: CaptionPlan,
    scene: PlacementScene,
    engine: LayoutEngine,
    *,
    config: CandidateConfig = CandidateConfig(),
    creative_proposals: Iterable[CandidateProposal] = (),
    geometry_revision: str = "layout.v1",
) -> tuple[PlacementCandidate, ...]:
    """Measure bounded legacy, evidence-driven and optional creative proposals.

    Candidate generation operates from normalized geometry and actual available
    space across arbitrary aspect ratios. Clamping enforces frame containment
    and safe margin boundaries by construction.
    """
    manifest = scene.analysis.frame_manifest
    if (engine.video.width, engine.video.height) != (manifest.video_width, manifest.video_height):
        raise ValueError("LayoutEngine dimensions must match the scene AnalysisBundle")
    external = []
    for proposal in creative_proposals:
        if len(external) >= config.max_candidates:
            raise ValueError("creative proposals exceed the configured candidate cap")
        if not isinstance(proposal, CandidateProposal):
            raise TypeError("creative proposals must be CandidateProposal records")
        external.append(proposal)
    frames = tuple(scene.analysis.frame_analysis[index] for index in scene.sample_indices)
    size = engine.measure_dynamic_caption(plan)
    anchors = [BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE, LEFT_MIDDLE, RIGHT_MIDDLE][:config.max_candidates]
    measured = [measure_legacy_placement(
        plan, compute_placement_coordinates(anchor, engine.video, engine.layout, size), engine,
        candidate_id=f"legacy:{anchor.lower().replace('_', '-')}",
        source="structural:legacy-safe", geometry_revision=geometry_revision,
    ) for anchor in anchors]
    # The legacy .50 anchor centers the layout rectangle, not necessarily its
    # actual ink/effect envelope. Keep it for parity and offer two bounded
    # middle-center regions so an upper-shifted ink center does not remove the
    # entire portrait escape vocabulary. Layer 4 still owns all pixel geometry.
    for identity, center_y in (("middle-center-inset", .60), ("middle-center-lower", .70)):
        if len(measured) >= config.max_candidates:
            break
        placement = engine.place_dynamic_caption(
            plan, name=MIDDLE_CENTER_SAFE, center_x=.5, center_y=center_y,
        )
        measured.append(measure_legacy_placement(
            plan, placement, engine, candidate_id=f"geometry:{identity}",
            source="structural:geometry-derived", geometry_revision=geometry_revision,
        ))
    proposals = []
    proposals.extend(_relational_proposals(frames, config.min_subject_confidence))
    proposals.extend(_free_space_proposals(frames, config.max_free_space))
    proposals.extend(external)
    # Stable identity is a composition relationship, never a hash of coordinates.
    identities = {candidate.candidate_id for candidate in measured}
    for proposal in proposals[:max(0, config.max_candidates - len(measured))]:
        if proposal.candidate_id in identities:
            raise ValueError(f"duplicate candidate identity: {proposal.candidate_id}")
        identities.add(proposal.candidate_id)
        cx, cy, was_clamped = _clamp_proposal_center(
            proposal.center_x, proposal.center_y, engine, size[0], size[1],
        )
        placement = engine.place_dynamic_caption(
            plan, name=proposal.candidate_id, center_x=cx,
            center_y=cy, text_alignment=proposal.alignment,
        )
        source = proposal.source
        if was_clamped and "adjusted:clamped" not in source.split(";"):
            source = f"{source};adjusted:clamped"
        measured.append(measure_legacy_placement(
            plan, placement, engine, candidate_id=proposal.candidate_id,
            source=source, geometry_revision=geometry_revision,
        ))
    return deduplicate_candidates(measured, limit=config.max_candidates)
