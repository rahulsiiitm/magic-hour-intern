"""Bridge from an existing placement to Layer 4 measurement (spatiotemporal engine)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .contracts import CandidateEvaluation, PlacementCandidate, PlacementScene

if TYPE_CHECKING:
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from magic_hour_subtitles.core.models import CaptionPlan, Placement


def measure_legacy_placement(
    plan: CaptionPlan,
    placement: Placement,
    engine: LayoutEngine,
    *,
    candidate_id: str,
    source: str,
    geometry_revision: str,
) -> PlacementCandidate:
    """Record Layer 4's visual bounds without selecting or repairing geometry.

    Identity, provenance and revision belong to the caller. This observation
    does not certify safety or finalize geometry for rendering.
    """
    return PlacementCandidate(
        candidate_id=candidate_id,
        source=source,
        placement=placement,
        visual_bbox=engine.measure_final_visual_bbox(plan, placement),
        geometry_revision=geometry_revision,
    )


def evaluate_legacy_occupancy(
    candidate: PlacementCandidate, scene: PlacementScene,
) -> CandidateEvaluation:
    """Evaluate one measured footprint using the unchanged Layer 1 semantics.

    The scene already includes the canonical hold tail; adding another hold
    would double-count its lifetime. Empty detector output is kept distinct
    from absence of an occupancy detector in the availability observation.
    """
    from magic_hour_subtitles._1_understanding.occupancy.track import (
        candidate_overlap_severity, evaluate_candidate,
    )

    manifest = scene.analysis.frame_manifest
    width, height = manifest.video_width, manifest.video_height
    if width <= 0 or height <= 0:
        raise ValueError("occupancy evaluation requires positive frame dimensions")
    left, top, right, bottom = candidate.visual_bbox
    rect = (left / width, top / height, right / width, bottom / height)
    result = evaluate_candidate(rect, scene.display_start, scene.display_end,
                                scene.analysis.occupancy_track)
    rejections = () if result.is_legal else ((
        "forbidden_occupancy_overlap",
        f"{len(result.hard_excluded_by)} high-confidence FORBIDDEN region(s)",
    ),)
    available = bool(scene.analysis.occupancy_detectors or scene.analysis.occupancy_track.regions)
    features = (
        ("occupancy_cost", result.cost_penalty),
        ("occupancy_available", float(available)),
        ("occupancy_hard_regions", float(len(result.hard_excluded_by))),
        ("occupancy_costly_regions", float(len(result.costly_by))),
        ("occupancy_soft_regions", float(len(result.soft_cost_by))),
    )
    return CandidateEvaluation(candidate, rejections, features,
        (("occupancy_cost", result.cost_penalty),),
        occupancy_severity=candidate_overlap_severity(rect, result))
