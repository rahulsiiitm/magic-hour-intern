"""Evaluation-only bridge from an existing placement to Layer 4 measurement."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .contracts import PlacementCandidate

if TYPE_CHECKING:
    from src._4_layout.layout import LayoutEngine
    from src.core.models import CaptionPlan, Placement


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
