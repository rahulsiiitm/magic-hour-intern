"""Occupancy tracking infrastructure and detectors for Phase 0."""

from .track import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    EMPTY_TRACK,
    SCHEMA_VERSION,
    OccupancyClass,
    OccupancyEvaluation,
    OccupancyRegion,
    OccupancyTrack,
    candidate_overlap_severity,
    evaluate_candidate,
    make_evidence,
)
from .registry import (
    OccupancyDetector,
    OccupancyDetectorRegistry,
    build_default_registry,
)

__all__ = [
    "CONFIDENCE_HIGH",
    "CONFIDENCE_MEDIUM",
    "EMPTY_TRACK",
    "SCHEMA_VERSION",
    "OccupancyClass",
    "OccupancyEvaluation",
    "OccupancyRegion",
    "OccupancyTrack",
    "candidate_overlap_severity",
    "evaluate_candidate",
    "make_evidence",
    "OccupancyDetector",
    "OccupancyDetectorRegistry",
    "build_default_registry",
]
