"""OccupancyTrack contract — Layer 1 understanding evidence.

Defines the core data types for time-bounded visual occupancy evidence.
Detectors are plugins behind the OccupancyDetector protocol in registry.py;
no detector logic lives here.

Design properties:
- Immutable (frozen dataclasses, tuples).
- Normalized to source-frame geometry: [0, 1] in both axes.
- Sparse: regions stored per-interval, not as dense per-frame masks → O(1) memory.
- Deterministically serializable: evidence is tuple[tuple[str, Any], ...], sorted by key.
- Neutral: no styling or placement decisions made here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

SCHEMA_VERSION = "occupancy.v1"

# Reference confidence thresholds (documented here for detector consistency).
CONFIDENCE_HIGH = 0.80    # >= → hard exclusion when FORBIDDEN
CONFIDENCE_MEDIUM = 0.50  # >= and < HIGH → strong cost
# < CONFIDENCE_MEDIUM → soft cost (COSTLY) or not emitted


class OccupancyClass(IntEnum):
    """Placement legality classification for a visual region.

    FREE      — caption may be placed here.
    COSTLY    — strong cost; effectively avoided unless nothing else qualifies.
    FORBIDDEN — hard exclusion; caption must not overlap this region.
    """

    FREE = 0
    COSTLY = 1
    FORBIDDEN = 2


def make_evidence(**kwargs: Any) -> tuple[tuple[str, Any], ...]:
    """Create an immutable, deterministically-ordered evidence payload.

    Values should be JSON-serializable primitives (str, int, float, bool, None)
    or tuples thereof for genuine immutability. Keys are sorted for deterministic
    ordering, which means that two calls with the same keyword arguments produce
    bit-identical tuples regardless of insertion order.

    Example:
        make_evidence(gradient_mean=0.023, frame_count=3, signal="flat_interior")
        # → (("frame_count", 3), ("gradient_mean", 0.023), ("signal", "flat_interior"))
    """
    return tuple(sorted((str(k), v) for k, v in kwargs.items()))


def rect_iou(rect_a: tuple[float, ...], rect_b: tuple[float, ...]) -> float:
    """Intersection over union of two (x0, y0, x1, y1) rects; 0 when both are empty."""
    ix0, iy0 = max(rect_a[0], rect_b[0]), max(rect_a[1], rect_b[1])
    ix1, iy1 = min(rect_a[2], rect_b[2]), min(rect_a[3], rect_b[3])
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (rect_a[2] - rect_a[0]) * (rect_a[3] - rect_a[1])
    area_b = (rect_b[2] - rect_b[0]) * (rect_b[3] - rect_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


@dataclass(frozen=True)
class OccupancyRegion:
    """One time-bounded visual occupancy event.

    Attributes:
        rect:        Normalized (x0, y0, x1, y1) in [0, 1] × [0, 1].
                     Required: x0 < x1, y0 < y1.
        kind:        Semantic label, e.g. "modal", "lower_third", "burned_text",
                     "persistent_overlay".
        cls:         OccupancyClass membership for this region and interval.
        confidence:  Heuristic score in [0, 1]. Not a calibrated probability.
                     >= 0.80: high (FORBIDDEN → hard exclusion).
                     0.50–0.79: medium (FORBIDDEN or COSTLY → strong cost).
                     < 0.50: low (soft cost, or not emitted).
        t_start:     Inclusive display-interval start (seconds).
        t_end:       Inclusive display-interval end (seconds). t_end >= t_start.
        detector_id: Stable identifier of the producing detector
                     (e.g. "transient_card.v1").
        evidence:    Immutable provenance payload.
                     Type: tuple[tuple[str, Any], ...], sorted by key.
                     Use make_evidence(**kwargs) to construct.
    """

    rect: tuple[float, float, float, float]
    kind: str
    cls: OccupancyClass
    confidence: float
    t_start: float
    t_end: float
    detector_id: str
    evidence: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.rect
        if not (0.0 <= x0 < x1 <= 1.0):
            raise ValueError(
                f"OccupancyRegion rect x-coords invalid: {self.rect} "
                "(require 0 <= x0 < x1 <= 1)"
            )
        if not (0.0 <= y0 < y1 <= 1.0):
            raise ValueError(
                f"OccupancyRegion rect y-coords invalid: {self.rect} "
                "(require 0 <= y0 < y1 <= 1)"
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"OccupancyRegion confidence must be in [0, 1], got {self.confidence}"
            )
        if self.t_end < self.t_start:
            raise ValueError(
                f"OccupancyRegion t_end ({self.t_end}) < t_start ({self.t_start})"
            )
        if not self.kind:
            raise ValueError("OccupancyRegion kind must not be empty")
        if not self.detector_id:
            raise ValueError("OccupancyRegion detector_id must not be empty")

    def overlaps_rect(self, other: tuple[float, float, float, float]) -> bool:
        """True if this region's rect has positive-area intersection with other."""
        ax0, ay0, ax1, ay1 = self.rect
        bx0, by0, bx1, by1 = other
        return bx0 < ax1 and bx1 > ax0 and by0 < ay1 and by1 > ay0


@dataclass(frozen=True)
class OccupancyTrack:
    """Sparse time-bounded visual occupancy evidence for one source video.

    Regions are stored as a tuple sorted by (t_start, detector_id, rect) for
    deterministic ordering and serialization.

    An empty OccupancyTrack is a valid no-op: evaluate_candidate() returns
    "legal" for all inputs, and placement behavior is unchanged.
    """

    schema_version: str
    regions: tuple[OccupancyRegion, ...]

    def active(
        self,
        t0: float,
        t1: float,
        min_cls: OccupancyClass = OccupancyClass.FREE,
    ) -> tuple[OccupancyRegion, ...]:
        """Return all regions whose interval overlaps [t0, t1] and cls >= min_cls.

        Interval overlap: region.t_start <= t1 and region.t_end >= t0.
        Result order is deterministic (inherits stable sort from construction).
        """
        return tuple(
            r
            for r in self.regions
            if r.cls >= min_cls and r.t_start <= t1 and r.t_end >= t0
        )


# Canonical empty track — safe to use as a default.
EMPTY_TRACK = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=())


@dataclass(frozen=True)
class OccupancyEvaluation:
    """Structured result of evaluating one candidate rect against an OccupancyTrack.

    Attributes:
        verdict:          "legal" | "hard_excluded" | "costly" | "soft_cost"
        hard_excluded_by: FORBIDDEN regions with confidence >= CONFIDENCE_HIGH
                          that overlap the candidate rect during the interval.
        costly_by:        Regions that impose a strong cost (medium-confidence
                          FORBIDDEN, or COSTLY >= CONFIDENCE_MEDIUM).
        soft_cost_by:     Regions that impose a weak cost.
        cost_penalty:     Additive placement-quality penalty in [0, 1].
                          0.0 for "legal". Callers add this to their penalty term.
    """

    verdict: str
    hard_excluded_by: tuple[OccupancyRegion, ...]
    costly_by: tuple[OccupancyRegion, ...]
    soft_cost_by: tuple[OccupancyRegion, ...]
    cost_penalty: float

    @property
    def is_legal(self) -> bool:
        """True when the candidate is not hard-excluded."""
        return self.verdict != "hard_excluded"


# Shared singleton for the common "legal, no cost" case.
_LEGAL_EVAL = OccupancyEvaluation(
    verdict="legal",
    hard_excluded_by=(),
    costly_by=(),
    soft_cost_by=(),
    cost_penalty=0.0,
)


def evaluate_candidate(
    rect: tuple[float, float, float, float],
    t_start: float,
    t_end: float,
    track: OccupancyTrack,
    hold_tail: float = 0.0,
) -> OccupancyEvaluation:
    """Evaluate one normalized candidate rect against the track over [t_start, t_end + hold_tail].

    Implements the interval-union legality rule: a caption must not be assigned a
    region that becomes high-confidence FORBIDDEN at any instant during its display
    interval, including its hold tail.

    Confidence tiers applied:
        cls == FORBIDDEN, confidence >= CONFIDENCE_HIGH  → hard exclusion ("hard_excluded")
        cls == FORBIDDEN, confidence <  CONFIDENCE_HIGH  → strong cost ("costly")
        cls == COSTLY,    confidence >= CONFIDENCE_MEDIUM → strong cost ("costly")
        cls == COSTLY,    confidence <  CONFIDENCE_MEDIUM → soft cost ("soft_cost")

    When the track is empty, returns the cached _LEGAL_EVAL singleton immediately.

    Args:
        rect:      Normalized (x0, y0, x1, y1) candidate rectangle.
        t_start:   Display interval start (seconds).
        t_end:     Display interval end (seconds).
        track:     OccupancyTrack to query.
        hold_tail: Extra seconds beyond t_end to include (display hold).

    Returns:
        OccupancyEvaluation with verdict and blocking/cost region lists.
    """
    if not track.regions:
        return _LEGAL_EVAL

    effective_end = t_end + max(0.0, hold_tail)
    active = track.active(t_start, effective_end, min_cls=OccupancyClass.COSTLY)
    overlapping = [r for r in active if r.overlaps_rect(rect)]
    if not overlapping:
        return _LEGAL_EVAL

    hard_excluded_by: list[OccupancyRegion] = []
    costly_by: list[OccupancyRegion] = []
    soft_cost_by: list[OccupancyRegion] = []

    for region in overlapping:
        if region.cls == OccupancyClass.FORBIDDEN and region.confidence >= CONFIDENCE_HIGH:
            hard_excluded_by.append(region)
        elif region.cls == OccupancyClass.FORBIDDEN or (
            region.cls == OccupancyClass.COSTLY
            and region.confidence >= CONFIDENCE_MEDIUM
        ):
            costly_by.append(region)
        else:
            soft_cost_by.append(region)

    if hard_excluded_by:
        verdict = "hard_excluded"
    elif costly_by:
        verdict = "costly"
    elif soft_cost_by:
        verdict = "soft_cost"
    else:
        verdict = "legal"

    # Additive cost penalty in [0, 1].
    cost_penalty = 0.0
    for r in costly_by:
        cost_penalty += 0.35 * r.confidence
    for r in soft_cost_by:
        cost_penalty += 0.10 * r.confidence
    cost_penalty = min(1.0, cost_penalty)

    return OccupancyEvaluation(
        verdict=verdict,
        hard_excluded_by=tuple(hard_excluded_by),
        costly_by=tuple(costly_by),
        soft_cost_by=tuple(soft_cost_by),
        cost_penalty=cost_penalty,
    )


def candidate_overlap_severity(
    rect: tuple[float, float, float, float],
    evaluation: OccupancyEvaluation,
) -> tuple[float, float]:
    """Rank a hard-excluded candidate by normalized overlap, then soft cost.

    Callers add their stable candidate identifier as the final tie-breaker.  This
    keeps degraded fallback semantics identical across production planners.
    """
    area = max(1e-6, (rect[2] - rect[0]) * (rect[3] - rect[1]))
    severity = 0.0
    for region in evaluation.hard_excluded_by:
        ix0 = max(rect[0], region.rect[0])
        iy0 = max(rect[1], region.rect[1])
        ix1 = min(rect[2], region.rect[2])
        iy1 = min(rect[3], region.rect[3])
        intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        severity += region.confidence * (intersection / area)
    return round(severity, 6), round(evaluation.cost_penalty, 6)
