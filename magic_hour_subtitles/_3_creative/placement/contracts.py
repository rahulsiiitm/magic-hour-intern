"""Stage B value contracts; no planning, measurement or evidence acquisition.

The first consumer is a future legacy-seed measurement/evaluation adapter.
Evidence and Placement objects are borrowed, not copied. Frozen metadata does
not imply that the arrays inside an AnalysisBundle are deeply immutable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from magic_hour_subtitles._1_understanding.analysis_bundle import AnalysisBundle
    from magic_hour_subtitles.core.models import Placement


def _text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")


def _number(value: float, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")


def _index(value: int, field: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")


def _pairs(values, field: str, *, numeric: bool) -> tuple:
    result = []
    for pair in values:
        if isinstance(pair, str) or len(pair) != 2:
            raise ValueError(f"{field} entries must be (name, value) pairs")
        name, value = pair
        _text(name, field)
        if numeric:
            _number(value, field)
        else:
            _text(value, field)
        result.append((name, value))
    if len({name for name, _ in result}) != len(result):
        raise ValueError(f"{field} names must be unique")
    return tuple(sorted(result))


def _json(record: dict) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class PlacementIntent:
    """Semantic protection objectives for the adapter's feature evaluation.

    No preference weights are needed for seed parity. These targets are semantic
    requests, not permission to relax any production safety constraint.
    """

    protected_targets: tuple[str, ...] = ("face",)
    association_target: str = "none"
    association_preference: float = 0.3
    readability_priority: float = 0.8
    center_emphasis: float = 0.3
    stability_preference: float = 0.7

    def __post_init__(self) -> None:
        targets = tuple(self.protected_targets)
        if any(target not in ("face", "person", "product") for target in targets):
            raise ValueError("protected_targets must contain face, person or product")
        if len(set(targets)) != len(targets):
            raise ValueError("protected_targets must be unique")
        object.__setattr__(self, "protected_targets", tuple(sorted(targets)))
        if self.association_target not in ("none", "subject", "product"):
            raise ValueError("association_target must be none, subject or product")
        for field in ("association_preference", "readability_priority", "center_emphasis", "stability_preference"):
            value = getattr(self, field)
            _number(value, field)
            if not 0 <= value <= 1:
                raise ValueError(f"{field} must be in [0, 1]")

    def to_dict(self) -> dict:
        return {**asdict(self), "protected_targets": list(self.protected_targets)}

    def to_json(self) -> str:
        return _json(self.to_dict())


@dataclass(frozen=True, eq=False)
class PlacementScene:
    """Borrowed evidence for one existing caption display interval.

    The caller supplies timing from resolve_caption_display_intervals; this type
    does not compute a timeline or select samples. sample_indices are positions
    in analysis.frame_analysis, not source-video frame numbers. Empty means no
    selected samples, never implicitly all samples. Equality is identity-based
    because comparing borrowed NumPy buffers by value is not meaningful here.
    """

    caption_index: int
    display_start: float
    display_end: float
    analysis: AnalysisBundle
    sample_indices: tuple[int, ...] = ()
    evidence_coverage: float = 0.0
    evidence_source: str = "unavailable"
    shot_id: int = 0
    cut_before: bool = False
    cuts_within: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _index(self.caption_index, "caption_index")
        _number(self.display_start, "display_start")
        _number(self.display_end, "display_end")
        duration = self.analysis.frame_manifest.duration
        _number(duration, "analysis duration")
        if not 0 <= self.display_start < self.display_end <= duration:
            raise ValueError("display interval must satisfy 0 <= start < end <= duration")
        indices = tuple(self.sample_indices)
        for index in indices:
            _index(index, "sample index")
            if index >= len(self.analysis.frame_analysis):
                raise ValueError("sample index is outside AnalysisBundle.frame_analysis")
        if len(set(indices)) != len(indices):
            raise ValueError("sample indices must be unique")
        object.__setattr__(self, "sample_indices", tuple(sorted(indices)))
        _number(self.evidence_coverage, "evidence_coverage")
        if not 0 <= self.evidence_coverage <= 1:
            raise ValueError("evidence_coverage must be in [0, 1]")
        if self.evidence_source not in ("direct", "nearest", "unavailable"):
            raise ValueError("unsupported evidence_source")
        _index(self.shot_id, "shot_id")
        if type(self.cut_before) is not bool:
            raise ValueError("cut_before must be boolean")
        cuts = tuple(self.cuts_within)
        for cut in cuts:
            _number(cut, "cut timestamp")
            if not self.display_start < cut < self.display_end:
                raise ValueError("cuts_within must lie inside the display interval")
        if len(set(cuts)) != len(cuts):
            raise ValueError("cuts_within must be unique")
        object.__setattr__(self, "cuts_within", tuple(sorted(cuts)))

    def to_dict(self) -> dict:
        """Diagnostic reference projection, not a standalone evidence archive.

        The manifest identifies frame analysis, not occupancy output. Detector
        identities are included separately; replay must supply the original
        bundle (including its occupancy track), never reconstruct it from this.
        """
        return {
            "caption_index": self.caption_index,
            "display_start": self.display_start,
            "display_end": self.display_end,
            "analysis_manifest_key": self.analysis.frame_manifest.key,
            "analysis_schema_version": self.analysis.schema_version,
            "occupancy_detectors": [list(item) for item in self.analysis.occupancy_detectors],
            "sample_indices": list(self.sample_indices),
            "evidence_coverage": self.evidence_coverage,
            "evidence_source": self.evidence_source,
            "shot_id": self.shot_id,
            "cut_before": self.cut_before,
            "cuts_within": list(self.cuts_within),
            "source_frame_indices": [
                self.analysis.frame_analysis[i].frame_index for i in self.sample_indices
            ],
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


@dataclass(frozen=True)
class PlacementCandidate:
    """Layer 4 measured seed and visual bounds, with independent identity.

    placement owns the existing rectangle, alignment and legacy seed name.
    visual_bbox is Layer 4's (left, top, right, bottom) result in source pixels.
    Negative origins are valid observations for later containment rejection;
    zero/negative extent or non-finite geometry is invalid metadata.
    """

    candidate_id: str
    source: str
    placement: Placement
    visual_bbox: tuple[float, float, float, float]
    geometry_revision: str

    def __post_init__(self) -> None:
        for field in ("candidate_id", "source", "geometry_revision"):
            _text(getattr(self, field), field)
        _text(self.placement.name, "legacy seed name")
        for field in ("x", "y", "width", "height"):
            _number(getattr(self.placement, field), f"placement.{field}")
        if self.placement.width <= 0 or self.placement.height <= 0:
            raise ValueError("placement dimensions must be positive")
        _number(self.placement.x + self.placement.width, "placement right edge")
        _number(self.placement.y + self.placement.height, "placement bottom edge")
        if self.placement.text_alignment not in ("auto", "left", "center", "right"):
            raise ValueError("unsupported placement alignment")
        bounds = tuple(self.visual_bbox)
        if len(bounds) != 4:
            raise ValueError("visual_bbox must contain left, top, right, bottom")
        for value in bounds:
            _number(value, "visual_bbox")
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("visual_bbox must have positive extent")
        object.__setattr__(self, "visual_bbox", bounds)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "source": self.source,
            "placement": asdict(self.placement),
            "visual_bbox": list(self.visual_bbox),
            "geometry_revision": self.geometry_revision,
        }

    def to_json(self) -> str:
        return _json(self.to_dict())


@dataclass(frozen=True)
class CandidateEvaluation:
    """Adapter observations, not an implementation of constraints or scoring.

    rejections contains (machine-readable code, detail) pairs. features and
    contributions contain named finite values; their units/ranges belong to the
    named legacy measurement, so signed values are allowed. cost is explicitly
    lower-is-better, and may be absent for an accepted but not-yet-scored candidate.
    occupancy_severity is the existing candidate_overlap_severity result:
    (summed weighted overlap, bounded occupancy cost). No new overlap algorithm.
    """

    candidate: PlacementCandidate
    rejections: tuple[tuple[str, str], ...] = ()
    features: tuple[tuple[str, float], ...] = ()
    contributions: tuple[tuple[str, float], ...] = ()
    cost: float | None = None
    occupancy_severity: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for field in ("rejections", "features", "contributions"):
            object.__setattr__(self, field, _pairs(
                getattr(self, field), field, numeric=field != "rejections"
            ))
        if self.cost is not None:
            _number(self.cost, "cost")
            if self.rejections:
                raise ValueError("rejected candidates cannot have an optimization cost")
        if self.occupancy_severity is not None:
            severity = tuple(self.occupancy_severity)
            if len(severity) != 2:
                raise ValueError("occupancy_severity must contain overlap and cost")
            for value in severity:
                _number(value, "occupancy_severity")
            if severity[0] < 0 or not 0 <= severity[1] <= 1:
                raise ValueError("occupancy overlap must be nonnegative and cost in [0, 1]")
            object.__setattr__(self, "occupancy_severity", severity)

    @property
    def accepted(self) -> bool:
        return not self.rejections

    def to_dict(self) -> dict:
        return {
            "candidate": self.candidate.to_dict(),
            "rejections": [list(item) for item in self.rejections],
            "features": [list(item) for item in self.features],
            "contributions": [list(item) for item in self.contributions],
            "cost": self.cost,
            "occupancy_severity": (
                list(self.occupancy_severity) if self.occupancy_severity is not None else None
            ),
        }

    def to_json(self) -> str:
        return _json(self.to_dict())
