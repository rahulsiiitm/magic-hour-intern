"""Hard checks on Layer 4's measured visual footprint, separate from scoring."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from magic_hour_subtitles.core.contracts import BOTTOM_CENTER_SAFE, PORTRAIT_CANDIDATE_ANCHORS
from magic_hour_subtitles.core.models import LayoutConfig
from .compatibility import evaluate_legacy_occupancy
from .contracts import CandidateEvaluation, PlacementCandidate, PlacementScene
from .placement import region_score
from .scoring import frame_head_map, measured_region


@dataclass(frozen=True)
class ConstraintConfig:
    """Evaluation configuration; legacy routes and their thresholds are untouched.

    Face/UI defaults reproduce PlacementPolicyConfig values. The geometry-based
    no-upper guard requires the visual center in the middle/lower half, closing
    a name-only loophole for externally proposed layouts.
    """
    version: str = "placement-hard-constraints.v1"
    max_face_overlap: float = .20
    minimum_center_y: float = .50
    platform_ui_bottom_margin: float = .16
    platform_ui_right_margin: float = .12
    enforce_portrait_ui: bool = True

    def __post_init__(self):
        for name in ("max_face_overlap", "minimum_center_y", "platform_ui_bottom_margin", "platform_ui_right_margin"):
            value = getattr(self, name)
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if self.minimum_center_y < .5:
            raise ValueError("minimum_center_y cannot permit upper-half placements")


class ConstraintEngine:
    def __init__(self, layout_config: LayoutConfig, *,
                 experimental_portrait_candidates: bool = False,
                 platform_ui_exclusions: tuple[tuple[float, float, float, float], ...] = (),
                 config: ConstraintConfig | None = None):
        self.layout = layout_config
        self.experimental_portrait_candidates = experimental_portrait_candidates
        self.config = config or ConstraintConfig()
        self.platform_ui_exclusions = tuple(tuple(rect) for rect in platform_ui_exclusions)
        for rect in self.platform_ui_exclusions:
            if len(rect) != 4 or any(not isfinite(value) for value in rect) or not (
                0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1
            ):
                raise ValueError("platform UI exclusions require normalized positive rectangles")
        if any(not isfinite(value) or value < 0 for value in (self.layout.margin_x, self.layout.margin_y)):
            raise ValueError("layout margins must be finite and nonnegative")

    def evaluate(self, candidate: PlacementCandidate, scene: PlacementScene) -> CandidateEvaluation:
        result = evaluate_legacy_occupancy(candidate, scene)
        rejections = dict(result.rejections)
        features = dict(result.features)
        width, height = scene.analysis.frame_manifest.video_width, scene.analysis.frame_manifest.video_height
        left, top, right, bottom = candidate.visual_bbox
        # Contract construction already rejects invalid values; retain this check
        # as the safety boundary if a caller supplies an unchecked runtime value.
        if not all(isfinite(value) for value in candidate.visual_bbox) or right <= left or bottom <= top:
            rejections["invalid_geometry"] = "visual bounds must be finite with positive extent"
            return replace(result, rejections=tuple(rejections.items()), cost=None)
        if left < 0 or top < 0 or right > width or bottom > height:
            rejections["frame_containment"] = "measured visual footprint leaves the renderable frame"
        eps = 2.0
        if (left < self.layout.margin_x - eps or right > width - self.layout.margin_x + eps or
                top < self.layout.margin_y - eps or bottom > height - self.layout.margin_y + eps):
            rejections["safe_margin_violation"] = "measured visual footprint violates configured layout margins"
        if candidate.placement.name.lower().startswith(("top", "upper")) or (top + bottom) / (2 * height) < self.config.minimum_center_y:
            rejections["prohibited_production_region"] = "top/upper production placement is prohibited"
        portrait = height > width
        if portrait and not self.experimental_portrait_candidates and candidate.placement.name not in PORTRAIT_CANDIDATE_ANCHORS:
            rejections["policy_region_disallowed"] = "portrait compatibility requires bottom/middle-center-safe"
        if portrait and not self.experimental_portrait_candidates and abs(
            candidate.placement.x + candidate.placement.width / 2 - width / 2
        ) > 1:
            rejections["policy_region_disallowed"] = "portrait compatibility requires a centered measured placement"
        rect = (left / width, top / height, right / width, bottom / height)
        if portrait and self.config.enforce_portrait_ui:
            if (rect[2] > 1 - self.config.platform_ui_right_margin and rect[3] > .4) or (
                candidate.placement.name != BOTTOM_CENTER_SAFE and rect[3] > 1 - self.config.platform_ui_bottom_margin
            ):
                rejections["platform_ui_exclusion"] = "measured footprint intersects portrait platform UI exclusion"
        if any(rect[0] < box[2] and rect[2] > box[0] and rect[1] < box[3] and rect[3] > box[1]
               for box in self.platform_ui_exclusions):
            rejections["platform_ui_exclusion"] = "measured footprint intersects configured platform UI exclusion"
        measured, video = measured_region(candidate, scene)
        overlaps = []
        for index in scene.sample_indices:
            frame = scene.analysis.frame_analysis[index]
            head = frame_head_map(frame)
            if head is not None and head.size and np.isfinite(head).all():
                overlaps.append(region_score(head, measured, video))
        features["face_evidence_available"] = float(bool(overlaps))
        features["evidence_coverage"] = scene.evidence_coverage
        if overlaps:
            peak_overlap = float(max(overlaps))
            weighted_overlap = float(sum(overlaps) / len(overlaps))
            persistence = float(sum(1 for o in overlaps if o > self.config.max_face_overlap) / len(overlaps))
            features["face_interference"] = peak_overlap
            features["face_peak_overlap"] = peak_overlap
            features["face_weighted_overlap"] = weighted_overlap
            features["face_persistence"] = persistence
            if peak_overlap > self.config.max_face_overlap:
                is_sustained = (
                    weighted_overlap > self.config.max_face_overlap
                    or (persistence >= .40 and peak_overlap > .35)
                    or (len(overlaps) == 1 and peak_overlap > .35)
                )
                if is_sustained:
                    rejections["unacceptable_face_overlap"] = f"peak measured overlap {peak_overlap:.6f} exceeds {self.config.max_face_overlap}"
                else:
                    rejections["transient_face_overlap"] = f"transient measured overlap peak={peak_overlap:.4f}, weighted={weighted_overlap:.4f}, persistence={persistence:.2f}"
        return replace(result, rejections=tuple(rejections.items()), features=tuple(features.items()), cost=None)
