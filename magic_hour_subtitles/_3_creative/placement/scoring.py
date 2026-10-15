"""Measured evidence observations and a separate, versioned node-cost model."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot, isfinite

import numpy as np

from magic_hour_subtitles._1_understanding.vision import derive_upper_person_region
from magic_hour_subtitles.core.models import Placement, VideoInfo
from .contracts import CandidateEvaluation, PlacementCandidate, PlacementIntent, PlacementScene
from .placement import region_score
from .podcast_placement import extract_frame_persons


@dataclass(frozen=True)
class FeatureObservation:
    name: str
    value: float | None
    confidence: float
    available: bool
    provenance: str

    def __post_init__(self):
        if not self.name or not self.provenance:
            raise ValueError("feature name and provenance must be nonempty")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("feature confidence must be finite and in [0, 1]")
        if self.value is not None and not isfinite(self.value):
            raise ValueError("feature value must be finite")
        if self.available != (self.value is not None):
            raise ValueError("unavailable feature must have no measured value")


def measured_region(candidate: PlacementCandidate, scene: PlacementScene):
    """Project measured edges into the existing map-sampling utility's inputs."""
    left, top, right, bottom = candidate.visual_bbox
    manifest = scene.analysis.frame_manifest
    return (Placement(candidate.placement.name, left, top, right - left, bottom - top),
            VideoInfo(manifest.video_width, manifest.video_height,
                      manifest.source_fps, manifest.duration))


def frame_head_map(frame):
    """Use actual face evidence when present, otherwise the shared upper-person mask."""
    if frame.face_map is not None and frame.face_map.size:
        return frame.face_map
    if frame.person_map is not None and frame.person_map.size:
        return derive_upper_person_region(frame.person_map)
    return None


class FeatureExtractor:
    """Read borrowed Layer 1 maps; never decode, infer, or cache analysis."""

    def extract(self, candidate: PlacementCandidate, scene: PlacementScene,
                intent: PlacementIntent, occupancy: CandidateEvaluation | None = None,
                ) -> tuple[FeatureObservation, ...]:
        frames = tuple(scene.analysis.frame_analysis[i] for i in scene.sample_indices)
        rect, video = measured_region(candidate, scene)
        confidence = scene.evidence_coverage
        if scene.evidence_source == "nearest":
            confidence *= 0.5
        observations = []

        def add(name, value, conf=confidence, provenance="analysis-map"):
            observations.append(FeatureObservation(name, value, conf if value is not None else 0.,
                                                   value is not None, provenance))

        for name, attribute in (("face_interference", "head"),
                                ("person_interference", "person_map"),
                                ("product_interference", "product_map"),
                                ("clutter", "clutter_map"), ("motion", "motion_map")):
            values = []
            for frame in frames:
                array = frame_head_map(frame) if attribute == "head" else getattr(frame, attribute)
                if array is not None and array.size and np.isfinite(array).all():
                    values.append(region_score(array, rect, video))
            # Peak collision protection, average texture/motion over sampled frames.
            value = (max(values) if name.endswith("interference") else sum(values) / len(values)) if values else None
            add(name, value, confidence * len(values) / max(1, len(frames)))

        occupancy_values = dict(occupancy.features) if occupancy is not None else {}
        occupancy_available = bool(occupancy_values.get("occupancy_available", 0))
        add("occupancy_cost", occupancy_values.get("occupancy_cost") if occupancy_available else None,
            1.0, "occupancy-track")
        left, top, right, bottom = candidate.visual_bbox
        cx, cy = (left + right) / (2 * video.width), (top + bottom) / (2 * video.height)
        add("edge_distance", min(left / video.width, top / video.height,
                                 1 - right / video.width, 1 - bottom / video.height), 1., "measured-geometry")
        add("frame_balance", abs(cx - 0.5) * 2, 1., "measured-geometry")
        add("center_emphasis", min(1., hypot(cx - .5, cy - .5) / hypot(.5, .5)), 1., "measured-geometry")

        persons = []
        products = []
        for frame in frames:
            if frame.person_confidence >= .5 and frame.person_map is not None:
                persons.extend(extract_frame_persons(frame.person_map))
            products.extend(frame.product_boxes)
        subject = max(persons, key=lambda p: p["area_ratio"]) if persons else None
        add("subject_association", min(1., hypot(cx - subject["cx"], cy - subject["cy"]) / hypot(1, 1))
            if subject else None, provenance="existing-person-components")
        product = max(products, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if products else None
        # Low cost on the opposite side of a protected product, no invented identity.
        add("product_relationship", 1. - min(1., abs(cx - (product[0] + product[2]) / 2) * 2)
            if product else None, provenance="existing-product-boxes")
        add("speaker_association", None, provenance="no-active-speaker-evidence")
        values = {o.name: o.value for o in observations}
        blockers = [values[name] for name in ("person_interference", "product_interference", "clutter")]
        add("local_available_space", 1. - max(blockers) if all(v is not None for v in blockers) else None,
            provenance="measured-map-clearance-proxy")
        add("evidence_coverage", scene.evidence_coverage, 1., "bounded-temporal-support")
        return tuple(sorted(observations, key=lambda observation: observation.name))


@dataclass(frozen=True)
class ScoringConfig:
    version: str = "placement-node-cost.v1"
    weights: tuple[tuple[str, float], ...] = (
        ("face_interference", 3.), ("person_interference", 1.2),
        ("product_interference", 1.5), ("occupancy_cost", 2.),
        ("clutter", .7), ("motion", .4), ("edge_distance", .15),
        ("frame_balance", .1), ("local_available_space", .25),
        ("subject_association", .35), ("product_relationship", .35),
        ("speaker_association", 0.), ("center_emphasis", .2),
        ("evidence_coverage", .5),
    )
    unknown_cost: float = 0.5

    def __post_init__(self):
        pairs = tuple(sorted(tuple(pair) for pair in self.weights))
        if not self.version or len({name for name, _ in pairs}) != len(pairs):
            raise ValueError("scoring version and unique weight names required")
        if any(not name or not isfinite(value) or value < 0 for name, value in pairs):
            raise ValueError("weights must be named finite nonnegative values")
        if not isfinite(self.unknown_cost) or not 0 <= self.unknown_cost <= 1:
            raise ValueError("unknown_cost must be finite and in [0, 1]")
        object.__setattr__(self, "weights", pairs)


class CandidateScorer:
    """Lower is better. All continuity penalties belong to temporal.py."""

    def __init__(self, config: ScoringConfig | None = None):
        self.config = config or ScoringConfig()

    def score(self, evaluation: CandidateEvaluation,
              observations: tuple[FeatureObservation, ...],
              intent: PlacementIntent) -> CandidateEvaluation:
        if len({observation.name for observation in observations}) != len(observations):
            raise ValueError("feature observation names must be unique")
        features = dict(evaluation.features)
        contributions = {}
        for observation in observations:
            name, raw = observation.name, observation.value
            weight = dict(self.config.weights).get(name, 0.)
            if name in ("face_interference", "clutter", "motion", "occupancy_cost"):
                weight *= .5 + intent.readability_priority
            if name == "product_interference" and "product" in intent.protected_targets:
                weight *= 1.5
            if name == "person_interference" and "person" in intent.protected_targets:
                weight *= 1.5
            if name in ("subject_association", "product_relationship"):
                target = "subject" if name == "subject_association" else "product"
                weight *= intent.association_preference if intent.association_target == target else 0.
            if name == "center_emphasis":
                weight *= intent.center_emphasis
            features[f"{name}.available"] = float(observation.available)
            features[f"{name}.confidence"] = observation.confidence
            features[f"{name}.weight"] = weight
            if raw is not None:
                features[name] = raw
                value = 1. - min(1., max(0., raw)) if name in (
                    "edge_distance", "local_available_space", "evidence_coverage") else max(0., raw)
                # Weak evidence is uncertain, not a perfect zero-collision score.
                value = observation.confidence * value + (1 - observation.confidence) * self.config.unknown_cost
            else:
                value = self.config.unknown_cost
            contributions[name] = weight * value
        return replace(evaluation, features=tuple(features.items()),
                       contributions=tuple(contributions.items()),
                       cost=sum(contributions.values()) if evaluation.accepted else None)
