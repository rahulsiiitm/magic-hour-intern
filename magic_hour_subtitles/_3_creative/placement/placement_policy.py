"""Layer 3 Placement Policy System: Category-aware, composition-refined placement intent.

Architecture Principle:
- Layer 1 understands the scene (visual evidence, person/face/clutter/motion maps, scene cuts).
- Layer 2 provides timed speech and normalized captions (Word timings, caption chunks).
- Layer 3 makes creative placement decisions (selecting the optimal, stable anchor intent).
- Layout / Renderer resolves exact geometry and executes rendering without deciding placement.

Constraints:
- Layer 3 outputs placement intent / anchor (e.g. 'bottom-center-safe', 'lower-left'), NOT final pixel coordinates.
- V1 candidate anchors are strictly conservative:
    * 'bottom-center-safe'
    * 'lower-left'
    * 'lower-right'
    * 'lower-center'
- Top/upper anchors are strictly forbidden in production.
- OTHER / UNKNOWN categories map to DEFAULT_SAFE (falling back to bottom-center-safe).
- Multi-frame temporal aggregation across each caption's full display interval.
- Shot/scene continuity: stable within shots, reconsidered at scene cuts, immediate escape on occlusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any, Sequence

import cv2
import numpy as np

from magic_hour_subtitles.core.models import CaptionPlan, ContentCategory, FrameAnalysis, LayoutConfig, Placement, PlacementPlan, VideoInfo, Word
from magic_hour_subtitles._1_understanding.vision import derive_upper_person_region
from magic_hour_subtitles._1_understanding.occupancy.track import (
    OccupancyTrack,
    candidate_overlap_severity,
    evaluate_candidate,
)
from .display_intervals import resolve_caption_display_intervals


# ---------------------------------------------------------------------------
# 1. Candidate Anchors (Strictly Conservative Production Vocabulary)
# ---------------------------------------------------------------------------
from magic_hour_subtitles.core.contracts import (
    BOTTOM_CENTER_SAFE,
    LOWER_LEFT,
    LOWER_RIGHT,
    LOWER_CENTER,
    MIDDLE_CENTER_SAFE,
    V1_CANDIDATE_ANCHORS,
    FORBIDDEN_PRODUCTION_PREFIXES,
    PRODUCTION_ANCHOR_WHITELIST,
    PORTRAIT_CANDIDATE_ANCHORS,
    CANDIDATE_ZONES_PROPORTIONAL,
    is_production_safe_anchor,
    is_portrait_candidate_anchor,
)


# ---------------------------------------------------------------------------
# 2. Placement Archetypes & Mapping
# ---------------------------------------------------------------------------
class PlacementArchetype(str, Enum):
    """Creative placement behavior archetype."""
    DIALOGUE_SIDE_AWARE = "DIALOGUE_SIDE_AWARE"
    BOTTOM_EDITORIAL = "BOTTOM_EDITORIAL"
    SUBJECT_OPPOSING = "SUBJECT_OPPOSING"
    DEFAULT_SAFE = "DEFAULT_SAFE"


def resolve_placement_archetype(category: ContentCategory | str | None) -> PlacementArchetype:
    """Explicit deterministic mapping from ContentCategory to PlacementArchetype.
    
    OTHER / UNKNOWN maps strictly to DEFAULT_SAFE (not BOTTOM_EDITORIAL).
    """
    if not category:
        return PlacementArchetype.DEFAULT_SAFE

    cat_str = category.value if isinstance(category, ContentCategory) else str(category).lower().strip()

    if cat_str in ("podcast-interview", "podcast", "interview"):
        return PlacementArchetype.DIALOGUE_SIDE_AWARE
    elif cat_str in ("social-entertainment", "talking-head", "reel", "shorts", "educational-tutorial", "tutorial", "educational", "cinematic-story"):
        return PlacementArchetype.BOTTOM_EDITORIAL
    elif cat_str in ("product-tech", "product-promo", "tech", "product"):
        return PlacementArchetype.SUBJECT_OPPOSING
    else:
        # Conservative fallback behavior
        return PlacementArchetype.DEFAULT_SAFE


# ---------------------------------------------------------------------------
# 3. Named Configuration Thresholds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlacementPolicyConfig:
    """Configurable thresholds for Layer 3 placement policy."""
    # Hard Safety Thresholds (Named Configuration Constants)
    max_face_overlap: float = 0.20           # Upper-person / face map rejection threshold (calibrated from 0.24 baseline)
    max_subject_overlap: float = 0.40        # Primary subject / person map rejection threshold
    max_clutter_overlap: float = 0.65        # Extreme visual clutter rejection threshold
    
    # Platform UI Safe Margin Thresholds (Proportional)
    platform_ui_bottom_margin: float = 0.16  # Exclude bottom 16% for vertical short-form unless bottom-center-safe
    platform_ui_right_margin: float = 0.12   # Exclude right 12% for vertical short-form (action buttons)
    platform_ui_top_margin: float = 0.10     # Exclude top 10% (header)
    
    # Continuity & Hysteresis
    min_hold_captions: int = 2               # Minimum consecutive captions to hold an anchor unless unsafe
    min_improvement_threshold: float = 0.20  # Score delta required to switch anchors within a shot
    cut_reset_relaxation: float = 0.10       # Reduction in switch threshold at scene cuts
    
    # Confidence Thresholds
    high_confidence_min_detection: float = 0.65
    low_confidence_fallback_threshold: float = 0.35


# ---------------------------------------------------------------------------
# 4. Input & Output Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SceneEvidence:
    """Structured visual evidence aggregated temporally across a caption interval."""
    start_time: float
    end_time: float
    scene_cut: bool
    sampled_frame_count: int
    max_person_map: np.ndarray | None
    mean_person_map: np.ndarray | None
    max_head_map: np.ndarray | None
    mean_clutter_map: np.ndarray | None
    mean_motion_map: np.ndarray | None
    dominant_subject_cx: float | None        # Normalized X centroid in [0..1]
    dominant_subject_cy: float | None        # Normalized Y centroid in [0..1]
    dominant_subject_area: float             # Fraction of frame
    detection_confidence: float
    is_portrait: bool
    max_face_map: np.ndarray | None = None
    all_face_boxes: tuple[tuple[float, float, float, float], ...] = ()
    max_product_map: np.ndarray | None = None
    all_product_boxes: tuple[tuple[float, float, float, float], ...] = ()
    dominant_product_cx: float | None = None
    dominant_product_cy: float | None = None
    dominant_product_area: float = 0.0


@dataclass(frozen=True)
class CaptionContext:
    """Caption metadata and approximate geometry consumed by Layer 3."""
    caption_id: int
    text: str
    start: float
    end: float
    words: Sequence[Word]
    estimated_width_ratio: float             # Approximate text width / video width
    estimated_height_ratio: float            # Approximate text height / video height
    shot_id: int = 0
    previous_decision: PlacementDecision | None = None


@dataclass(frozen=True)
class PlacementDecision:
    """Layer 3 placement intent contract consumed by Layout and Renderer."""
    policy: PlacementArchetype
    selected_anchor: str
    confidence: str                          # "HIGH", "MEDIUM", "LOW"
    confidence_score: float                  # 0.0 to 1.0
    candidate_scores: dict[str, float]
    hard_rejected: dict[str, str]            # candidate -> rejection reason
    reason: str
    previous_anchor: str | None
    switched_anchor: bool
    switch_type: str                         # "none", "in_shot_improvement", "cut_transition", "safety_escape"
    decision_metadata: dict[str, Any] = field(default_factory=dict)
    ordered_candidates: tuple[str, ...] = ()
    fallback_reason: str | None = None


# ---------------------------------------------------------------------------
# 5. Temporal Evidence Aggregator
# ---------------------------------------------------------------------------
class EvidenceAggregator:
    """Aggregates multiple sampled FrameAnalysis records across a caption interval."""

    @staticmethod
    def aggregate(
        analyses: Sequence[FrameAnalysis],
        start_time: float,
        end_time: float,
        video_info: VideoInfo,
    ) -> SceneEvidence:
        # Sample all frames falling in [start_time, end_time] (plus closest boundary if empty)
        sampled = [f for f in analyses if start_time <= f.timestamp <= end_time]
        if not sampled and analyses:
            # Borrow nearest frame
            closest = min(analyses, key=lambda f: abs(f.timestamp - (start_time + end_time) / 2))
            sampled = [closest]

        if not sampled:
            return SceneEvidence(
                start_time=start_time,
                end_time=end_time,
                scene_cut=False,
                sampled_frame_count=0,
                max_person_map=None,
                mean_person_map=None,
                max_head_map=None,
                mean_clutter_map=None,
                mean_motion_map=None,
                dominant_subject_cx=None,
                dominant_subject_cy=None,
                dominant_subject_area=0.0,
                detection_confidence=0.0,
                is_portrait=video_info.height > video_info.width,
            )

        scene_cut = any(f.scene_cut for f in sampled)
        confidences = [f.person_confidence for f in sampled if f.person_confidence > 0]
        mean_conf = float(np.mean(confidences)) if confidences else 0.0

        # Person maps
        person_maps = [f.person_map for f in sampled if f.person_map is not None and f.person_map.size > 0]
        if person_maps:
            max_person = np.maximum.reduce(person_maps).astype(np.float32) / 255.0
            mean_person = np.mean(person_maps, axis=0).astype(np.float32) / 255.0
            head_maps = [derive_upper_person_region(p) for p in person_maps]
            max_head = np.maximum.reduce(head_maps).astype(np.float32) / 255.0
        else:
            max_person = None
            mean_person = None
            max_head = None

        # Face maps & boxes
        face_maps = [f.face_map for f in sampled if getattr(f, "face_map", None) is not None and f.face_map.size > 0]
        if face_maps:
            max_face = np.maximum.reduce(face_maps).astype(np.float32) / 255.0
        else:
            max_face = None

        all_face_boxes = tuple(
            box for f in sampled for box in getattr(f, "face_boxes", ())
        )

        effective_head_map = max_face if max_face is not None else max_head

        # Product maps & boxes
        product_maps = [f.product_map for f in sampled if getattr(f, "product_map", None) is not None and f.product_map.size > 0]
        if product_maps:
            max_product = np.maximum.reduce(product_maps).astype(np.float32) / 255.0
        else:
            max_product = None

        all_product_boxes = tuple(
            box for f in sampled for box in getattr(f, "product_boxes", ())
        )

        dominant_p_cx, dominant_p_cy, dominant_p_area = None, None, 0.0
        if max_product is not None and max_product.any():
            binary_p = np.where(max_product >= 0.5, 1, 0).astype(np.uint8)
            num_p, labels_p, stats_p, centroids_p = cv2.connectedComponentsWithStats(binary_p, connectivity=8)
            hp, wp = max_product.shape[:2]
            total_p_pixels = hp * wp
            if num_p > 1:
                largest_p_idx = 1 + np.argmax(stats_p[1:, cv2.CC_STAT_AREA])
                dominant_p_area = float(stats_p[largest_p_idx, cv2.CC_STAT_AREA]) / max(1, total_p_pixels)
                dominant_p_cx = float(centroids_p[largest_p_idx][0]) / max(1, wp)
                dominant_p_cy = float(centroids_p[largest_p_idx][1]) / max(1, hp)

        # Clutter maps
        clutter_maps = [f.clutter_map for f in sampled if f.clutter_map is not None and f.clutter_map.size > 0]
        mean_clutter = (np.mean(clutter_maps, axis=0).astype(np.float32) / 255.0) if clutter_maps else None

        # Motion maps
        motion_maps = [f.motion_map for f in sampled if f.motion_map is not None and f.motion_map.size > 0]
        mean_motion = (np.mean(motion_maps, axis=0).astype(np.float32) / 255.0) if motion_maps else None

        # Dominant subject centroid extraction from max_person
        dominant_cx, dominant_cy, dominant_area = None, None, 0.0
        if max_person is not None and max_person.any():
            binary = np.where(max_person >= 0.5, 1, 0).astype(np.uint8)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            h, w = max_person.shape[:2]
            total_pixels = h * w
            if num_labels > 1:
                # Find largest non-background component
                largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                dominant_area = float(stats[largest_idx, cv2.CC_STAT_AREA]) / max(1, total_pixels)
                dominant_cx = float(centroids[largest_idx][0]) / max(1, w)
                dominant_cy = float(centroids[largest_idx][1]) / max(1, h)

        return SceneEvidence(
            start_time=start_time,
            end_time=end_time,
            scene_cut=scene_cut,
            sampled_frame_count=len(sampled),
            max_person_map=max_person,
            mean_person_map=mean_person,
            max_head_map=effective_head_map,
            mean_clutter_map=mean_clutter,
            mean_motion_map=mean_motion,
            dominant_subject_cx=dominant_cx,
            dominant_subject_cy=dominant_cy,
            dominant_subject_area=dominant_area,
            detection_confidence=mean_conf,
            is_portrait=video_info.height > video_info.width,
            max_face_map=max_face,
            all_face_boxes=all_face_boxes,
            max_product_map=max_product,
            all_product_boxes=all_product_boxes,
            dominant_product_cx=dominant_p_cx,
            dominant_product_cy=dominant_p_cy,
            dominant_product_area=dominant_p_area,
        )


# ---------------------------------------------------------------------------
# 6. Hard Safety Filter
# ---------------------------------------------------------------------------
class HardSafetyFilter:
    """Rejects candidate anchors that violate absolute safety constraints."""

    def __init__(self, config: PlacementPolicyConfig) -> None:
        self.config = config

    def evaluate(
        self,
        candidate_anchor: str,
        evidence: SceneEvidence,
        archetype: PlacementArchetype = PlacementArchetype.DEFAULT_SAFE,
    ) -> tuple[bool, str]:
        # 1. Top/upper anchor prohibition invariant
        # PRODUCTION_ANCHOR_WHITELIST entries are explicitly validated and
        # bypass the forbidden-prefix check (e.g. middle-center-safe).
        if candidate_anchor not in PRODUCTION_ANCHOR_WHITELIST and any(
            candidate_anchor.startswith(prefix)
            for prefix in FORBIDDEN_PRODUCTION_PREFIXES
        ):
            return False, "prohibited_top_anchor"

        if candidate_anchor not in CANDIDATE_ZONES_PROPORTIONAL:
            return False, "unsupported_anchor"

        x0, y0, x1, y1 = CANDIDATE_ZONES_PROPORTIONAL[candidate_anchor]

        # 2. Platform UI safe area violation (short-form vertical only)
        if evidence.is_portrait:
            # Right side exclusion (TikTok/Reels action icons: like, comment, share)
            if x1 > (1.0 - self.config.platform_ui_right_margin) and y1 > 0.40:
                return False, "platform_ui_right_violation"
            # Bottom UI exclusion for lower candidates not designed with safe inset
            if candidate_anchor != BOTTOM_CENTER_SAFE and y1 > (1.0 - self.config.platform_ui_bottom_margin):
                return False, "platform_ui_bottom_violation"

        # 3. Severe face / head overlap check (conservative maximum aggregation)
        head_map_to_check = evidence.max_face_map if evidence.max_face_map is not None else evidence.max_head_map
        if head_map_to_check is not None and head_map_to_check.size > 0:
            head_occ = self._measure_occupancy(head_map_to_check, x0, y0, x1, y1)
            if head_occ > self.config.max_face_overlap:
                return False, f"severe_face_overlap:{head_occ:.3f}"

        # 4. Severe primary subject overlap check
        # For BOTTOM_EDITORIAL (talking heads), bottom-center-safe and lower-center are intentional editorial anchors
        # over the torso, so torso overlap does not hard-reject them (face safety #3 strictly guards the head).
        if archetype == PlacementArchetype.BOTTOM_EDITORIAL and candidate_anchor in (BOTTOM_CENTER_SAFE, LOWER_CENTER):
            pass
        elif evidence.max_person_map is not None and evidence.max_person_map.size > 0:
            person_occ = self._measure_occupancy(evidence.max_person_map, x0, y0, x1, y1)
            if person_occ > self.config.max_subject_overlap:
                return False, f"severe_subject_overlap:{person_occ:.3f}"

        # 5. Severe product overlap check (Correction 4)
        # Only hard-reject when product overlap is clearly severe and product is confidently primary subject
        if archetype == PlacementArchetype.SUBJECT_OPPOSING and evidence.max_product_map is not None and evidence.max_product_map.size > 0:
            if evidence.dominant_product_area >= 0.20:
                prod_occ = self._measure_occupancy(evidence.max_product_map, x0, y0, x1, y1)
                if prod_occ > 0.65:
                    return False, f"severe_product_overlap:{prod_occ:.3f}"

        # 6. Extreme visual clutter check
        if evidence.mean_clutter_map is not None and evidence.mean_clutter_map.size > 0:
            clutter_occ = self._measure_occupancy(evidence.mean_clutter_map, x0, y0, x1, y1)
            if clutter_occ > self.config.max_clutter_overlap:
                return False, f"extreme_clutter:{clutter_occ:.3f}"

        return True, "safe"

    @staticmethod
    def _measure_occupancy(
        frame_map: np.ndarray,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
    ) -> float:
        h, w = frame_map.shape[:2]
        px0 = max(0, min(w - 1, int(round(x0 * w))))
        py0 = max(0, min(h - 1, int(round(y0 * h))))
        px1 = max(px0 + 1, min(w, int(round(x1 * w))))
        py1 = max(py0 + 1, min(h, int(round(y1 * h))))
        region = frame_map[py0:py1, px0:px1]
        if region.size == 0:
            return 0.0
        max_val = 255.0 if np.issubdtype(region.dtype, np.integer) else 1.0
        return float(np.clip(region.astype(np.float32).mean() / max_val, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 7. Aesthetic Scorer
# ---------------------------------------------------------------------------
class AestheticScorer:
    """Scores surviving candidates using compositional balance and archetype preferences."""

    def __init__(self, config: PlacementPolicyConfig) -> None:
        self.config = config

    def score(
        self,
        candidate_anchor: str,
        evidence: SceneEvidence,
        archetype: PlacementArchetype,
        caption_context: CaptionContext,
    ) -> float:
        x0, y0, x1, y1 = CANDIDATE_ZONES_PROPORTIONAL[candidate_anchor]
        cx = (x0 + x1) / 2.0

        # Base negative space score: 1.0 minus clutter, motion, and mean person occupancy
        clutter = (HardSafetyFilter._measure_occupancy(evidence.mean_clutter_map, x0, y0, x1, y1)
                   if evidence.mean_clutter_map is not None else 0.0)
        motion = (HardSafetyFilter._measure_occupancy(evidence.mean_motion_map, x0, y0, x1, y1)
                  if evidence.mean_motion_map is not None else 0.0)
        person = (HardSafetyFilter._measure_occupancy(evidence.mean_person_map, x0, y0, x1, y1)
                  if evidence.mean_person_map is not None else 0.0)

        # Strong aesthetic penalty for product overlap in SUBJECT_OPPOSING (Correction 4)
        product_penalty = 0.0
        if archetype == PlacementArchetype.SUBJECT_OPPOSING and evidence.max_product_map is not None:
            prod_occ = HardSafetyFilter._measure_occupancy(evidence.max_product_map, x0, y0, x1, y1)
            product_penalty = 1.5 * prod_occ

        clutter_weight = 0.85 if candidate_anchor == BOTTOM_CENTER_SAFE else 0.40
        negative_space_score = 1.0 - (clutter * clutter_weight + motion * 0.20 + person * 0.40 + product_penalty)

        # Policy-specific composition bonus
        policy_bonus = self._policy_preference(candidate_anchor, evidence, archetype)

        # Geometry fit penalty: if caption is long, give a slight penalty to narrower side anchors
        geom_penalty = 0.0
        if caption_context.estimated_width_ratio > 0.60 and candidate_anchor in (LOWER_LEFT, LOWER_RIGHT):
            geom_penalty = 0.15

        # Continuity bonus: if candidate matches previous anchor, add bonus
        continuity_bonus = 0.0
        if caption_context.previous_decision and caption_context.previous_decision.selected_anchor == candidate_anchor:
            continuity_bonus = 0.20

        total_score = negative_space_score + policy_bonus + continuity_bonus - geom_penalty
        return float(np.clip(total_score, 0.0, 2.0))

    def _policy_preference(
        self,
        anchor: str,
        evidence: SceneEvidence,
        archetype: PlacementArchetype,
    ) -> float:
        if archetype == PlacementArchetype.DEFAULT_SAFE:
            return 1.0 if anchor == BOTTOM_CENTER_SAFE else 0.0

        if archetype == PlacementArchetype.BOTTOM_EDITORIAL:
            # Check bottom-center clutter (e.g. tabletop microphone or desk clutter in landscape explainer videos)
            bottom_clutter = 0.0
            if evidence.mean_clutter_map is not None and not evidence.is_portrait:
                bottom_clutter = HardSafetyFilter._measure_occupancy(
                    evidence.mean_clutter_map,
                    *CANDIDATE_ZONES_PROPORTIONAL[BOTTOM_CENTER_SAFE],
                )

            # When tabletop clutter/mic is present (> 0.035 in bottom-center zone), elevate to LOWER_CENTER (y ~ 0.72*H)
            if bottom_clutter > 0.035:
                if anchor == LOWER_CENTER:
                    return 0.40
                elif anchor == BOTTOM_CENTER_SAFE:
                    return 0.10
                else:
                    return 0.0

            # Default clear view: highly favor bottom-center-safe
            if anchor == BOTTOM_CENTER_SAFE:
                return 0.35
            elif anchor == LOWER_CENTER:
                return 0.15
            else:
                return 0.0

        if archetype == PlacementArchetype.DIALOGUE_SIDE_AWARE:
            # Respect dominant subject position without fabricating active speaker identity
            if evidence.dominant_subject_cx is not None:
                # Subject on right side -> prefer left side
                if evidence.dominant_subject_cx > 0.55:
                    if anchor == LOWER_LEFT:
                        return 0.40
                    elif anchor == BOTTOM_CENTER_SAFE:
                        return 0.20
                    elif anchor == LOWER_RIGHT:
                        return -0.20
                # Subject on left side -> prefer right side
                elif evidence.dominant_subject_cx < 0.45:
                    if anchor == LOWER_RIGHT:
                        return 0.40
                    elif anchor == BOTTOM_CENTER_SAFE:
                        return 0.20
                    elif anchor == LOWER_LEFT:
                        return -0.20
                else:
                    # Centered subject -> bottom-center-safe is best
                    return 0.35 if anchor == BOTTOM_CENTER_SAFE else 0.10
            return 0.25 if anchor == BOTTOM_CENTER_SAFE else 0.10

        if archetype == PlacementArchetype.SUBJECT_OPPOSING:
            # Avoid the product/object, strongly rewarding opposing negative space (Correction 4)
            ref_cx = evidence.dominant_product_cx if evidence.dominant_product_cx is not None else evidence.dominant_subject_cx
            if ref_cx is not None:
                if ref_cx > 0.52:
                    # Subject/Product on right -> strongly favor left anchor, penalize right anchor
                    if anchor == LOWER_LEFT:
                        return 0.45
                    elif anchor == BOTTOM_CENTER_SAFE:
                        return 0.15
                    elif anchor == LOWER_RIGHT:
                        return -0.40
                elif ref_cx < 0.48:
                    # Subject/Product on left -> strongly favor right anchor, penalize left anchor
                    if anchor == LOWER_RIGHT:
                        return 0.45
                    elif anchor == BOTTOM_CENTER_SAFE:
                        return 0.15
                    elif anchor == LOWER_LEFT:
                        return -0.40
                else:
                    return 0.20 if anchor == BOTTOM_CENTER_SAFE else 0.0
            return 0.20 if anchor == BOTTOM_CENTER_SAFE else 0.0

        return 0.0


# ---------------------------------------------------------------------------
# 8. Layer 3 Placement Policy Engine
# ---------------------------------------------------------------------------
class PlacementPolicyEngine:
    """Core Layer 3 Placement Decision Coordinator.
    
    Translates visual evidence + caption context into deterministic anchor intent.
    """

    def __init__(self, config: PlacementPolicyConfig | None = None) -> None:
        self.config = config or PlacementPolicyConfig()
        self.safety_filter = HardSafetyFilter(self.config)
        self.aesthetic_scorer = AestheticScorer(self.config)

    @staticmethod
    def _order_candidates(selected_anchor: str, candidate_scores: dict[str, float]) -> tuple[str, ...]:
        ranked = sorted(candidate_scores.keys(), key=lambda a: candidate_scores[a], reverse=True)
        order = [selected_anchor]
        for r in ranked:
            if r not in order:
                order.append(r)
        if BOTTOM_CENTER_SAFE not in order:
            order.append(BOTTOM_CENTER_SAFE)
        return tuple(order)

    def decide(
        self,
        caption_context: CaptionContext,
        evidence: SceneEvidence,
        category: ContentCategory | str | None,
    ) -> PlacementDecision:
        archetype = resolve_placement_archetype(category)

        # Compute placement confidence
        confidence, conf_score = self._compute_confidence(evidence, archetype)

        # If confidence is LOW, immediately return safe fallback
        if confidence == "LOW" or archetype == PlacementArchetype.DEFAULT_SAFE:
            return PlacementDecision(
                policy=archetype,
                selected_anchor=BOTTOM_CENTER_SAFE,
                confidence=confidence,
                confidence_score=conf_score,
                candidate_scores={BOTTOM_CENTER_SAFE: 1.0},
                hard_rejected={},
                reason="low_confidence_fallback" if confidence == "LOW" else "default_safe_policy",
                previous_anchor=(caption_context.previous_decision.selected_anchor
                                 if caption_context.previous_decision else None),
                switched_anchor=(caption_context.previous_decision is not None
                                 and caption_context.previous_decision.selected_anchor != BOTTOM_CENTER_SAFE),
                switch_type=("none" if not caption_context.previous_decision
                             or caption_context.previous_decision.selected_anchor == BOTTOM_CENTER_SAFE
                             else "safety_escape"),
                decision_metadata={"archetype": archetype.value, "confidence": confidence},
                ordered_candidates=(BOTTOM_CENTER_SAFE,),
                fallback_reason="low_confidence_fallback" if confidence == "LOW" else None,
            )

        # 1. Hard Filtering
        # Portrait videos restrict the candidate set to PORTRAIT_CANDIDATE_ANCHORS
        # regardless of archetype (DIALOGUE_SIDE_AWARE categories still cannot
        # produce left/right anchors in portrait).
        active_candidates = (
            PORTRAIT_CANDIDATE_ANCHORS if evidence.is_portrait else V1_CANDIDATE_ANCHORS
        )
        surviving: list[str] = []
        hard_rejected: dict[str, str] = {}
        for anchor in active_candidates:
            is_safe, rejection_reason = self.safety_filter.evaluate(anchor, evidence, archetype)
            if is_safe:
                surviving.append(anchor)
            else:
                hard_rejected[anchor] = rejection_reason

        # Safety Fallback if all candidates fail
        if not surviving:
            prev_anchor = (caption_context.previous_decision.selected_anchor
                           if caption_context.previous_decision else None)
            switched = prev_anchor is not None and prev_anchor != BOTTOM_CENTER_SAFE
            return PlacementDecision(
                policy=archetype,
                selected_anchor=BOTTOM_CENTER_SAFE,
                confidence="LOW",
                confidence_score=conf_score,
                candidate_scores={},
                hard_rejected=hard_rejected,
                reason="all_candidates_failed_safety_fallback",
                previous_anchor=prev_anchor,
                switched_anchor=switched,
                switch_type="safety_escape" if switched else "none",
                decision_metadata={"hard_rejected": hard_rejected},
                ordered_candidates=(BOTTOM_CENTER_SAFE,),
                fallback_reason="all_candidates_failed_safety_fallback",
            )

        # 2. Aesthetic Scoring across surviving candidates
        candidate_scores: dict[str, float] = {}
        for anchor in surviving:
            candidate_scores[anchor] = self.aesthetic_scorer.score(
                anchor, evidence, archetype, caption_context
            )

        best_raw_anchor = max(candidate_scores, key=candidate_scores.get)

        # 3. Continuity / Hysteresis Logic
        prev_decision = caption_context.previous_decision
        prev_anchor = prev_decision.selected_anchor if prev_decision else None

        if prev_anchor is None:
            # Initial selection
            return PlacementDecision(
                policy=archetype,
                selected_anchor=best_raw_anchor,
                confidence=confidence,
                confidence_score=conf_score,
                candidate_scores=candidate_scores,
                hard_rejected=hard_rejected,
                reason="initial_selection",
                previous_anchor=None,
                switched_anchor=False,
                switch_type="none",
                decision_metadata={"best_raw": best_raw_anchor},
                ordered_candidates=self._order_candidates(best_raw_anchor, candidate_scores),
                fallback_reason=None,
            )

        # Check if previous anchor survived hard safety in current evidence
        if prev_anchor not in surviving:
            # Forced escape because previous position is now unsafe
            return PlacementDecision(
                policy=archetype,
                selected_anchor=best_raw_anchor,
                confidence=confidence,
                confidence_score=conf_score,
                candidate_scores=candidate_scores,
                hard_rejected=hard_rejected,
                reason="unsafe_escape",
                previous_anchor=prev_anchor,
                switched_anchor=True,
                switch_type="safety_escape",
                decision_metadata={"prev_rejection": hard_rejected.get(prev_anchor, "unsafe")},
                ordered_candidates=self._order_candidates(best_raw_anchor, candidate_scores),
                fallback_reason="unsafe_escape",
            )

        # Previous anchor is safe. Compare scores to see if a switch is justified
        prev_score = candidate_scores[prev_anchor]
        best_score = candidate_scores[best_raw_anchor]
        score_diff = best_score - prev_score

        threshold = self.config.min_improvement_threshold
        if evidence.scene_cut:
            threshold -= self.config.cut_reset_relaxation

        if best_raw_anchor != prev_anchor and score_diff > threshold:
            switch_type = "cut_transition" if evidence.scene_cut else "in_shot_improvement"
            reason = "cut_reconsideration" if evidence.scene_cut else "meaningful_improvement"
            return PlacementDecision(
                policy=archetype,
                selected_anchor=best_raw_anchor,
                confidence=confidence,
                confidence_score=conf_score,
                candidate_scores=candidate_scores,
                hard_rejected=hard_rejected,
                reason=reason,
                previous_anchor=prev_anchor,
                switched_anchor=True,
                switch_type=switch_type,
                decision_metadata={"score_diff": score_diff, "threshold": threshold},
                ordered_candidates=self._order_candidates(best_raw_anchor, candidate_scores),
                fallback_reason=None,
            )
        else:
            # Retain previous anchor
            return PlacementDecision(
                policy=archetype,
                selected_anchor=prev_anchor,
                confidence=confidence,
                confidence_score=conf_score,
                candidate_scores=candidate_scores,
                hard_rejected=hard_rejected,
                reason="continuity_retained",
                previous_anchor=prev_anchor,
                switched_anchor=False,
                switch_type="none",
                decision_metadata={"score_diff": score_diff, "retained_score": prev_score},
                ordered_candidates=self._order_candidates(prev_anchor, candidate_scores),
                fallback_reason=None,
            )


    def _compute_confidence(
        self,
        evidence: SceneEvidence,
        archetype: PlacementArchetype,
    ) -> tuple[str, float]:
        if evidence.sampled_frame_count == 0:
            return "LOW", 0.0

        # Base confidence from detection confidence
        score = evidence.detection_confidence

        # If person map is completely missing in an archetype that requires it
        if archetype in (PlacementArchetype.DIALOGUE_SIDE_AWARE, PlacementArchetype.SUBJECT_OPPOSING):
            if evidence.max_person_map is None:
                score *= 0.5

        if score >= self.config.high_confidence_min_detection:
            return "HIGH", score
        elif score >= self.config.low_confidence_fallback_threshold:
            return "MEDIUM", score
        else:
            return "LOW", score


# ---------------------------------------------------------------------------
# 9. Layout Layer Resolver: Intent -> Exact Pixel Geometry
# ---------------------------------------------------------------------------
def resolve_anchor_to_placement(
    anchor: str,
    caption_size: tuple[int, int],
    video: VideoInfo,
    layout: LayoutConfig,
) -> Placement:
    """Layout layer resolver: translates Layer 3 anchor intent into exact pixel geometry.
    
    Preserves architecture boundary:
    - Layer 3 decides placement intent ('bottom-center-safe', 'lower-left', etc.)
    - Layout measures caption bounding box and computes final source-pixel (x, y, w, h).
    """
    width = min(max(1, int(caption_size[0])), video.width - 2 * layout.margin_x)
    height = min(max(1, int(caption_size[1])), video.height - 2 * layout.margin_y)

    left = layout.margin_x
    center_x = (video.width - width) // 2
    right = video.width - layout.margin_x - width

    bottom_y = video.height - layout.margin_y - height
    lower_cy = round(video.height * 0.72 - height / 2)
    lower_y = min(bottom_y, max(layout.margin_y, lower_cy))

    if anchor == BOTTOM_CENTER_SAFE:
        return Placement(BOTTOM_CENTER_SAFE, center_x, bottom_y, width, height)
    elif anchor == LOWER_LEFT:
        return Placement(LOWER_LEFT, left, lower_y, width, height)
    elif anchor == LOWER_RIGHT:
        return Placement(LOWER_RIGHT, right, lower_y, width, height)
    elif anchor == LOWER_CENTER:
        return Placement(LOWER_CENTER, center_x, lower_y, width, height)
    else:
        # Fallback to bottom-center-safe
        return Placement(BOTTOM_CENTER_SAFE, center_x, bottom_y, width, height)


# ---------------------------------------------------------------------------
# 10. Pipeline Integration Orchestrator
# ---------------------------------------------------------------------------
def plan_layer3_placements(
    plans: list[CaptionPlan],
    analyses: list[FrameAnalysis],
    video_info: VideoInfo,
    layout: LayoutConfig,
    placement_engine: Any,
    category: ContentCategory | str | None = None,
    config: PlacementPolicyConfig | None = None,
    occupancy_track: OccupancyTrack | None = None,
) -> tuple[list[PlacementPlan], list[PlacementDecision]]:
    """Production Layer 3 Placement Planner.
    
    Coordinates:
    - Layer 1: Multi-frame SceneEvidence aggregated across each caption interval.
    - Layer 2: CaptionContext consumed from timed speech and dynamic measurement.
    - Layer 3: Creative PlacementDecision selecting stable conservative anchor.
    - Layout: resolve_anchor_to_placement resolving source-pixel bounding box.
    """
    engine = PlacementPolicyEngine(config)
    decisions: list[PlacementDecision] = []
    placement_plans: list[PlacementPlan] = []
    prev_decision: PlacementDecision | None = None
    shot_id = 0
    cut_timestamps = tuple(
        sorted({float(frame.timestamp) for frame in analyses if frame.scene_cut})
    )
    display_intervals = resolve_caption_display_intervals(
        plans, video_info.duration, cut_timestamps
    )

    for idx, plan in enumerate(plans):
        cap = plan.caption
        display_start, display_end = display_intervals[idx]
        evidence = EvidenceAggregator.aggregate(
            analyses, display_start, display_end, video_info
        )
        if evidence.scene_cut:
            shot_id += 1

        measured_size = placement_engine.measure_dynamic_caption(plan)
        width_ratio = measured_size[0] / max(1, video_info.width)
        height_ratio = measured_size[1] / max(1, video_info.height)

        cap_context = CaptionContext(
            caption_id=idx,
            text=cap.text,
            start=cap.start,
            end=cap.end,
            words=cap.words,
            estimated_width_ratio=width_ratio,
            estimated_height_ratio=height_ratio,
            shot_id=shot_id,
            previous_decision=prev_decision,
        )

        decision = engine.decide(cap_context, evidence, category)

        placement = resolve_anchor_to_placement(
            decision.selected_anchor,
            measured_size,
            video_info,
            layout,
        )

        fallback_reason = decision.fallback_reason
        degraded = False
        evaluated_count = 0
        hard_excluded_candidates: tuple[str, ...] = ()
        occupancy_affected = False
        if occupancy_track is not None and occupancy_track.regions:
            w = max(1, video_info.width)
            h = max(1, video_info.height)
            policy_candidates = (
                PORTRAIT_CANDIDATE_ANCHORS
                if video_info.height > video_info.width
                else V1_CANDIDATE_ANCHORS
            )
            candidate_names = tuple(dict.fromkeys(
                (decision.selected_anchor,)
                + tuple(decision.ordered_candidates or ())
                + tuple(decision.candidate_scores)
                + tuple(
                    anchor
                    for anchor in policy_candidates
                    if anchor not in decision.hard_rejected
                )
            ))
            evaluations: dict[str, tuple[Any, Placement, tuple[float, float, float, float]]] = {}
            for anchor in candidate_names:
                candidate_placement = resolve_anchor_to_placement(
                    anchor, measured_size, video_info, layout
                )
                rect = (
                    max(0.0, min(1.0, candidate_placement.x / w)),
                    max(0.0, min(1.0, candidate_placement.y / h)),
                    max(0.0, min(1.0, (candidate_placement.x + candidate_placement.width) / w)),
                    max(0.0, min(1.0, (candidate_placement.y + candidate_placement.height) / h)),
                )
                evaluations[anchor] = (
                    evaluate_candidate(
                        rect, display_start, display_end, occupancy_track
                    ),
                    candidate_placement,
                    rect,
                )

            evaluated_count = len(evaluations)
            hard_excluded_candidates = tuple(
                anchor for anchor in candidate_names
                if not evaluations[anchor][0].is_legal
            )
            occupancy_affected = any(
                ev.hard_excluded_by or ev.costly_by or ev.soft_cost_by
                for ev, _, _ in evaluations.values()
            )
            selected_eval = evaluations[decision.selected_anchor][0]
            if not selected_eval.is_legal:
                legal_candidates = tuple(
                    anchor for anchor in candidate_names
                    if evaluations[anchor][0].is_legal
                )
                if legal_candidates:
                    chosen_anchor = legal_candidates[0]
                    placement = evaluations[chosen_anchor][1]
                    fallback_reason = "occupancy_hard_excluded"
                else:
                    chosen_anchor = min(
                        candidate_names,
                        key=lambda anchor: (
                            *candidate_overlap_severity(
                                evaluations[anchor][2], evaluations[anchor][0]
                            ),
                            anchor,
                        ),
                    )
                    placement = evaluations[chosen_anchor][1]
                    degraded = True
                    fallback_reason = "all_candidates_forbidden_degraded"

        resolved_anchor = placement.name
        if resolved_anchor != decision.selected_anchor:
            hard_rejected = dict(decision.hard_rejected)
            hard_rejected[decision.selected_anchor] = "occupancy_forbidden"
            decision = replace(
                decision,
                selected_anchor=resolved_anchor,
                hard_rejected=hard_rejected,
                reason=fallback_reason or decision.reason,
                previous_anchor=(
                    prev_decision.selected_anchor if prev_decision is not None else None
                ),
                switched_anchor=(
                    prev_decision is not None
                    and prev_decision.selected_anchor != resolved_anchor
                ),
                switch_type="safety_escape",
                fallback_reason=fallback_reason,
            )
        elif fallback_reason != decision.fallback_reason:
            decision = replace(decision, fallback_reason=fallback_reason)

        decisions.append(decision)
        prev_decision = decision

        placement_plans.append(
            PlacementPlan(
                caption_plan=plan,
                placement=placement,
                scores=decision.candidate_scores,
                best_raw_candidate=decision.decision_metadata.get("best_raw", decision.selected_anchor),
                hysteresis_applied=(decision.reason == "continuity_retained"),
                hysteresis_reason=decision.reason,
                safety_override=(decision.switch_type == "safety_escape" or fallback_reason == "occupancy_hard_excluded"),
                candidate_anchors=candidate_names if evaluated_count else (
                    decision.ordered_candidates or (decision.selected_anchor,)
                ),
                fallback_reason=fallback_reason,
                degraded=degraded,
                display_start=display_start,
                display_end=display_end,
                occupancy_evaluated_candidate_count=evaluated_count,
                occupancy_hard_excluded_candidates=hard_excluded_candidates,
                occupancy_affected=occupancy_affected,
            )
        )

    return placement_plans, decisions


def measure_continuous_box_collision(
    candidate_box: tuple[float, float, float, float],
    ground_truth_boxes: Sequence[tuple[float, float, float, float]],
    collision_threshold: float = 0.05,
) -> tuple[bool, float]:
    """Measure collision between candidate [x0, y0, x1, y1] and ground-truth boxes in [0..1] continuous coordinates.
    
    Returns:
        (has_collision, max_overlap_fraction)
    """
    cx0, cy0, cx1, cy1 = candidate_box
    cand_area = max(1e-6, (cx1 - cx0) * (cy1 - cy0))
    max_overlap = 0.0
    for gx0, gy0, gx1, gy1 in ground_truth_boxes:
        ix0 = max(cx0, gx0)
        iy0 = max(cy0, gy0)
        ix1 = min(cx1, gx1)
        iy1 = min(cy1, gy1)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            overlap = inter / cand_area
            if overlap > max_overlap:
                max_overlap = overlap
    return (max_overlap >= collision_threshold), float(max_overlap)
