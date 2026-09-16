"""Layer 3 Creative Direction Package.

This package defines the ownership boundary for creative-direction systems:
- Placement policies (category-aware, composition-refined placement intent)
- Semantic keyword prominence (future)
- Typography decisions (future)
- Animation policies (future)
- Palette and color direction (future)
- Composition strategy (future)

Strict Architecture Boundary:
_0_media -> media / low-level processing
_1_understanding -> visual / content understanding
_2_speech -> transcription, alignment, normalization
_3_creative -> creative decisions and intent
layout -> exact geometry resolution
renderer -> deterministic execution
"""

from . import placement_policy
from .placement_policy import (
    BOTTOM_CENTER_SAFE,
    CANDIDATE_ZONES_PROPORTIONAL,
    FORBIDDEN_PRODUCTION_PREFIXES,
    LOWER_CENTER,
    LOWER_LEFT,
    LOWER_RIGHT,
    V1_CANDIDATE_ANCHORS,
    AestheticScorer,
    CaptionContext,
    EvidenceAggregator,
    HardSafetyFilter,
    PlacementArchetype,
    PlacementDecision,
    PlacementPolicyConfig,
    PlacementPolicyEngine,
    SceneEvidence,
    plan_layer3_placements,
    resolve_anchor_to_placement,
    resolve_placement_archetype,
    measure_continuous_box_collision,
)

__all__ = [
    "BOTTOM_CENTER_SAFE",
    "CANDIDATE_ZONES_PROPORTIONAL",
    "FORBIDDEN_PRODUCTION_PREFIXES",
    "LOWER_CENTER",
    "LOWER_LEFT",
    "LOWER_RIGHT",
    "V1_CANDIDATE_ANCHORS",
    "AestheticScorer",
    "CaptionContext",
    "EvidenceAggregator",
    "HardSafetyFilter",
    "PlacementArchetype",
    "PlacementDecision",
    "PlacementPolicyConfig",
    "PlacementPolicyEngine",
    "SceneEvidence",
    "placement_policy",
    "plan_layer3_placements",
    "resolve_anchor_to_placement",
    "resolve_placement_archetype",
    "measure_continuous_box_collision",
]
