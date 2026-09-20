"""Layer 3: Creative Intent (placement, style, typography, motion, semantics, planning, palette)."""

__all__ = [
    "BOTTOM_CENTER_SAFE",
    "CANDIDATE_ZONES_PROPORTIONAL",
    "CREATIVE_CONTEXT_SCHEMA_VERSION",
    "CreativeContext",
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


def __getattr__(name: str):
    if name in {"CREATIVE_CONTEXT_SCHEMA_VERSION", "CreativeContext"}:
        from . import creative_context
        return getattr(creative_context, name)
    if name == "placement_policy":
        from . import placement_policy
        return placement_policy
    if name in __all__:
        from .placement import placement_policy
        return getattr(placement_policy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
