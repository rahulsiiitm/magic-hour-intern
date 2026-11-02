"""Layer 3: Creative Intent (placement, style, typography, motion, semantics, planning, palette)."""

__all__ = [
    "BOTTOM_CENTER_SAFE",
    "CANDIDATE_ZONES_PROPORTIONAL",
    "CREATIVE_CONTEXT_SCHEMA_VERSION",
    "CreativeContext",
    "CREATIVE_PLAN_SCHEMA_VERSION",
    "CreativePlan",
    "CreativeCaption",
    "CreativeTypographyPlan",
    "CreativePlanProvenance",
    "CreativePlanDegradation",
    "SubsystemDegradation",
    "deterministic_caption_id",
    "deterministic_plan_id",
    "validate_creative_plan",
    # Stage 4: Serialization / Persistence API
    "creative_plan_to_dict",
    "creative_plan_from_dict",
    "save_creative_plan",
    "load_creative_plan",
    "compute_plan_fingerprint",
    "resolve_creative_plan_assets",
    "CreativePlanSchemaError",
    "MissingCreativePlanAssetError",
    "CreativePlanFingerprintError",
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
    "compile_creative_plan",
    "creative_plan_to_layout_input",
    "compare_creative_plan_to_runtime",
    "EquivalenceReport",
    "EquivalenceLevel",
    "MismatchRecord",
    # Stage 4: Offline Replay API
    "reconstruct_caption_plans_from_creative_plan",
    "build_states_from_creative_plan",
    "render_from_creative_plan",
    "replay_creative_plan",
]


def __getattr__(name: str):
    if name in {"CREATIVE_CONTEXT_SCHEMA_VERSION", "CreativeContext"}:
        from . import creative_context
        return getattr(creative_context, name)
    if name in {
        "CREATIVE_PLAN_SCHEMA_VERSION",
        "CreativePlan",
        "CreativeCaption",
        "CreativeTypographyPlan",
        "CreativePlanProvenance",
        "CreativePlanDegradation",
        "SubsystemDegradation",
        "deterministic_caption_id",
        "deterministic_plan_id",
        "validate_creative_plan",
    }:
        from . import creative_plan
        return getattr(creative_plan, name)
    if name in {
        "creative_plan_to_dict",
        "creative_plan_from_dict",
        "save_creative_plan",
        "load_creative_plan",
        "compute_plan_fingerprint",
        "resolve_creative_plan_assets",
        "CreativePlanSchemaError",
        "MissingCreativePlanAssetError",
        "CreativePlanFingerprintError",
    }:
        from . import creative_plan_io
        return getattr(creative_plan_io, name)
    if name in {
        "reconstruct_caption_plans_from_creative_plan",
        "build_states_from_creative_plan",
        "render_from_creative_plan",
        "replay_creative_plan",
    }:
        from . import creative_plan_replay
        return getattr(creative_plan_replay, name)
    if name in {
        "compile_creative_plan",
        "creative_plan_to_layout_input",
        "compare_creative_plan_to_runtime",
        "EquivalenceReport",
        "EquivalenceLevel",
        "MismatchRecord",
    }:
        from .planning import creative_plan_compiler
        return getattr(creative_plan_compiler, name)
    if name == "placement_policy":
        from .placement import placement_policy
        return placement_policy
    if name in __all__:
        from .placement import placement_policy
        return getattr(placement_policy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
