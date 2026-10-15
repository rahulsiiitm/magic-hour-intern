"""Deterministic weak semantic objectives; no geometric or model decisions."""
from __future__ import annotations

from typing import TYPE_CHECKING
from .contracts import PlacementIntent

if TYPE_CHECKING:
    from magic_hour_subtitles._3_creative.creative_context import CreativeContext


def resolve_placement_intent(context: CreativeContext | None) -> PlacementIntent:
    """Resolve existing content interpretation to bounded soft preferences.

    Subject association deliberately does not claim an active speaker identity.
    The current evidence envelope has no reliable active-speaker association.
    """
    if context is None:
        return PlacementIntent()
    interpretation = context.content_profile or context.classification
    category = getattr(interpretation, "category", None)
    category = getattr(category, "value", category)
    if category == "podcast-interview":
        return PlacementIntent(association_target="subject", association_preference=0.45,
                               stability_preference=0.85)
    if category == "product-tech":
        return PlacementIntent(("face", "product"), association_target="product",
                               association_preference=0.5, stability_preference=0.8)
    if category == "cinematic-story":
        return PlacementIntent(readability_priority=0.9, stability_preference=0.95,
                               center_emphasis=0.2)
    if category == "social-entertainment":
        return PlacementIntent(stability_preference=0.45, center_emphasis=0.45)
    return PlacementIntent()
