"""Explicit evaluation library. ContentCategory never selects this registry."""
from types import MappingProxyType

from .contracts import (
    CadenceGrammar, CompositionIntent, CreativePolicy, DesignSystem, DesignVariant,
    EditorialBeat, EvaluationRegion, PresentationMode, TypographyGrammar, VisualRole,
    WordPresentation,
)
from ..palette.palette_registry import PaletteId, resolve_palette


CINEMATIC_KINETIC_EDITORIAL = DesignSystem(
    id="cinematic_kinetic_editorial_v1", family="cinematic_editorial",
    variants=(DesignVariant("motorsport_red", PaletteId.MOTORSPORT_RED),),
    typography=TypographyGrammar(
        body_font="library_montserrat_static_montserrat_extrabold",
        hero_font="library_montserrat_static_montserrat_black"),
)


def build_registry(systems):
    registry = {}
    for system in systems:
        if system.id in registry:
            raise ValueError(f"Duplicate DesignSystem ID: {system.id}")
        registry[system.id] = system
    return MappingProxyType(registry)


DESIGN_SYSTEMS = build_registry((CINEMATIC_KINETIC_EDITORIAL,))


def resolve_design_system(system_id: str, variant_id: str, *,
                          evaluation: bool = False,
                          presentation_mode: PresentationMode = PresentationMode.LIVE_OVERLAY) -> CreativePolicy:
    if not evaluation:
        raise ValueError("DesignSystem selection is evaluation-only; explicitly opt in")
    if system_id not in DESIGN_SYSTEMS:
        raise ValueError(f"Unknown DesignSystem: {system_id}")
    system = DESIGN_SYSTEMS[system_id]
    variant = next((v for v in system.variants if v.id == variant_id), None)
    if variant is None:
        raise ValueError(f"Unknown variant {variant_id!r} for {system_id}")
    return CreativePolicy(system, variant.id, resolve_palette(variant.palette_id),
                          PresentationMode(presentation_mode))
