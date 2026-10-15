from .caption_composition import (
    CaptionComposition,
    CaptionCompositionPolicy,
    CompositionDiagnostics,
    PRESET_COMPOSITION_PREFERENCES,
    apply_composition_effects,
)
from .contrast_adapter import (
    CaptionGeometryContext,
    ContrastSafetyAdapter,
    ResolvedCaptionStyle,
)

__all__ = [
    "CaptionComposition",
    "CaptionCompositionPolicy",
    "CompositionDiagnostics",
    "PRESET_COMPOSITION_PREFERENCES",
    "apply_composition_effects",
    "CaptionGeometryContext",
    "ContrastSafetyAdapter",
    "ResolvedCaptionStyle",
    "LayoutEngine",
    "resolve_visual_config",
    "resolve_caption_style",
    "resolve_word_scale",
    "is_portrait",
    "BOTTOM_CENTER_SAFE",
    "BOTTOM_CENTER_SAFE_ANCHOR_Y",
    "POSITION_ANCHORS",
]


_LAZY_OWNERS = {
    "LayoutEngine": "layout",
    "resolve_visual_config": "layout",
    "resolve_caption_style": "layout",
    "resolve_word_scale": "caption_geometry",
    "is_portrait": "geometry",
    "BOTTOM_CENTER_SAFE": "geometry",
    "BOTTOM_CENTER_SAFE_ANCHOR_Y": "geometry",
    "POSITION_ANCHORS": "geometry",
}


def __getattr__(name: str):
    owner = _LAZY_OWNERS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f".{owner}", __name__), name)
