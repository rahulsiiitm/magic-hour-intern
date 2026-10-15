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


def __getattr__(name: str):
    if name in {
        "LayoutEngine",
        "resolve_visual_config",
        "resolve_caption_style",
        "resolve_word_scale",
        "is_portrait",
        "BOTTOM_CENTER_SAFE",
        "BOTTOM_CENTER_SAFE_ANCHOR_Y",
        "POSITION_ANCHORS",
    }:
        from . import layout

        return getattr(layout, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
