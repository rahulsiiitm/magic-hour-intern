"""Layer 5: Rendering, Compositing, and Export.

Deterministic pixel execution, compositing, encoding, and export validation.
"""

from .renderer import SubtitleRenderer
from .compositor import (
    compose,
    normalise_timeline,
    _normalise_timeline,
    restore_foreground_pixels,
)
from .export import (
    validate_exported_video,
    validate_export_paths,
    validate_timeline_assets,
    check_has_audio,
)

__all__ = [
    "SubtitleRenderer",
    "compose",
    "normalise_timeline",
    "_normalise_timeline",
    "restore_foreground_pixels",
    "validate_exported_video",
    "validate_export_paths",
    "validate_timeline_assets",
    "check_has_audio",
]
