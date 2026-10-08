"""Platform presets for common short-form video formats.

Each preset provides sensible defaults for font size, position, margins,
and styling that look good on the target platform. Values that depend on
the actual video dimensions (font_size, margin_x) are expressed as
fractions and resolved at runtime by ``resolve_preset``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Preset:
    """Platform constraints plus backward-compatible baseline style defaults.

    The visual fields remain because existing CLI presets expose them. New
    artistic styles should consume only ``resolve_platform_preset`` and resolve
    their own typography/color values separately.
    """

    name: str
    font_size_frac: float       # fraction of video height
    position: str
    margin_x_frac: float        # fraction of video width
    outline_width: int
    shadow_offset: int
    font_color: str
    highlight_color: str
    outline_color: str
    shadow_color: str
    max_lines: int
    mode: str


PRESETS: dict[str, Preset] = {
    "tiktok": Preset(
        name="tiktok",
        font_size_frac=0.05,
        position="lower",
        margin_x_frac=0.08,
        outline_width=5,
        shadow_offset=2,
        font_color="#FFFFFF",
        highlight_color="#FFD700",
        outline_color="#000000",
        shadow_color="#000000",
        max_lines=3,
        mode="karaoke",
    ),
    "reels": Preset(
        name="reels",
        font_size_frac=0.048,
        position="lower",
        margin_x_frac=0.10,
        outline_width=4,
        shadow_offset=2,
        font_color="#FFFFFF",
        highlight_color="#00E5FF",
        outline_color="#000000",
        shadow_color="#000000",
        max_lines=3,
        mode="karaoke",
    ),
    "shorts": Preset(
        name="shorts",
        font_size_frac=0.045,
        position="center",
        margin_x_frac=0.10,
        outline_width=4,
        shadow_offset=2,
        font_color="#FFFFFF",
        highlight_color="#FFEB3B",
        outline_color="#000000",
        shadow_color="#000000",
        max_lines=2,
        mode="karaoke",
    ),
}


@dataclass(frozen=True)
class PlatformSafeArea:
    """Normalized frame insets that overlaid platform UI may cover.

    Caption ink (including support) must stay inside these insets. They bound
    text, not imagery, and describe portrait (9:16) playback surfaces.
    """

    left: float
    top: float
    right: float
    bottom: float


# Conservative approximations of each platform's published 1080x1920 safe-zone
# guidance: header/search (top), action rail (right), and the account/caption
# block plus navigation (bottom). Exact UI varies by app version and locale.
PLATFORM_SAFE_AREAS: dict[str, PlatformSafeArea] = {
    "tiktok": PlatformSafeArea(left=.05, top=.08, right=.12, bottom=.20),
    "reels": PlatformSafeArea(left=.05, top=.12, right=.11, bottom=.22),
    "shorts": PlatformSafeArea(left=.05, top=.08, right=.12, bottom=.20),
}
# No platform named: satisfy every supported vertical surface at once.
SOCIAL_SAFE_AREA = PlatformSafeArea(
    *(max(getattr(area, side) for area in PLATFORM_SAFE_AREAS.values())
      for side in ("left", "top", "right", "bottom"))
)
# Landscape players do not overlay vertical-feed UI; keep a title-safe border.
LANDSCAPE_TITLE_SAFE_AREA = PlatformSafeArea(left=.05, top=.05, right=.05, bottom=.07)


def resolve_platform_safe_area(platform: str | None, video_width: int, video_height: int) -> PlatformSafeArea:
    """Return the caption safe area for one platform, or all of them."""
    if video_height <= video_width:
        return LANDSCAPE_TITLE_SAFE_AREA
    if platform is None:
        return SOCIAL_SAFE_AREA
    key = platform.lower()
    if key not in PLATFORM_SAFE_AREAS:
        raise ValueError(f"Unknown platform safe area: {platform!r}. Choose from: {', '.join(PLATFORM_SAFE_AREAS)}")
    return PLATFORM_SAFE_AREAS[key]


def _get_preset(preset_name: str) -> Preset:
    preset = PRESETS.get(preset_name)
    if preset is None:
        raise ValueError(
            f"Unknown preset: {preset_name!r}. "
            f"Choose from: {', '.join(PRESETS)}"
        )
    return preset


def resolve_platform_preset(
    preset_name: str,
    video_width: int,
    video_height: int,
) -> dict[str, Any]:
    """Resolve only platform/layout constraints for a target surface."""

    p = _get_preset(preset_name)
    return {
        "font_size": int(video_height * p.font_size_frac),
        "position": p.position,
        "margin_x": int(video_width * p.margin_x_frac),
        "max_lines": p.max_lines,
        "mode": p.mode,
    }


def resolve_legacy_preset_style(preset_name: str) -> dict[str, Any]:
    """Return the historical baseline visual defaults for CLI compatibility."""

    p = _get_preset(preset_name)
    return {
        "outline_width": p.outline_width,
        "shadow_offset": p.shadow_offset,
        "font_color": p.font_color,
        "highlight_color": p.highlight_color,
        "outline_color": p.outline_color,
        "shadow_color": p.shadow_color,
    }


def resolve_preset(
    preset_name: str,
    video_width: int,
    video_height: int,
) -> dict[str, Any]:
    """Return the unchanged combined CLI preset payload."""

    return {
        **resolve_platform_preset(preset_name, video_width, video_height),
        **resolve_legacy_preset_style(preset_name),
    }
