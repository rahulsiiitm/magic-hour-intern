"""Bounded caption palettes selected from content-profile evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from ..._1_understanding.content_profile import ContentStyleProfile, ProfileTone
from ..semantics.creative_profile import VisualCharacter
from src.core.models import StyleConfig


PALETTE_REGISTRY_VERSION = 1


class PaletteId(str, Enum):
    NEUTRAL = "neutral-white"
    WARM = "warm-editorial"
    HUMAN = "human-rose"
    TECHNICAL = "technical-blue"
    ENERGY = "energy-amber"
    DRAMATIC = "dramatic-gold"
    MOTORSPORT_RED = "motorsport-red"


@dataclass(frozen=True)
class PaletteSelection:
    palette_id: PaletteId
    primary: str
    accent: str
    glow_rgb: tuple[int, int, int]
    reason_codes: tuple[str, ...]
    version: int = PALETTE_REGISTRY_VERSION


_PALETTES = {
    PaletteId.NEUTRAL: ("#FFFFFF", "#E7ECF2", (231, 236, 242)),
    PaletteId.WARM: ("#FFFDF8", "#F2DFC2", (242, 223, 194)),
    PaletteId.HUMAN: ("#FFFDF9", "#F2C6B8", (242, 198, 184)),
    PaletteId.TECHNICAL: ("#FFFFFF", "#9BD8FF", (155, 216, 255)),
    PaletteId.ENERGY: ("#FFFFFF", "#FFCA5C", (255, 202, 92)),
    PaletteId.DRAMATIC: ("#FFFDF7", "#F4D6A0", (244, 214, 160)),
    PaletteId.MOTORSPORT_RED: ("#FFFFFF", "#FD060A", (253, 6, 10)),
}


def resolve_palette(palette_id: PaletteId) -> PaletteSelection:
    """Explicit palette lookup; does not change automatic profile routing."""
    palette_id = PaletteId(palette_id)
    primary, accent, glow_rgb = _PALETTES[palette_id]
    return PaletteSelection(palette_id, primary, accent, glow_rgb, ("explicit-selection",))


def resolve_profile_palette(profile: ContentStyleProfile) -> PaletteSelection:
    """Choose an inspectable palette; no arbitrary model-produced hex values."""
    if profile.tone in {ProfileTone.VULNERABLE, ProfileTone.REFLECTIVE}:
        palette_id = PaletteId.HUMAN
    elif profile.tone is ProfileTone.TECHNICAL:
        palette_id = PaletteId.TECHNICAL
    elif profile.tone is ProfileTone.PLAYFUL:
        palette_id = PaletteId.ENERGY
    elif profile.tone is ProfileTone.DRAMATIC:
        palette_id = PaletteId.DRAMATIC
    elif profile.visual_character in {VisualCharacter.DARK, VisualCharacter.SOFT}:
        palette_id = PaletteId.WARM
    else:
        palette_id = PaletteId.NEUTRAL

    primary, accent, glow_rgb = _PALETTES[palette_id]
    return PaletteSelection(
        palette_id=palette_id,
        primary=primary,
        accent=accent,
        glow_rgb=glow_rgb,
        reason_codes=(
            f"tone:{profile.tone.value}",
            f"visual:{profile.visual_character.value}",
        ),
    )


def apply_profile_palette(style: StyleConfig, palette: PaletteSelection) -> StyleConfig:
    return replace(
        style,
        font_color=palette.primary,
        highlight_color=palette.accent,
        white_glow_color=palette.glow_rgb,
    )
