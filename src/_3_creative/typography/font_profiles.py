"""Semantic typography categories resolved to bundled concrete font profiles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .typography import FONT_REGISTRY, FontPair


class FontCategory(str, Enum):
    GEOMETRIC_TECH = "geometric-tech"
    MODERN_GROTESK = "modern-grotesk"
    CLEAN_UI_SANS = "clean-ui-sans"
    HUMANIST_SANS = "humanist-sans"
    EDITORIAL_SANS = "editorial-sans"
    BOLD_DISPLAY_SANS = "bold-display-sans"
    CONDENSED_DISPLAY = "condensed-display"
    HEAVY_IMPACT = "heavy-impact"
    FUTURISTIC_DISPLAY = "futuristic-display"
    SPORT_DISPLAY = "sport-display"
    ELEGANT_SERIF = "elegant-serif"
    EDITORIAL_SERIF = "editorial-serif"
    CINEMATIC_SERIF = "cinematic-serif"
    LUXURY_DISPLAY = "luxury-display"
    HANDWRITTEN_ACCENT = "handwritten-accent"
    SCRIPT_ELEGANT = "script-elegant"
    PLAYFUL_ROUNDED = "playful-rounded"
    CREATOR_SOCIAL = "creator-social"
    UNIVERSAL_FALLBACK = "universal-fallback"


@dataclass(frozen=True)
class FontProfile:
    """One usable body/hero pairing for a semantic typography category."""

    key: str
    category: FontCategory
    body_font: str
    hero_font: str
    body_style: str = "regular"
    hero_style: str = "regular"
    body_scale: float = 1.0
    hero_scale: float = 1.0

    def as_font_pair(self, *, highlight_multiplier: float = 1.0) -> FontPair:
        """Adapt this profile to the existing layout/renderer font contract."""
        return FontPair(
            key=f"font-profile:{self.key}",
            display_name=self.key.replace("-", " ").title(),
            primary_font=self.body_font,
            highlight_font=self.hero_font,
            primary_scale=self.body_scale,
            highlight_scale=self.hero_scale / highlight_multiplier,
        )


# Each category owns an ordered tuple so additional bundled choices can be
# appended later without changing style/category resolution. Selection remains
# deterministic: the first fully available profile wins.
FONT_PROFILES: dict[FontCategory, tuple[FontProfile, ...]] = {
    FontCategory.GEOMETRIC_TECH: (
        FontProfile(
            "geometric-tech-space-grotesk",
            FontCategory.GEOMETRIC_TECH,
            body_font="space_grotesk_medium",
            hero_font="space_grotesk_bold",
            body_style="medium",
            hero_style="bold",
            hero_scale=1.10,
        ),
    ),
    FontCategory.MODERN_GROTESK: (
        FontProfile("modern-grotesk-manrope", FontCategory.MODERN_GROTESK,
                    "manrope_medium", "manrope_extra_bold", "medium", "extra-bold", hero_scale=1.10),
    ),
    FontCategory.CLEAN_UI_SANS: (
        FontProfile("clean-ui-inter", FontCategory.CLEAN_UI_SANS,
                    "inter_medium", "inter_bold", "medium", "bold", hero_scale=1.10),
    ),
    FontCategory.HUMANIST_SANS: (
        FontProfile("humanist-sans-manrope", FontCategory.HUMANIST_SANS,
                    "manrope_medium", "manrope_extra_bold", "medium", "extra-bold", hero_scale=1.10),
    ),
    FontCategory.EDITORIAL_SANS: (
        FontProfile(
            "editorial-sans-manrope",
            FontCategory.EDITORIAL_SANS,
            body_font="manrope_medium",
            hero_font="manrope_extra_bold",
            body_style="medium",
            hero_style="extra-bold",
            hero_scale=1.08,
        ),
    ),
    FontCategory.BOLD_DISPLAY_SANS: (
        FontProfile("bold-display-poppins-anton", FontCategory.BOLD_DISPLAY_SANS,
                    "poppins_semibold", "anton_regular", "semibold", "display", hero_scale=1.08),
    ),
    FontCategory.CONDENSED_DISPLAY: (
        FontProfile("condensed-barlow", FontCategory.CONDENSED_DISPLAY,
                    "barlow_condensed_semibold", "barlow_condensed_bold", "semibold", "bold",
                    body_scale=1.03, hero_scale=1.12),
    ),
    FontCategory.HEAVY_IMPACT: (
        FontProfile("heavy-impact-poppins-anton", FontCategory.HEAVY_IMPACT,
                    "poppins_semibold", "anton_regular", "semibold", "display", hero_scale=1.08),
    ),
    FontCategory.FUTURISTIC_DISPLAY: (
        FontProfile("futuristic-rajdhani", FontCategory.FUTURISTIC_DISPLAY,
                    "rajdhani_semibold", "rajdhani_bold", "semibold", "bold",
                    body_scale=1.03, hero_scale=1.12),
    ),
    FontCategory.SPORT_DISPLAY: (
        FontProfile("sport-barlow", FontCategory.SPORT_DISPLAY,
                    "barlow_condensed_semibold", "barlow_condensed_bold", "semibold", "bold",
                    body_scale=1.03, hero_scale=1.12),
    ),
    FontCategory.ELEGANT_SERIF: (
        FontProfile("elegant-cormorant", FontCategory.ELEGANT_SERIF,
                    "cormorant_garamond_semibold", "cormorant_garamond_bold", "semibold", "bold",
                    body_scale=1.05, hero_scale=1.15),
    ),
    FontCategory.EDITORIAL_SERIF: (
        FontProfile("editorial-cormorant-playfair", FontCategory.EDITORIAL_SERIF,
                    "cormorant_garamond_semibold", "playfair_display_bold", "semibold", "bold",
                    body_scale=1.05, hero_scale=1.10),
    ),
    FontCategory.CINEMATIC_SERIF: (
        FontProfile("cinematic-cormorant", FontCategory.CINEMATIC_SERIF,
                    "cormorant_garamond_semibold", "cormorant_garamond_bold", "semibold", "bold",
                    body_scale=1.05, hero_scale=1.15),
    ),
    FontCategory.LUXURY_DISPLAY: (
        FontProfile("luxury-playfair", FontCategory.LUXURY_DISPLAY,
                    "playfair_display_semibold", "playfair_display_bold", "semibold", "bold",
                    body_scale=1.02, hero_scale=1.10),
    ),
    FontCategory.HANDWRITTEN_ACCENT: (
        FontProfile("handwritten-manrope-caveat", FontCategory.HANDWRITTEN_ACCENT,
                    "manrope_medium", "caveat_bold", "medium", "handwritten", hero_scale=1.25),
    ),
    FontCategory.SCRIPT_ELEGANT: (
        FontProfile("script-manrope-allura", FontCategory.SCRIPT_ELEGANT,
                    "manrope_medium", "allura_regular", "medium", "script", hero_scale=1.65),
    ),
    FontCategory.PLAYFUL_ROUNDED: (
        FontProfile("playful-poppins", FontCategory.PLAYFUL_ROUNDED,
                    "poppins_semibold", "poppins_extra_bold", "semibold", "extra-bold", hero_scale=1.10),
    ),
    FontCategory.CREATOR_SOCIAL: (
        FontProfile("creator-poppins", FontCategory.CREATOR_SOCIAL,
                    "poppins_semibold", "poppins_extra_bold", "semibold", "extra-bold", hero_scale=1.10),
    ),
    FontCategory.UNIVERSAL_FALLBACK: (
        FontProfile(
            "universal-fallback-montserrat-allura",
            FontCategory.UNIVERSAL_FALLBACK,
            body_font="montserrat_medium",
            hero_font="allura_regular",
            body_style="medium",
            hero_style="script",
            hero_scale=1.45,
        ),
    ),
}

DEFAULT_FONT_CATEGORY = FontCategory.EDITORIAL_SANS


def _assets_available(profile: FontProfile) -> bool:
    return all(
        key in FONT_REGISTRY and FONT_REGISTRY[key].path.is_file()
        for key in (profile.body_font, profile.hero_font)
    )


def resolve_font_profile(category: FontCategory | str) -> FontProfile:
    """Resolve deterministically, falling back to the bundled editorial base."""
    category = FontCategory(category)
    for profile in FONT_PROFILES.get(category, ()):
        if _assets_available(profile):
            return profile
    for profile in FONT_PROFILES[DEFAULT_FONT_CATEGORY]:
        if _assets_available(profile):
            return profile
    raise FileNotFoundError("No bundled font profile has usable body and hero assets.")


def font_profile_metadata(category: FontCategory | str) -> dict:
    """Describe the concrete body/hero selection and any safe fallback."""
    requested = FontCategory(category)
    profile = resolve_font_profile(requested)
    body = FONT_REGISTRY[profile.body_font]
    hero = FONT_REGISTRY[profile.hero_font]
    fallback_used = profile.category is not requested
    return {
        "requested_font_category": requested.value,
        "resolved_font_category": profile.category.value,
        "font_profile": profile.key,
        "normal_font_category": profile.category.value,
        "normal_font_key": body.key,
        "normal_font_file": str(body.path),
        "normal_weight": profile.body_style,
        "hero_font_category": profile.category.value,
        "hero_font_key": hero.key,
        "hero_font_file": str(hero.path),
        "hero_weight": profile.hero_style,
        "body_scale": profile.body_scale * body.optical_scale,
        "hero_scale": profile.hero_scale * hero.optical_scale,
        "fallback_used": fallback_used,
        "fallback_reason": (
            f"no complete bundled profile for {requested.value}"
            if fallback_used else None
        ),
    }
