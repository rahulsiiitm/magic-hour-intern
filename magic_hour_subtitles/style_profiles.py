"""Deterministic manual content policies, independent of rendering versions."""

from dataclasses import dataclass
from enum import Enum

from .font_profiles import FontCategory


class ContentCategory(str, Enum):
    PODCAST_INTERVIEW = "podcast-interview"
    TALKING_HEAD = "talking-head"
    EDUCATIONAL_TUTORIAL = "educational-tutorial"
    PRODUCT_TECH = "product-tech"
    SOCIAL_ENTERTAINMENT = "social-entertainment"
    GAMING_STREAM = "gaming-stream"
    SPORTS = "sports"
    CINEMATIC_STORY = "cinematic-story"
    OTHER = "other"


class StyleFamily(str, Enum):
    CLEAN_EDITORIAL = "clean-editorial"
    INFORMATIVE = "informative"
    SOCIAL_ENERGETIC = "social-energetic"
    HIGH_ENERGY = "high-energy"
    CINEMATIC = "cinematic"
    POLISHED_PROMO = "polished-promo"


class PlacementPolicyType(str, Enum):
    BOTTOM_CENTER_SAFE = "bottom-center-safe"
    FACE_AWARE = "face-aware"
    CONTENT_AWARE = "content-aware"
    ACTION_AWARE = "action-aware"
    COMPOSITION_AWARE = "composition-aware"


@dataclass(frozen=True)
class StyleProfile:
    style_family: StyleFamily
    placement_policy: PlacementPolicyType
    font_category: FontCategory
    white_glow_highlight_alpha: int | None = None


_DEFAULT_PROFILE = StyleProfile(
    StyleFamily.CLEAN_EDITORIAL,
    PlacementPolicyType.BOTTOM_CENTER_SAFE,
    FontCategory.EDITORIAL_SANS,
    white_glow_highlight_alpha=75,
)
_CATEGORY_PROFILES = {
    ContentCategory.OTHER: _DEFAULT_PROFILE,
    ContentCategory.TALKING_HEAD: _DEFAULT_PROFILE,
    ContentCategory.PRODUCT_TECH: StyleProfile(
        StyleFamily.POLISHED_PROMO,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        FontCategory.GEOMETRIC_TECH,
        white_glow_highlight_alpha=88,
    ),
}

STYLE_FAMILY_FONT_CATEGORIES = {
    StyleFamily.CLEAN_EDITORIAL: FontCategory.EDITORIAL_SANS,
    StyleFamily.INFORMATIVE: FontCategory.CLEAN_UI_SANS,
    StyleFamily.SOCIAL_ENERGETIC: FontCategory.CREATOR_SOCIAL,
    StyleFamily.HIGH_ENERGY: FontCategory.BOLD_DISPLAY_SANS,
    StyleFamily.CINEMATIC: FontCategory.CINEMATIC_SERIF,
    StyleFamily.POLISHED_PROMO: FontCategory.GEOMETRIC_TECH,
}


def default_font_category(style_family: StyleFamily | str) -> FontCategory:
    return STYLE_FAMILY_FONT_CATEGORIES[StyleFamily(style_family)]


def resolve_style_profile(category: ContentCategory | str) -> StyleProfile:
    """Reject invalid input; use OTHER's profile for valid unmapped categories.

    Families are policy metadata for now. Typography and animation continue to
    come from the caller's existing style selection.
    """
    return _CATEGORY_PROFILES.get(ContentCategory(category), _DEFAULT_PROFILE)
