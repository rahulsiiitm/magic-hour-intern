"""Deterministic content policies, independent of rendering versions."""

from dataclasses import dataclass
from enum import Enum

from ..._4_layout.caption_composition import CaptionComposition
from ..typography.font_profiles import FontCategory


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
    UNKNOWN = "unknown"


class SubtitleMode(str, Enum):
    """User-facing subtitle rendering mode.

    CREATIVE  — Full creative engine: category-specific styling, semantic
                phrase prominence (PRIMARY/KEYWORD roles), visual placement
                analysis, and Universal Fallback for unrecognized content.

    NORMAL    — Predictable, conventional rendering: fixed bottom-center-safe
                placement, body-only typography, no creative role presentation.
                Semantic analysis may still run internally for pipeline
                compatibility, but visual output is never differentiated.
    """
    CREATIVE = "creative"
    NORMAL = "normal"



class PodcastFormat(str, Enum):
    """Delivery format for a podcast/talking-head video."""

    SHORT_CLIP = "short-clip"
    LONG_FORM = "long-form"


PODCAST_SHORT_CLIP_MAX_SECONDS = 60.0


def resolve_podcast_format(
    category: ContentCategory | str | None,
    duration_seconds: float,
    *,
    manual_override: PodcastFormat | str | None = None,
) -> tuple[PodcastFormat | None, str]:
    """Classify only podcast/talking-head content as short or long form.

    Short-clip reference styling is owned by podcast_short_form; this resolver
    only owns category, duration, and explicit format-override precedence.
    """

    normalized_category = ContentCategory(category) if category is not None else None
    if normalized_category not in {
        ContentCategory.PODCAST_INTERVIEW,
        ContentCategory.TALKING_HEAD,
    }:
        return None, "not-podcast"
    if manual_override is not None:
        return PodcastFormat(manual_override), "manual"
    return (
        PodcastFormat.SHORT_CLIP
        if duration_seconds <= PODCAST_SHORT_CLIP_MAX_SECONDS
        else PodcastFormat.LONG_FORM,
        "duration",
    )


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


class MotionIntensity(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class EmphasisIntensity(str, Enum):
    NORMAL = "normal"
    MODERATE = "moderate"
    STRONG = "strong"


class EditorialAllowance(str, Enum):
    NONE = "none"
    RARE = "rare"
    ALLOWED = "allowed"


class CaptionStability(str, Enum):
    HIGH = "high"
    BALANCED = "balanced"


class ScaleTendency(str, Enum):
    RESTRAINED = "restrained"
    BALANCED = "balanced"
    ENERGETIC = "energetic"
    EDITORIAL = "editorial"


class FutureAvoidanceTarget(str, Enum):
    NONE = "none"
    SUBJECT = "subject"
    INSTRUCTIONAL_CONTENT = "instructional-content"
    PRODUCT = "product"
    HUD = "hud"
    ACTION = "action"
    COMPOSITION = "composition"


@dataclass(frozen=True)
class StyleProfile:
    style_family: StyleFamily
    placement_policy: PlacementPolicyType
    font_category: FontCategory
    white_glow_highlight_alpha: int | None = None
    caption_style_preset: str | None = "clean-editorial"
    composition_policy: CaptionComposition = CaptionComposition.INLINE


@dataclass(frozen=True)
class CaptionBehaviorPolicy:
    """Small category-level behavior contract.

    Stability, smart-placement preference, and smart-region priority feed the
    existing placement planner. Scale tendency and future avoidance remain
    future-policy metadata; no new detector or coordinate system is implied.
    """

    preferred_vertical_region: str
    horizontal_alignment: str
    motion_intensity: MotionIntensity
    keyword_emphasis: EmphasisIntensity
    editorial_allowance: EditorialAllowance
    stability: CaptionStability
    max_lines: int
    scale_tendency: ScaleTendency
    smart_placement_preferred: bool
    future_avoidance: FutureAvoidanceTarget
    smart_region_priority: tuple[str, ...] = ("bottom-center",)
    fallback_placement: PlacementPolicyType = PlacementPolicyType.BOTTOM_CENTER_SAFE


_EDITORIAL_PROFILE = StyleProfile(
    StyleFamily.CLEAN_EDITORIAL,
    PlacementPolicyType.BOTTOM_CENTER_SAFE,
    FontCategory.EDITORIAL_SANS,
    white_glow_highlight_alpha=75,
    caption_style_preset="clean-editorial",
)
_DEFAULT_PROFILE = StyleProfile(
    StyleFamily.CLEAN_EDITORIAL,
    PlacementPolicyType.BOTTOM_CENTER_SAFE,
    FontCategory.UNIVERSAL_FALLBACK,
    white_glow_highlight_alpha=75,
    caption_style_preset="universal-fallback",
)
_CATEGORY_PROFILES = {
    ContentCategory.UNKNOWN: _DEFAULT_PROFILE,
    ContentCategory.OTHER: _EDITORIAL_PROFILE,
    ContentCategory.PODCAST_INTERVIEW: _EDITORIAL_PROFILE,
    ContentCategory.TALKING_HEAD: _EDITORIAL_PROFILE,
    ContentCategory.EDUCATIONAL_TUTORIAL: StyleProfile(
        StyleFamily.INFORMATIVE,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        FontCategory.CLEAN_UI_SANS,
        caption_style_preset="educational-focus",
    ),
    ContentCategory.PRODUCT_TECH: StyleProfile(
        StyleFamily.POLISHED_PROMO,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        FontCategory.GEOMETRIC_TECH,
        white_glow_highlight_alpha=88,
        caption_style_preset="tech-premium",
    ),
    ContentCategory.SOCIAL_ENTERTAINMENT: StyleProfile(
        StyleFamily.SOCIAL_ENERGETIC,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        FontCategory.CREATOR_SOCIAL,
        caption_style_preset="social-punch",
    ),
    ContentCategory.GAMING_STREAM: StyleProfile(
        StyleFamily.HIGH_ENERGY,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        FontCategory.FUTURISTIC_DISPLAY,
        caption_style_preset=None,
    ),
    ContentCategory.SPORTS: StyleProfile(
        StyleFamily.HIGH_ENERGY,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        FontCategory.SPORT_DISPLAY,
        caption_style_preset="sports-hype",
        composition_policy=CaptionComposition.HERO_SECOND_LINE,
    ),
    ContentCategory.CINEMATIC_STORY: StyleProfile(
        StyleFamily.CINEMATIC,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        FontCategory.CINEMATIC_SERIF,
        caption_style_preset="cinematic-minimal",
    ),
}


_CONSERVATIVE_BEHAVIOR = CaptionBehaviorPolicy(
    preferred_vertical_region="bottom",
    horizontal_alignment="center",
    motion_intensity=MotionIntensity.LOW,
    keyword_emphasis=EmphasisIntensity.NORMAL,
    editorial_allowance=EditorialAllowance.NONE,
    stability=CaptionStability.HIGH,
    max_lines=2,
    scale_tendency=ScaleTendency.RESTRAINED,
    smart_placement_preferred=False,
    future_avoidance=FutureAvoidanceTarget.NONE,
)

_CATEGORY_BEHAVIORS = {
    ContentCategory.PODCAST_INTERVIEW: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.LOW, EmphasisIntensity.MODERATE,
        EditorialAllowance.RARE, CaptionStability.HIGH, 2,
        ScaleTendency.RESTRAINED, True, FutureAvoidanceTarget.SUBJECT,
        smart_region_priority=("bottom-center", "bottom-left", "bottom-right"),
    ),
    ContentCategory.TALKING_HEAD: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.MODERATE, EmphasisIntensity.MODERATE,
        EditorialAllowance.RARE, CaptionStability.HIGH, 2,
        ScaleTendency.BALANCED, False, FutureAvoidanceTarget.SUBJECT,
        smart_region_priority=(
            "bottom-center", "middle-left", "middle-right",
            "bottom-left", "bottom-right",
        ),
    ),
    ContentCategory.EDUCATIONAL_TUTORIAL: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.LOW, EmphasisIntensity.STRONG,
        EditorialAllowance.RARE, CaptionStability.HIGH, 2,
        ScaleTendency.RESTRAINED, True, FutureAvoidanceTarget.INSTRUCTIONAL_CONTENT,
        smart_region_priority=(
            "bottom-center", "bottom-left", "bottom-right",
            "middle-left", "middle-right", "top-center",
        ),
    ),
    ContentCategory.PRODUCT_TECH: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.LOW, EmphasisIntensity.MODERATE,
        EditorialAllowance.RARE, CaptionStability.HIGH, 2,
        ScaleTendency.BALANCED, True, FutureAvoidanceTarget.PRODUCT,
        smart_region_priority=(
            "bottom-center", "bottom-left", "bottom-right",
            "middle-left", "middle-right", "top-center",
        ),
    ),
    ContentCategory.SOCIAL_ENTERTAINMENT: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.HIGH, EmphasisIntensity.STRONG,
        EditorialAllowance.ALLOWED, CaptionStability.BALANCED, 2,
        ScaleTendency.ENERGETIC, False, FutureAvoidanceTarget.SUBJECT,
        smart_region_priority=(
            "bottom-center", "bottom-left", "bottom-right",
            "middle-left", "middle-right",
        ),
    ),
    ContentCategory.GAMING_STREAM: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.HIGH, EmphasisIntensity.STRONG,
        EditorialAllowance.ALLOWED, CaptionStability.BALANCED, 2,
        ScaleTendency.ENERGETIC, True, FutureAvoidanceTarget.HUD,
        smart_region_priority=(
            "bottom-center", "bottom-left", "bottom-right",
            "middle-left", "middle-right", "top-center",
        ),
    ),
    ContentCategory.SPORTS: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.HIGH, EmphasisIntensity.STRONG,
        EditorialAllowance.ALLOWED, CaptionStability.HIGH, 2,
        ScaleTendency.ENERGETIC, True, FutureAvoidanceTarget.ACTION,
        smart_region_priority=(
            "bottom-center", "bottom-left", "bottom-right",
            "middle-left", "middle-right", "top-center",
        ),
    ),
    ContentCategory.CINEMATIC_STORY: CaptionBehaviorPolicy(
        "bottom", "center", MotionIntensity.LOW, EmphasisIntensity.MODERATE,
        EditorialAllowance.ALLOWED, CaptionStability.HIGH, 2,
        ScaleTendency.EDITORIAL, False, FutureAvoidanceTarget.COMPOSITION,
        smart_region_priority=(
            "bottom-center", "bottom-left", "bottom-right",
            "middle-left", "middle-right",
        ),
    ),
    ContentCategory.OTHER: _CONSERVATIVE_BEHAVIOR,
    ContentCategory.UNKNOWN: _CONSERVATIVE_BEHAVIOR,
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


def resolve_style_profile(category: ContentCategory | str | None) -> StyleProfile:
    """Resolve a valid content category to its deterministic visual profile.
    
    If category is UNKNOWN, OTHER, None, or unapproved/unsupported,
    strictly return the universal fallback profile.
    """
    if not category:
        return _DEFAULT_PROFILE
    try:
        norm = ContentCategory(category)
        return _CATEGORY_PROFILES.get(norm, _DEFAULT_PROFILE)
    except (ValueError, KeyError):
        return _DEFAULT_PROFILE


def resolve_caption_behavior_policy(
    category: ContentCategory | str | None,
    *,
    manual_override: CaptionBehaviorPolicy | None = None,
) -> CaptionBehaviorPolicy:
    """Resolve manual override, then category policy, then conservative fallback."""
    if manual_override is not None:
        return manual_override
    if not category:
        return _CONSERVATIVE_BEHAVIOR
    try:
        norm = ContentCategory(category)
        return _CATEGORY_BEHAVIORS.get(norm, _CONSERVATIVE_BEHAVIOR)
    except (ValueError, KeyError):
        return _CONSERVATIVE_BEHAVIOR
