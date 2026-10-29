"""Shared production contracts, anchor vocabularies, and core enum types.

This module defines repository-wide contracts and invariants that both low-level
models and higher-level domain policies depend upon, establishing a single
source of truth for anchor candidates, portrait constraints, and operational modes.
"""

from __future__ import annotations

from enum import Enum

# ---------------------------------------------------------------------------
# 1. Candidate Anchors (Strictly Conservative Production Vocabulary)
# ---------------------------------------------------------------------------
BOTTOM_CENTER_SAFE = "bottom-center-safe"
LOWER_LEFT = "lower-left"
LOWER_RIGHT = "lower-right"
LOWER_CENTER = "lower-center"
MIDDLE_CENTER_SAFE = "middle-center-safe"

V1_CANDIDATE_ANCHORS: tuple[str, ...] = (
    BOTTOM_CENTER_SAFE,
    LOWER_LEFT,
    LOWER_RIGHT,
    LOWER_CENTER,
)

FORBIDDEN_PRODUCTION_PREFIXES: tuple[str, ...] = (
    "top",
    "upper",
    "middle",
    "center",
)

# Explicit production-safe anchors that are whitelisted even if their name
# would otherwise match a forbidden prefix.
PRODUCTION_ANCHOR_WHITELIST: frozenset[str] = frozenset({
    MIDDLE_CENTER_SAFE,
})

# Portrait-only candidate set (CREATIVE mode, portrait orientation).
# Excludes lower-left / lower-right; middle-center-safe requires safety
# validation before it can be selected.
PORTRAIT_CANDIDATE_ANCHORS: tuple[str, ...] = (
    BOTTOM_CENTER_SAFE,
    MIDDLE_CENTER_SAFE,
)

# Proportional candidate bounding boxes (x0, y0, x1, y1) in [0..1] coordinate space
CANDIDATE_ZONES_PROPORTIONAL: dict[str, tuple[float, float, float, float]] = {
    BOTTOM_CENTER_SAFE: (0.15, 0.74, 0.85, 0.84),
    LOWER_CENTER: (0.20, 0.65, 0.80, 0.75),
    LOWER_LEFT: (0.05, 0.68, 0.45, 0.84),
    LOWER_RIGHT: (0.50, 0.68, 0.86, 0.84),
    MIDDLE_CENTER_SAFE: (0.15, 0.44, 0.85, 0.56),
}


def is_production_safe_anchor(anchor: str) -> bool:
    """Check if an anchor is permissible under global production safety invariants."""
    if anchor in PRODUCTION_ANCHOR_WHITELIST:
        return True
    return not any(anchor.startswith(prefix) for prefix in FORBIDDEN_PRODUCTION_PREFIXES)


def is_portrait_candidate_anchor(anchor: str) -> bool:
    """Check if an anchor is permitted under the portrait candidate restriction."""
    return anchor in PORTRAIT_CANDIDATE_ANCHORS


# ---------------------------------------------------------------------------
# 2. Core Operational Enums
# ---------------------------------------------------------------------------
class CaptionStyleMode(str, Enum):
    """Renderer/layout capability family selected by ``StyleConfig``."""

    CLASSIC = "classic"
    EDITORIAL = "editorial"
    POLISHED = "polished"
    DYNAMIC = "dynamic"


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


class PodcastFormat(str, Enum):
    """Delivery format for a podcast/talking-head video."""
    SHORT_CLIP = "short-clip"
    LONG_FORM = "long-form"


class ContentFormat(str, Enum):
    PODCAST_INTERVIEW = "podcast-interview"
    TALKING_HEAD = "talking-head"
    EDUCATIONAL_TUTORIAL = "educational-tutorial"
    PRODUCT_DEMO = "product-demo"
    STORY_VLOG = "story-vlog"
    HIGH_ENERGY_ENTERTAINMENT = "high-energy-entertainment"
    CINEMATIC_EMOTIONAL = "cinematic-emotional"
    UNKNOWN = "unknown"
