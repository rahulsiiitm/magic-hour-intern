"""Shared production contracts: the core enum types.

Low-level models and higher-level policies both depend on these. Anchor names
and positions belong to ``_4_layout.geometry``.
"""

from __future__ import annotations

from enum import Enum

# ---------------------------------------------------------------------------
# Core Operational Enums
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
