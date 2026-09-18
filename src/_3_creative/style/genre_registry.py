"""Unified Multi-Genre Subtitle Design System Registry.

Maps video genre / content category to:
1. Curated Typography Font Pair (from bundled assets/fonts)
2. Distinct Layer 3 Placement Policy Archetype
3. Tailored Subtitle Visual Styling & Motion Parameters
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from src.core.contracts import (
    BOTTOM_CENTER_SAFE,
    ContentCategory,
    ContentFormat,
)
from src.core.models import (
    LayoutConfig,
    StyleConfig,
    VideoInfo,
)
from src._3_creative.style.caption_style_presets import (
    CaptionStylePresetName,
    CAPTION_STYLE_PRESETS,
    resolve_caption_style_preset,
)
from src._3_creative.typography.typography import (
    FONT_PAIRS,
    resolve_font_pair,
)


@dataclass(frozen=True)
class GenreDesignConfig:
    """Unified configuration for a genre's typography, placement, and subtitle design."""
    name: str
    category: ContentCategory
    font_pair_key: str
    preset_name: CaptionStylePresetName
    placement_archetype: str
    primary_color: str
    highlight_color: str
    glow_color: tuple[int, int, int] | None
    glow_alpha: int
    shadow_alpha: int
    shadow_blur: float
    uppercase: bool
    font_size_landscape: int
    font_size_portrait: int
    editorial_word_limit: int
    word_reveal_duration_ms: int
    description: str
    outline_width: int = 4
    editorial_scale: float | None = None


# ---------------------------------------------------------------------------
# Curated Genre Design Systems
# ---------------------------------------------------------------------------
GENRE_DESIGN_SYSTEMS: dict[ContentCategory, GenreDesignConfig] = {
    ContentCategory.PODCAST_INTERVIEW: GenreDesignConfig(
        name="Podcast & Interview",
        category=ContentCategory.PODCAST_INTERVIEW,
        font_pair_key="podcast_editorial",
        preset_name=CaptionStylePresetName.PODCAST_SHORT_EDITORIAL,
        placement_archetype="DIALOGUE_SIDE_AWARE",
        primary_color="#FFFFFF",
        highlight_color="#FFD700",  # Warm golden script accent
        glow_color=None,
        glow_alpha=0,
        shadow_alpha=210,
        shadow_blur=0.08,
        uppercase=False,
        font_size_landscape=46,
        font_size_portrait=54,
        editorial_word_limit=2,
        word_reveal_duration_ms=120,
        description="Conversational warmth with Montserrat SemiBold body and natural-casing Allura script emphasis with soft black glow and no harsh outline.",
        outline_width=0,
        editorial_scale=1.45,
    ),
    ContentCategory.PRODUCT_TECH: GenreDesignConfig(
        name="Product & Tech Demo",
        category=ContentCategory.PRODUCT_TECH,
        font_pair_key="tech_geometric",
        preset_name=CaptionStylePresetName.TECH_PREMIUM,
        placement_archetype="SUBJECT_OPPOSING",
        primary_color="#FFFFFF",
        highlight_color="#00E5FF",  # Crisp cyan cyber accent
        glow_color=(0, 229, 255),
        glow_alpha=65,
        shadow_alpha=175,
        shadow_blur=0.03,
        uppercase=True,
        font_size_landscape=44,
        font_size_portrait=50,
        editorial_word_limit=1,
        word_reveal_duration_ms=100,
        description="High-precision engineered aesthetic with Space Grotesk and Orbitron Bold, cyan cyber-glow, and subject-opposing corner placement avoiding device occlusion.",
    ),
    ContentCategory.EDUCATIONAL_TUTORIAL: GenreDesignConfig(
        name="Educational & Explainer",
        category=ContentCategory.EDUCATIONAL_TUTORIAL,
        font_pair_key="educational_focus",
        preset_name=CaptionStylePresetName.EDUCATIONAL_FOCUS,
        placement_archetype="BOTTOM_EDITORIAL",
        primary_color="#FFFFFF",
        highlight_color="#FFE082",  # Warm intellectual amber
        glow_color=None,
        glow_alpha=0,
        shadow_alpha=165,
        shadow_blur=0.05,
        uppercase=False,
        font_size_landscape=45,
        font_size_portrait=52,
        editorial_word_limit=1,
        word_reveal_duration_ms=130,
        description="Crystal-clear intellectual clarity using Inter Medium with punchy Montserrat ExtraBold concept callouts and stable lower-third centered placement.",
    ),
    ContentCategory.SOCIAL_ENTERTAINMENT: GenreDesignConfig(
        name="Social & Motivational Hype",
        category=ContentCategory.SOCIAL_ENTERTAINMENT,
        font_pair_key="social_impact",
        preset_name=CaptionStylePresetName.SOCIAL_PUNCH,
        placement_archetype="BOTTOM_EDITORIAL",
        primary_color="#FFFFFF",
        highlight_color="#FF6B4A",  # Urgent punchy coral/orange
        glow_color=(255, 107, 74),
        glow_alpha=55,
        shadow_alpha=190,
        shadow_blur=0.06,
        uppercase=True,
        font_size_landscape=50,
        font_size_portrait=58,
        editorial_word_limit=1,
        word_reveal_duration_ms=80,
        description="High-octane viral engagement with Poppins and Anton Regular, snappy word pop reveals, dynamic focal positioning, and punchy coral highlights.",
    ),
    ContentCategory.SPORTS: GenreDesignConfig(
        name="Sports & Kinetic Action",
        category=ContentCategory.SPORTS,
        font_pair_key="social_impact",
        preset_name=CaptionStylePresetName.SPORTS_HYPE,
        placement_archetype="BOTTOM_EDITORIAL",
        primary_color="#FFFFFF",
        highlight_color="#FFD166",  # High-energy athletic gold
        glow_color=(255, 209, 102),
        glow_alpha=60,
        shadow_alpha=190,
        shadow_blur=0.06,
        uppercase=True,
        font_size_landscape=50,
        font_size_portrait=58,
        editorial_word_limit=1,
        word_reveal_duration_ms=75,
        description="Athletic velocity and stadium impact with Anton and Poppins, tight line budgets, and high-contrast bold display accents.",
    ),
    ContentCategory.CINEMATIC_STORY: GenreDesignConfig(
        name="Cinematic Narrative & Drama",
        category=ContentCategory.CINEMATIC_STORY,
        font_pair_key="cinematic_story",
        preset_name=CaptionStylePresetName.CINEMATIC_MINIMAL,
        placement_archetype="BOTTOM_EDITORIAL",
        primary_color="#F7E7CE",  # Soft ivory
        highlight_color="#E2B057",  # Antique cinematic gold
        glow_color=(247, 231, 206),
        glow_alpha=35,
        shadow_alpha=140,
        shadow_blur=0.04,
        uppercase=False,
        font_size_landscape=42,
        font_size_portrait=48,
        editorial_word_limit=2,
        word_reveal_duration_ms=180,
        description="Literary cinematic drama using Cormorant Garamond and Cinzel Bold, letterbox-safe lower placement, and subtle ivory bloom.",
    ),
    ContentCategory.TALKING_HEAD: GenreDesignConfig(
        name="Talking Head & Creator Story",
        category=ContentCategory.TALKING_HEAD,
        font_pair_key="educational_focus",
        preset_name=CaptionStylePresetName.CLEAN_EDITORIAL,
        placement_archetype="BOTTOM_EDITORIAL",
        primary_color="#FFFFFF",
        highlight_color="#FFD700",
        glow_color=None,
        glow_alpha=0,
        shadow_alpha=160,
        shadow_blur=0.04,
        uppercase=False,
        font_size_landscape=46,
        font_size_portrait=52,
        editorial_word_limit=1,
        word_reveal_duration_ms=120,
        description="Authoritative creator content with clean typography and gesture-safe lower-third placement.",
    ),
    ContentCategory.OTHER: GenreDesignConfig(
        name="Universal Modern Default",
        category=ContentCategory.OTHER,
        font_pair_key="educational_focus",
        preset_name=CaptionStylePresetName.UNIVERSAL_FALLBACK,
        placement_archetype="DEFAULT_SAFE",
        primary_color="#FFFFFF",
        highlight_color="#FFD700",
        glow_color=None,
        glow_alpha=0,
        shadow_alpha=160,
        shadow_blur=0.04,
        uppercase=False,
        font_size_landscape=46,
        font_size_portrait=52,
        editorial_word_limit=1,
        word_reveal_duration_ms=120,
        description="Balanced, universal high-legibility subtitle layout safe across any general video.",
    ),
}


def get_genre_design(category: ContentCategory | str) -> GenreDesignConfig:
    """Retrieve the curated GenreDesignConfig for a given category."""
    if isinstance(category, str):
        cat_clean = category.lower().replace("_", "-").strip()
        # Direct lookup
        for cat, conf in GENRE_DESIGN_SYSTEMS.items():
            if cat.value == cat_clean or cat.name.lower() == cat_clean:
                return conf
        # Fallback aliases
        if "podcast" in cat_clean or "interview" in cat_clean:
            return GENRE_DESIGN_SYSTEMS[ContentCategory.PODCAST_INTERVIEW]
        if "tech" in cat_clean or "product" in cat_clean:
            return GENRE_DESIGN_SYSTEMS[ContentCategory.PRODUCT_TECH]
        if "educat" in cat_clean or "tutorial" in cat_clean or "how-to" in cat_clean or "explainer" in cat_clean:
            return GENRE_DESIGN_SYSTEMS[ContentCategory.EDUCATIONAL_TUTORIAL]
        if "social" in cat_clean or "motivat" in cat_clean or "reels" in cat_clean or "shorts" in cat_clean or "energy" in cat_clean:
            return GENRE_DESIGN_SYSTEMS[ContentCategory.SOCIAL_ENTERTAINMENT]
        if "sport" in cat_clean or "action" in cat_clean:
            return GENRE_DESIGN_SYSTEMS[ContentCategory.SPORTS]
        if "cinema" in cat_clean or "drama" in cat_clean or "story" in cat_clean:
            return GENRE_DESIGN_SYSTEMS[ContentCategory.CINEMATIC_STORY]
        return GENRE_DESIGN_SYSTEMS[ContentCategory.OTHER]
    return GENRE_DESIGN_SYSTEMS.get(category, GENRE_DESIGN_SYSTEMS[ContentCategory.OTHER])


def resolve_genre_design(
    category: ContentCategory | str,
    *,
    is_portrait: bool = False,
) -> tuple[StyleConfig, LayoutConfig, GenreDesignConfig]:
    """Resolve full, production-ready StyleConfig and LayoutConfig for the target genre."""
    design = get_genre_design(category)
    font_pair = resolve_font_pair(design.font_pair_key)
    font_size = design.font_size_portrait if is_portrait else design.font_size_landscape
    outline_width = design.outline_width
    outline_alpha = 0 if outline_width == 0 else 255
    editorial_scale = (
        design.editorial_scale
        if design.editorial_scale is not None
        else round(font_pair.highlight_scale, 3)
    )
    shadow_blur = (
        round(font_size * design.shadow_blur, 2)
        if design.shadow_blur < 1.0
        else design.shadow_blur
    )

    style = StyleConfig(
        font_path=str(font_pair.primary_font.path),
        editorial_font_path=str(font_pair.highlight_font.path),
        font_pair=design.font_pair_key,
        font_size=font_size,
        font_color=design.primary_color,
        highlight_color=design.highlight_color,
        outline_width=outline_width,
        outline_alpha=outline_alpha,
        editorial_scale=editorial_scale,
        uppercase=design.uppercase,
        editorial_word_limit=design.editorial_word_limit,
        style_v3=True,
        word_reveal_duration_ms=design.word_reveal_duration_ms,
        word_reveal_delay_ms=0,
        shadow_alpha=design.shadow_alpha,
        shadow_blur=shadow_blur,
        shadow_offset=0 if outline_width == 0 else 2,
        white_glow_enabled=(design.glow_color is not None and design.glow_alpha > 0),
        white_glow_alpha=design.glow_alpha,
    )

    margin_x = 48 if is_portrait else 80
    margin_y = 175 if is_portrait else 75
    layout = LayoutConfig(
        margin_x=margin_x,
        margin_y=margin_y,
        max_lines=2 if is_portrait else 2,
    )

    return style, layout, design


def detect_video_genre(
    video_identifier: str | Path,
    words_or_text: list[Any] | str | None = None,
) -> ContentCategory:
    """Heuristic content genre classifier based on video filename and transcript keywords."""
    stem = Path(video_identifier).stem.lower()

    # 1. Filename cues
    if any(k in stem for k in ("interview", "podcast", "holland", "shetty", "mandhana")):
        return ContentCategory.PODCAST_INTERVIEW
    if any(k in stem for k in ("product", "tech", "asus", "phone", "unboxing", "laptop", "hardware")):
        return ContentCategory.PRODUCT_TECH
    if any(k in stem for k in ("father", "promise", "story", "cinema", "narrative", "drama")):
        return ContentCategory.CINEMATIC_STORY
    if any(k in stem for k in ("lazy", "motivation", "discipline", "hype", "psychology", "habit", "neural")):
        return ContentCategory.SOCIAL_ENTERTAINMENT
    if any(k in stem for k in ("speak_better", "tutorial", "lesson", "lecture", "explain")):
        return ContentCategory.EDUCATIONAL_TUTORIAL
    if any(k in stem for k in ("sport", "f1", "race", "match")):
        return ContentCategory.SPORTS

    # 2. Transcript cues if provided
    text = ""
    if isinstance(words_or_text, str):
        text = words_or_text.lower()
    elif isinstance(words_or_text, list) and words_or_text:
        text = " ".join(getattr(w, "text", str(w)) for w in words_or_text).lower()

    if text:
        if any(k in text for k in ("interview", "podcast", "welcome to", "thank you for having me")):
            return ContentCategory.PODCAST_INTERVIEW
        if any(k in text for k in ("processor", "specs", "display", "battery", "hz", "oled", "device")):
            return ContentCategory.PRODUCT_TECH
        if any(k in text for k in ("my father", "he said to me", "promise", "years ago", "tears")):
            return ContentCategory.CINEMATIC_STORY
        if any(k in text for k in ("stop making excuses", "discipline", "lazy", "focus", "mindset")):
            return ContentCategory.SOCIAL_ENTERTAINMENT
        if any(k in text for k in ("how to", "step one", "for example", "concept", "principle")):
            return ContentCategory.EDUCATIONAL_TUTORIAL

    return ContentCategory.OTHER
