"""Reusable opt-in creative caption presets for the V3 renderer."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from ..typography.font_profiles import FontCategory, resolve_font_profile
from ..palette.palette_registry import PaletteId, resolve_palette
from src.core.models import StyleConfig
from .style_profiles import StyleFamily
from .style_resolver import CaptionStyleMode, select_caption_style_mode
from .styles import DYNAMIC_STYLE_DEFAULTS, resolve_style_fonts
from ..typography.typography import FONT_REGISTRY, FontPair, resolve_font_pair


class CaptionStylePresetName(str, Enum):
    CLEAN_EDITORIAL = "clean-editorial"
    TECH_PREMIUM = "tech-premium"
    EDUCATIONAL_FOCUS = "educational-focus"
    SOCIAL_PUNCH = "social-punch"
    SPORTS_HYPE = "sports-hype"
    CINEMATIC_MINIMAL = "cinematic-minimal"
    CREATOR_STORY = "creator-story"
    CREATOR_CASUAL = "creator-casual"
    PODCAST_SHORT_CLEAN = "podcast-short-clean"
    PODCAST_SHORT_EDITORIAL = "podcast-short-editorial"
    PODCAST_SHORT_CALLIGRAPHY = "podcast-short-calligraphy"
    PODCAST_SHORT_SIGNATURE = "podcast-short-signature"
    UNIVERSAL_FALLBACK = "universal-fallback"
    NORMAL_SUBTITLE = "normal-subtitle"
    INLINE_ACCENT = "inline_accent"
    MONOCHROME_MICROTYPE = "monochrome_microtype"
    REDLINE_KINETIC = "redline_kinetic"
    HANDWRITTEN_HERO = "handwritten_hero"
    STACKED_CONDENSED = "stacked_condensed"
    SERIF_RAIL = "serif_rail"
    SARA = "sara"
    MILO = "milo"
    EZRA = "ezra"
    GLOW_SCRIPT = "glow_script"
    PASTOR = "pastor"


class AnimationPolicy(str, Enum):
    SUBTLE = "subtle"
    RESTRAINED = "restrained"
    MODERATE = "moderate"
    ENERGETIC = "energetic"


@dataclass(frozen=True)
class CaptionStylePreset:
    """Creative controls currently supported by the resolved V3 style."""

    name: CaptionStylePresetName
    style_family: StyleFamily
    font_category: FontCategory
    primary_font: str
    hero_font: str
    font_size_multiplier: float
    hero_scale: float
    hero_color: str
    uppercase: bool
    primary_tracking_em: float
    highlight_tracking_em: float
    hero_baseline_adjustment_em: float
    max_emphasis_words: int
    animation_policy: AnimationPolicy
    caption_enter_enabled: bool
    caption_enter_duration_ms: int
    caption_enter_scale_start: float
    caption_enter_y_offset_ratio: float
    word_reveal_duration_ms: int
    highlight_reveal_duration_ms: int
    shadow_alpha: int
    shadow_offset_ratio: float
    shadow_blur_ratio: float
    glow_enabled: bool
    glow_alpha: int
    glow_highlight_alpha: int
    glow_blur_ratio: float
    hero_reveal_scale_start: float | None = None
    # Bloom color; None keeps the style default (white).
    glow_rgb: tuple[int, int, int] | None = None
    # Optional centered dark glow ("haze") hugging the glyphs, and CSS
    # text-shadow paint order (drop shade beneath the glows). None/False keep
    # the existing style defaults.
    haze_rgb: tuple[int, int, int] | None = None
    haze_alpha: int = 215
    haze_blur_ratio: float = .08
    shadow_under_glow: bool = False
    smart_punctuation: bool = False
    remove_trailing_punctuation: bool = False


CAPTION_STYLE_PRESETS: dict[CaptionStylePresetName, CaptionStylePreset] = {
    CaptionStylePresetName.CLEAN_EDITORIAL: CaptionStylePreset(
        CaptionStylePresetName.CLEAN_EDITORIAL,
        StyleFamily.CLEAN_EDITORIAL,
        FontCategory.MODERN_GROTESK,
        "inter_medium", "playfair_display_bold",
        0.98, 1.22, "#F7E7CE", False, -0.010, 0.005, 0.0, 1,
        AnimationPolicy.SUBTLE,
        True, 240, 0.98, 0.005, 140, 180,
        145, 0.035, 0.055,
        True, 45, 60, 0.060, 0.94,
    ),
    CaptionStylePresetName.TECH_PREMIUM: CaptionStylePreset(
        CaptionStylePresetName.TECH_PREMIUM,
        StyleFamily.POLISHED_PROMO,
        FontCategory.GEOMETRIC_TECH,
        "space_grotesk_medium", "space_grotesk_bold",
        1.00, 1.12, "#9BD8FF", False, -0.010, 0.0, 0.0, 1,
        AnimationPolicy.RESTRAINED,
        True, 180, 0.96, 0.010, 110, 150,
        155, 0.035, 0.050,
        False, 0, 0, 0.055, 0.90,
    ),
    CaptionStylePresetName.EDUCATIONAL_FOCUS: CaptionStylePreset(
        CaptionStylePresetName.EDUCATIONAL_FOCUS,
        StyleFamily.INFORMATIVE,
        FontCategory.CLEAN_UI_SANS,
        "inter_medium", "montserrat_extra_bold",
        1.00, 1.18, "#FFE082", False, 0.0, -0.010, 0.0, 1,
        AnimationPolicy.RESTRAINED,
        True, 220, 0.98, 0.005, 130, 160,
        165, 0.035, 0.055,
        True, 45, 70, 0.060, 0.96,
    ),
    CaptionStylePresetName.SOCIAL_PUNCH: CaptionStylePreset(
        CaptionStylePresetName.SOCIAL_PUNCH,
        StyleFamily.SOCIAL_ENERGETIC,
        FontCategory.BOLD_DISPLAY_SANS,
        "poppins_semibold", "anton_regular",
        1.06, 1.40, "#FF6B4A", False, -0.020, 0.010, -0.010, 1,
        AnimationPolicy.ENERGETIC,
        True, 140, 0.92, 0.020, 80, 110,
        175, 0.045, 0.060,
        True, 60, 90, 0.070, 0.78,
    ),
    CaptionStylePresetName.SPORTS_HYPE: CaptionStylePreset(
        CaptionStylePresetName.SPORTS_HYPE,
        StyleFamily.HIGH_ENERGY,
        FontCategory.SPORT_DISPLAY,
        "barlow_condensed_semibold", "anton_regular",
        1.08, 1.48, "#FFD166", True, 0.010, 0.025, -0.015, 1,
        AnimationPolicy.ENERGETIC,
        True, 130, 0.90, 0.025, 75, 100,
        185, 0.050, 0.065,
        True, 65, 95, 0.070, 0.72,
    ),
    CaptionStylePresetName.CINEMATIC_MINIMAL: CaptionStylePreset(
        CaptionStylePresetName.CINEMATIC_MINIMAL,
        StyleFamily.CINEMATIC,
        FontCategory.EDITORIAL_SERIF,
        "manrope_medium", "instrument_serif_italic",
        0.94, 1.24, "#F4E6CE", False, 0.005, 0.0, -0.015, 1,
        AnimationPolicy.SUBTLE,
        True, 320, 0.99, 0.0, 180, 220,
        125, 0.025, 0.045,
        True, 30, 45, 0.055, 0.96,
    ),
    CaptionStylePresetName.CREATOR_STORY: CaptionStylePreset(
        CaptionStylePresetName.CREATOR_STORY,
        StyleFamily.SOCIAL_ENERGETIC,
        FontCategory.SCRIPT_ELEGANT,
        "manrope_medium", "allura_regular",
        1.00, 1.48, "#FFE0B2", False, -0.010, 0.0, -0.030, 1,
        AnimationPolicy.MODERATE,
        True, 190, 0.95, 0.012, 105, 150,
        160, 0.040, 0.060,
        True, 50, 80, 0.065, 0.90,
    ),
    CaptionStylePresetName.CREATOR_CASUAL: CaptionStylePreset(
        CaptionStylePresetName.CREATOR_CASUAL,
        StyleFamily.SOCIAL_ENERGETIC,
        FontCategory.HANDWRITTEN_ACCENT,
        "poppins_semibold", "caveat_bold",
        1.03, 1.40, "#FFD08A", False, -0.015, 0.0, -0.015, 1,
        AnimationPolicy.MODERATE,
        True, 175, 0.94, 0.014, 95, 145,
        165, 0.040, 0.060,
        True, 50, 82, 0.065, 0.86,
    ),
}


# Reference-derived short podcast treatments share the normal preset/renderer path.
CAPTION_STYLE_PRESETS.update({
    CaptionStylePresetName.PODCAST_SHORT_CLEAN: replace(
        CAPTION_STYLE_PRESETS[CaptionStylePresetName.EDUCATIONAL_FOCUS],
        name=CaptionStylePresetName.PODCAST_SHORT_CLEAN,
        primary_font="inter_bold", hero_font="montserrat_extra_bold",
        font_size_multiplier=1.00, hero_scale=1.20, hero_color="#FFFFFF",
        primary_tracking_em=-0.015, highlight_tracking_em=-0.020,
        caption_enter_y_offset_ratio=0.0, caption_enter_scale_start=1.0,
        word_reveal_duration_ms=80, highlight_reveal_duration_ms=110,
        hero_reveal_scale_start=0.96, glow_enabled=False,
    ),
    CaptionStylePresetName.PODCAST_SHORT_EDITORIAL: replace(
        CAPTION_STYLE_PRESETS[CaptionStylePresetName.CREATOR_STORY],
        name=CaptionStylePresetName.PODCAST_SHORT_EDITORIAL,
        primary_font="montserrat_semibold", hero_font="italianno_regular",
        font_size_multiplier=1.00, hero_scale=1.45, hero_color="#FFF9EF",
        caption_enter_y_offset_ratio=0.0, caption_enter_scale_start=1.0,
        word_reveal_duration_ms=100, highlight_reveal_duration_ms=140,
        hero_reveal_scale_start=0.98, glow_enabled=False,
    ),

})

for name, font in (
    (CaptionStylePresetName.PODCAST_SHORT_CALLIGRAPHY, "great_vibes_regular"),
    (CaptionStylePresetName.PODCAST_SHORT_SIGNATURE, "parisienne_regular"),
):
    CAPTION_STYLE_PRESETS[name] = replace(
        CAPTION_STYLE_PRESETS[CaptionStylePresetName.PODCAST_SHORT_EDITORIAL],
        name=name, hero_font=font,
    )


CAPTION_STYLE_PRESETS[CaptionStylePresetName.UNIVERSAL_FALLBACK] = CaptionStylePreset(
    CaptionStylePresetName.UNIVERSAL_FALLBACK,
    StyleFamily.CLEAN_EDITORIAL,
    FontCategory.UNIVERSAL_FALLBACK,
    "montserrat_medium", "allura_regular",
    1.00, 1.45, "#F7E7CE", False, -0.010, 0.0, -0.020, 1,
    AnimationPolicy.SUBTLE,
    True, 200, 0.96, 0.008, 110, 150,
    150, 0.035, 0.055,
    True, 45, 65, 0.060, 0.92,
)

# NORMAL_SUBTITLE: dedicated preset for NORMAL mode.
# Uses Akzidenz Grotesk (Inter Medium) typography for neutral, conventional subtitle delivery.
# Strictly medium-only font weight with no bold styling.
CAPTION_STYLE_PRESETS[CaptionStylePresetName.NORMAL_SUBTITLE] = CaptionStylePreset(
    CaptionStylePresetName.NORMAL_SUBTITLE,
    StyleFamily.CLEAN_EDITORIAL,
    FontCategory.MODERN_GROTESK,
    "akzidenz_grotesk_medium", "akzidenz_grotesk_medium",
    0.98, 1.00, "#F7E7CE", False, -0.010, 0.0, 0.0, 0,
    AnimationPolicy.SUBTLE,
    True, 200, 0.98, 0.005, 140, 180,
    140, 0.035, 0.055,
    True, 45, 60, 0.060, 0.94,
)


# Canonical design identity; the legacy ID remains an explicit input alias.
CAPTION_STYLE_PRESETS[CaptionStylePresetName.INLINE_ACCENT] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.PODCAST_SHORT_CLEAN],
    name=CaptionStylePresetName.INLINE_ACCENT,
    primary_font="inter_bold", hero_font="inter_bold",
    font_size_multiplier=.82, hero_scale=1.0, hero_color=resolve_palette(PaletteId.INLINE_MINT).accent,
    uppercase=True, primary_tracking_em=-.01, highlight_tracking_em=-.01,
    hero_baseline_adjustment_em=0., max_emphasis_words=1,
    animation_policy=AnimationPolicy.RESTRAINED,
    caption_enter_enabled=False, caption_enter_scale_start=1.,
    caption_enter_y_offset_ratio=0., word_reveal_duration_ms=80,
    highlight_reveal_duration_ms=80, hero_reveal_scale_start=1.,
    shadow_alpha=155, shadow_offset_ratio=.02, shadow_blur_ratio=.035,
    glow_enabled=False,
)

CAPTION_STYLE_PRESETS[CaptionStylePresetName.MONOCHROME_MICROTYPE] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.CINEMATIC_MINIMAL],
    name=CaptionStylePresetName.MONOCHROME_MICROTYPE,
    font_category=FontCategory.CLEAN_UI_SANS,
    primary_font="library_inter_static_inter_18pt_regular",
    hero_font="library_inter_static_inter_18pt_regular",
    font_size_multiplier=.50, hero_scale=1.,
    hero_color=resolve_palette(PaletteId.MICRO_MONO).accent,
    uppercase=False, primary_tracking_em=0., highlight_tracking_em=0.,
    hero_baseline_adjustment_em=0., max_emphasis_words=0,
    animation_policy=AnimationPolicy.RESTRAINED,
    caption_enter_enabled=False, caption_enter_scale_start=1.,
    caption_enter_y_offset_ratio=0., word_reveal_duration_ms=40,
    highlight_reveal_duration_ms=40, hero_reveal_scale_start=1.,
    shadow_alpha=90, shadow_offset_ratio=.01, shadow_blur_ratio=.02,
    glow_enabled=False,
)

CAPTION_STYLE_PRESETS[CaptionStylePresetName.REDLINE_KINETIC] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.SOCIAL_PUNCH],
    name=CaptionStylePresetName.REDLINE_KINETIC,
    primary_font="library_helvetica_now_display_extra_bold",
    hero_font="library_helvetica_now_display_extra_bold",
    font_size_multiplier=1.30, hero_scale=1.,
    hero_color=resolve_palette(PaletteId.MOTORSPORT_RED).accent,
    uppercase=True, primary_tracking_em=-.015, highlight_tracking_em=-.015,
    hero_baseline_adjustment_em=0., max_emphasis_words=1,
    animation_policy=AnimationPolicy.RESTRAINED,
    caption_enter_enabled=False, caption_enter_scale_start=1.,
    caption_enter_y_offset_ratio=0., word_reveal_duration_ms=40,
    highlight_reveal_duration_ms=90, hero_reveal_scale_start=.96,
    shadow_alpha=160, shadow_offset_ratio=.02, shadow_blur_ratio=.03,
    glow_enabled=False,
)

CAPTION_STYLE_PRESETS[CaptionStylePresetName.HANDWRITTEN_HERO] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.CREATOR_CASUAL],
    name=CaptionStylePresetName.HANDWRITTEN_HERO,
    font_category=FontCategory.HANDWRITTEN_ACCENT,
    primary_font="library_kalam_kalam_regular",
    hero_font="library_dancing_script_static_dancingscript_bold",
    font_size_multiplier=1., hero_scale=1.,
    hero_color=resolve_palette(PaletteId.HANDWRITTEN_LIME).accent,
    uppercase=False, primary_tracking_em=0., highlight_tracking_em=0.,
    hero_baseline_adjustment_em=0., max_emphasis_words=1,
    animation_policy=AnimationPolicy.RESTRAINED,
    caption_enter_enabled=False, caption_enter_scale_start=1.,
    caption_enter_y_offset_ratio=0., word_reveal_duration_ms=70,
    highlight_reveal_duration_ms=70, hero_reveal_scale_start=1.,
    shadow_alpha=155, shadow_offset_ratio=.02, shadow_blur_ratio=.03,
    glow_enabled=False,
)

CAPTION_STYLE_PRESETS[CaptionStylePresetName.STACKED_CONDENSED] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.EDUCATIONAL_FOCUS],
    name=CaptionStylePresetName.STACKED_CONDENSED,
    font_category=FontCategory.BOLD_DISPLAY_SANS,
    primary_font="anton_regular", hero_font="anton_regular",
    font_size_multiplier=1., hero_scale=1.,
    hero_color=resolve_palette(PaletteId.NEUTRAL).primary,
    uppercase=True, primary_tracking_em=-.01, highlight_tracking_em=-.01,
    hero_baseline_adjustment_em=0., max_emphasis_words=0,
    animation_policy=AnimationPolicy.RESTRAINED,
    caption_enter_enabled=True, caption_enter_duration_ms=60,
    caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
    word_reveal_duration_ms=60, highlight_reveal_duration_ms=60,
    hero_reveal_scale_start=1., shadow_alpha=140,
    shadow_offset_ratio=.01, shadow_blur_ratio=.02, glow_enabled=False,
)

CAPTION_STYLE_PRESETS[CaptionStylePresetName.SERIF_RAIL] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.CLEAN_EDITORIAL],
    name=CaptionStylePresetName.SERIF_RAIL,
    primary_font="inter_medium", hero_font="cormorant_garamond_semibold",
    font_size_multiplier=1., hero_scale=1., hero_color=resolve_palette(PaletteId.NEUTRAL).primary,
    uppercase=False, primary_tracking_em=0., highlight_tracking_em=0.,
    hero_baseline_adjustment_em=0., max_emphasis_words=0,
    animation_policy=AnimationPolicy.RESTRAINED,
    caption_enter_enabled=False, caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
    word_reveal_duration_ms=60, highlight_reveal_duration_ms=60, hero_reveal_scale_start=1.,
    shadow_alpha=140, shadow_offset_ratio=.01, shadow_blur_ratio=.025, glow_enabled=False,
)

# Sara recreates tscaps templates/sara (MIT, Franco Zanardi) at commit 9a34f7e.
# CSS text-shadow blur radii are two Gaussian standard deviations; Pillow blurs
# by standard deviation, so each CSS radius ratio is halved here.
CAPTION_STYLE_PRESETS[CaptionStylePresetName.SARA] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.CINEMATIC_MINIMAL],
    name=CaptionStylePresetName.SARA,
    primary_font="library_im_fell_english_imfeenrm28p",
    hero_font="library_im_fell_english_imfeenrm28p",
    font_size_multiplier=1., hero_scale=1.4, hero_color="#FFFFFF",
    uppercase=False, primary_tracking_em=-.048, highlight_tracking_em=-.048,
    hero_baseline_adjustment_em=0., max_emphasis_words=1,
    animation_policy=AnimationPolicy.SUBTLE,
    caption_enter_enabled=False, caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
    word_reveal_duration_ms=160, highlight_reveal_duration_ms=160, hero_reveal_scale_start=1.,
    # Soft shade: 0.084em offset, 0.238em blur, black at 50%.
    shadow_alpha=128, shadow_offset_ratio=.084, shadow_blur_ratio=.119,
    # Black bloom (the reference blooms in the text color): 0.286em blur.
    glow_rgb=(0, 0, 0), glow_enabled=True, glow_alpha=255, glow_highlight_alpha=255, glow_blur_ratio=.143,
    # Grey haze #6a6a6a tight against the glyphs: 0.159em blur.
    haze_rgb=(0x6a, 0x6a, 0x6a), haze_alpha=255, haze_blur_ratio=.0795,
    shadow_under_glow=True, smart_punctuation=True,
)

# Recreates tscaps templates/milo (MIT) @ 9a34f7e: Lobster small words over an
# Anton anchor word (sizes and rows: style.anchor_word_treatments). Small-word
# text-shadow 0 .04em .22em black at 70%; the anchor has none. Blur ratios are
# halved CSS radii, as for Sara.
CAPTION_STYLE_PRESETS[CaptionStylePresetName.MILO] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.CINEMATIC_MINIMAL],
    name=CaptionStylePresetName.MILO,
    primary_font="library_lobster_lobster_regular",
    hero_font="library_anton_anton_regular",
    font_size_multiplier=1., hero_scale=1., hero_color="#FFFFFF",
    uppercase=False, primary_tracking_em=0., highlight_tracking_em=0.,
    hero_baseline_adjustment_em=0., max_emphasis_words=1,
    animation_policy=AnimationPolicy.SUBTLE,
    caption_enter_enabled=False, caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
    word_reveal_duration_ms=40, highlight_reveal_duration_ms=40, hero_reveal_scale_start=1.,
    shadow_alpha=179, shadow_offset_ratio=.04, shadow_blur_ratio=.11,
    glow_enabled=False, glow_alpha=0, glow_highlight_alpha=0, glow_blur_ratio=.06,
    remove_trailing_punctuation=True,
)

# Recreates tscaps templates/ezra (MIT) @ 9a34f7e: Inter small lines around one
# isolated Playfair Display 800 word (sizes and rows:
# style.isolated_word_treatments). Every word carries text-shadow
# 0 .03em .25em black over a wide 0 0 .5em black haze at 21.25% (.25 contrast
# x .85); the drop shadow paints above the haze. Blur ratios are halved CSS
# radii, as for Sara.
CAPTION_STYLE_PRESETS[CaptionStylePresetName.EZRA] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.CINEMATIC_MINIMAL],
    name=CaptionStylePresetName.EZRA,
    primary_font="library_inter_static_inter_28pt_regular",
    hero_font="library_playfair_display_static_playfairdisplay_extrabold",
    font_size_multiplier=1., hero_scale=1., hero_color="#F5F0D0",
    uppercase=False, primary_tracking_em=0., highlight_tracking_em=0.,
    hero_baseline_adjustment_em=0., max_emphasis_words=1,
    animation_policy=AnimationPolicy.SUBTLE,
    caption_enter_enabled=False, caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
    word_reveal_duration_ms=120, highlight_reveal_duration_ms=120, hero_reveal_scale_start=1.,
    shadow_alpha=255, shadow_offset_ratio=.03, shadow_blur_ratio=.125,
    glow_enabled=False, glow_alpha=0, glow_highlight_alpha=0, glow_blur_ratio=.06,
    haze_rgb=(0, 0, 0), haze_alpha=54, haze_blur_ratio=.25,
)

# Recreates a VEED automatic-caption look (glow + script word): tightly
# tracked white Inter Bold in a black glow (centred shade, halo and wide
# bloom; the reference blooms in white; black reads on any frame), no
# backing; one occasional Pinyon Script word (sizes:
# style.script_word_treatments). Blur ratios are halved CSS radii, as for
# Sara; CSS paint order keeps both glows black at their edges.
CAPTION_STYLE_PRESETS[CaptionStylePresetName.GLOW_SCRIPT] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.CINEMATIC_MINIMAL],
    name=CaptionStylePresetName.GLOW_SCRIPT,
    primary_font="library_inter_static_inter_28pt_bold",
    hero_font="library_pinyon_script_pinyonscript_regular",
    font_size_multiplier=1., hero_scale=1., hero_color="#FFFFFF",
    uppercase=False, primary_tracking_em=-.045, highlight_tracking_em=0.,
    hero_baseline_adjustment_em=0., max_emphasis_words=1,
    animation_policy=AnimationPolicy.SUBTLE,
    caption_enter_enabled=False, caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
    word_reveal_duration_ms=0, highlight_reveal_duration_ms=70, hero_reveal_scale_start=1.,
    # Black reads weaker than white at the reference's radii, so a centred
    # shade (0.24em CSS blur) and a 0.14em halo carry a wide 0.3em bloom; all
    # three stay translucent (about 60%) so the glow stays soft.
    shadow_alpha=150, shadow_offset_ratio=0., shadow_blur_ratio=.12,
    glow_rgb=(0, 0, 0), glow_enabled=True, glow_alpha=150, glow_highlight_alpha=150, glow_blur_ratio=.15,
    haze_rgb=(0, 0, 0), haze_alpha=180, haze_blur_ratio=.07,
    shadow_under_glow=True,
)


# Pastor: one or two huge Anton headline words over short, quieter Montserrat
# support (roles and rows: style.stressed_headline_treatments). Colors come
# from PaletteId.PASTOR_YELLOW; a slight soft shadow is the only support.
CAPTION_STYLE_PRESETS[CaptionStylePresetName.PASTOR] = replace(
    CAPTION_STYLE_PRESETS[CaptionStylePresetName.REDLINE_KINETIC],
    name=CaptionStylePresetName.PASTOR,
    primary_font="library_montserrat_static_montserrat_semibold",
    hero_font="library_anton_anton_regular",
    font_size_multiplier=.9, hero_scale=1., hero_color="#F2E14C",
    uppercase=False, primary_tracking_em=0., highlight_tracking_em=0.,
    word_reveal_duration_ms=40, highlight_reveal_duration_ms=40, hero_reveal_scale_start=1.,
    shadow_alpha=150, shadow_offset_ratio=.03, shadow_blur_ratio=.05,
)

FONT_FAMILY_BY_KEY = {
    "akzidenz_grotesk_medium": "Akzidenz Grotesk",
    "akzidenz_grotesk_bold": "Akzidenz Grotesk",
    "akzidenz_grotesk_regular": "Akzidenz Grotesk",
    "italianno_regular": "Italianno",
    "great_vibes_regular": "Great Vibes",
    "parisienne_regular": "Parisienne",
    "roboto_bold": "Roboto",
    "montserrat_bold": "Montserrat",
    "montserrat_extra_bold": "Montserrat",
    "montserrat_medium": "Montserrat",
    "allura_regular": "Allura",
    "instrument_serif_italic": "Instrument Serif",
    "space_grotesk_medium": "Space Grotesk",
    "space_grotesk_bold": "Space Grotesk",
    "inter_medium": "Inter",
    "inter_bold": "Inter",
    "manrope_medium": "Manrope",
    "manrope_extra_bold": "Manrope",
    "poppins_semibold": "Poppins",
    "poppins_extra_bold": "Poppins",
    "anton_regular": "Anton",
    "barlow_condensed_semibold": "Barlow Condensed",
    "barlow_condensed_bold": "Barlow Condensed",
    "rajdhani_semibold": "Rajdhani",
    "rajdhani_bold": "Rajdhani",
    "cormorant_garamond_semibold": "Cormorant Garamond",
    "cormorant_garamond_bold": "Cormorant Garamond",
    "playfair_display_semibold": "Playfair Display",
    "playfair_display_bold": "Playfair Display",
    "caveat_bold": "Caveat",
}

FONT_STYLE_BY_KEY = {
    "akzidenz_grotesk_medium": "medium",
    "akzidenz_grotesk_bold": "bold",
    "akzidenz_grotesk_regular": "regular",
    "italianno_regular": "script",
    "great_vibes_regular": "script",
    "parisienne_regular": "script",
    "roboto_bold": "bold",
    "montserrat_bold": "bold",
    "montserrat_extra_bold": "extra-bold",
    "montserrat_medium": "medium",
    "allura_regular": "script",
    "instrument_serif_italic": "italic",
    "space_grotesk_medium": "medium",
    "space_grotesk_bold": "bold",
    "inter_medium": "medium",
    "inter_bold": "bold",
    "manrope_medium": "medium",
    "manrope_extra_bold": "extra-bold",
    "poppins_semibold": "semibold",
    "poppins_extra_bold": "extra-bold",
    "anton_regular": "display",
    "barlow_condensed_semibold": "semibold",
    "barlow_condensed_bold": "bold",
    "rajdhani_semibold": "semibold",
    "rajdhani_bold": "bold",
    "cormorant_garamond_semibold": "semibold",
    "cormorant_garamond_bold": "bold",
    "playfair_display_semibold": "semibold",
    "playfair_display_bold": "bold",
    "caveat_bold": "handwritten",
}

FONT_TYPOGRAPHY_CLASS_BY_KEY = {
    "akzidenz_grotesk_medium": "grotesque",
    "akzidenz_grotesk_bold": "grotesque",
    "akzidenz_grotesk_regular": "grotesque",
    "italianno_regular": "script",
    "great_vibes_regular": "script",
    "parisienne_regular": "script",
    "roboto_bold": "neutral-sans",
    "montserrat_bold": "geometric-sans",
    "montserrat_extra_bold": "geometric-sans",
    "montserrat_medium": "geometric-sans",
    "allura_regular": "script",
    "instrument_serif_italic": "italic-serif",
    "space_grotesk_medium": "geometric-sans",
    "space_grotesk_bold": "geometric-sans",
    "inter_medium": "neutral-sans",
    "inter_bold": "neutral-sans",
    "manrope_medium": "neutral-sans",
    "manrope_extra_bold": "neutral-sans",
    "poppins_semibold": "geometric-sans",
    "poppins_extra_bold": "geometric-sans",
    "anton_regular": "heavy-display",
    "barlow_condensed_semibold": "condensed",
    "barlow_condensed_bold": "condensed",
    "rajdhani_semibold": "condensed",
    "rajdhani_bold": "condensed-display",
    "cormorant_garamond_semibold": "editorial-serif",
    "cormorant_garamond_bold": "editorial-serif",
    "playfair_display_semibold": "editorial-serif",
    "playfair_display_bold": "editorial-serif",
    "caveat_bold": "handwritten",
}


def _resolve_preset_font_pair(
    preset: CaptionStylePreset,
) -> tuple[FontPair, bool, str | None, FontCategory]:
    """Resolve the requested contrast pair or one deterministic safe fallback."""
    requested_available = all(
        key in FONT_REGISTRY and FONT_REGISTRY[key].path.is_file()
        for key in (preset.primary_font, preset.hero_font)
    )
    if requested_available:
        primary_key = preset.primary_font
        hero_key = preset.hero_font
        resolved_category = preset.font_category
        fallback_used = False
        fallback_reason = None
    else:
        fallback = resolve_font_profile(preset.font_category)
        primary_key = fallback.body_font
        hero_key = fallback.hero_font
        resolved_category = fallback.category
        fallback_used = True
        missing = [
            key for key in (preset.primary_font, preset.hero_font)
            if key not in FONT_REGISTRY or not FONT_REGISTRY[key].path.is_file()
        ]
        fallback_reason = f"missing preset font assets: {', '.join(missing)}"

    hero = FONT_REGISTRY[hero_key]
    return (
        FontPair(
            key=f"caption-preset:{preset.name.value}",
            display_name=preset.name.value.replace("-", " ").title(),
            primary_font=primary_key,
            highlight_font=hero_key,
            primary_scale=1.0,
            highlight_scale=(
                preset.hero_scale
                / hero.optical_scale
                / DYNAMIC_STYLE_DEFAULTS.highlight_scale_multiplier
            ),
            highlight_baseline_shift_em=preset.hero_baseline_adjustment_em,
        ),
        fallback_used,
        fallback_reason,
        resolved_category,
    )


def resolve_caption_style_preset(
    name: CaptionStylePresetName | str,
) -> CaptionStylePreset:
    """Resolve a stable preset name before any rendering work starts."""
    try:
        key = CaptionStylePresetName(name)
        return CAPTION_STYLE_PRESETS[key]
    except (KeyError, ValueError):
        choices = ", ".join(item.value for item in CaptionStylePresetName)
        raise ValueError(f"Unknown caption style preset {name!r}. Choose from: {choices}") from None


def apply_caption_style_preset(
    style: StyleConfig,
    preset: CaptionStylePreset | CaptionStylePresetName | str,
) -> StyleConfig:
    """Apply an explicit preset without mutating category or pipeline state."""
    preset = (
        preset
        if isinstance(preset, CaptionStylePreset)
        else resolve_caption_style_preset(preset)
    )
    if select_caption_style_mode(style) is not CaptionStyleMode.DYNAMIC:
        raise ValueError("Caption style presets currently require the V3 renderer.")
    pair, _fallback_used, _fallback_reason, _resolved_category = (
        _resolve_preset_font_pair(preset)
    )
    profiled = resolve_style_fonts(replace(style, font_pair=pair))
    font_size = max(1, round(profiled.font_size * preset.font_size_multiplier))
    return replace(
        profiled,
        font_size=font_size,
        editorial_scale=preset.hero_scale,
        highlight_color=preset.hero_color,
        uppercase=preset.uppercase,
        primary_tracking_em=preset.primary_tracking_em,
        highlight_tracking_em=preset.highlight_tracking_em,
        highlight_baseline_shift_em=preset.hero_baseline_adjustment_em,
        editorial_word_limit=preset.max_emphasis_words,
        enable_animation=True,
        caption_enter_enabled=preset.caption_enter_enabled,
        caption_enter_duration_ms=preset.caption_enter_duration_ms,
        caption_enter_scale_start=preset.caption_enter_scale_start,
        caption_enter_y_offset_ratio=preset.caption_enter_y_offset_ratio,
        word_reveal_duration_ms=preset.word_reveal_duration_ms,
        highlight_reveal_duration_ms=preset.highlight_reveal_duration_ms,
        highlight_reveal_scale_start=preset.hero_reveal_scale_start,
        outline_width=0,
        shadow_alpha=preset.shadow_alpha,
        shadow_offset=max(0, round(font_size * preset.shadow_offset_ratio)),
        shadow_blur=round(font_size * preset.shadow_blur_ratio, 2),
        white_glow_enabled=preset.glow_enabled,
        white_glow_alpha=preset.glow_alpha,
        white_glow_highlight_alpha=preset.glow_highlight_alpha,
        white_glow_blur_ratio=preset.glow_blur_ratio,
        **({} if preset.glow_rgb is None else dict(white_glow_color=preset.glow_rgb)),
        caption_style_preset_source=preset.name.value,
        shadow_under_glow=preset.shadow_under_glow,
        smart_punctuation=preset.smart_punctuation,
        remove_trailing_punctuation=preset.remove_trailing_punctuation,
        **({} if preset.haze_rgb is None else dict(
            black_glow_enabled=True, black_glow_color=preset.haze_rgb,
            black_glow_alpha=preset.haze_alpha, black_glow_blur_ratio=preset.haze_blur_ratio,
            optical_core_glow_enabled=False)),
    )


def caption_style_preset_metadata(
    preset: CaptionStylePreset | CaptionStylePresetName | str,
    style: StyleConfig,
) -> dict:
    """Export requested and concrete preset values for diagnostics."""
    preset = (
        preset
        if isinstance(preset, CaptionStylePreset)
        else resolve_caption_style_preset(preset)
    )
    pair, fallback_used, fallback_reason, resolved_category = (
        _resolve_preset_font_pair(preset)
    )
    typography = resolve_font_pair(pair)
    primary = typography.primary_font
    hero = typography.highlight_font
    return {
        "caption_style_preset": preset.name.value,
        "style_family": preset.style_family.value,
        "requested_font_category": preset.font_category.value,
        "resolved_font_category": resolved_category.value,
        "font_profile": pair.key,
        "normal_font_category": resolved_category.value,
        "normal_font_key": primary.key,
        "normal_font_family": FONT_FAMILY_BY_KEY.get(primary.key, primary.family),
        "normal_requested_family": primary.requested_family or FONT_FAMILY_BY_KEY.get(primary.key, primary.family),
        "normal_resolved_family": primary.family,
        "normal_typography_class": FONT_TYPOGRAPHY_CLASS_BY_KEY.get(primary.key, primary.category),
        "normal_font_file": str(primary.path),
        "normal_actual_file": str(primary.path),
        "normal_weight": FONT_STYLE_BY_KEY.get(primary.key, str(primary.weight)),
        "normal_requested_weight": primary.requested_weight or primary.weight,
        "normal_resolved_weight": primary.weight,
        "normal_is_alias": primary.is_alias,
        "normal_fallback_reason": primary.fallback_reason,
        "hero_font_category": resolved_category.value,
        "hero_font_key": hero.key,
        "hero_font_family": FONT_FAMILY_BY_KEY.get(hero.key, hero.family),
        "hero_requested_family": hero.requested_family or FONT_FAMILY_BY_KEY.get(hero.key, hero.family),
        "hero_resolved_family": hero.family,
        "hero_typography_class": FONT_TYPOGRAPHY_CLASS_BY_KEY.get(hero.key, hero.category),
        "hero_font_file": str(hero.path),
        "hero_actual_file": str(hero.path),
        "hero_weight": FONT_STYLE_BY_KEY.get(hero.key, str(hero.weight)),
        "hero_requested_weight": hero.requested_weight or hero.weight,
        "hero_resolved_weight": hero.weight,
        "hero_is_alias": hero.is_alias,
        "hero_fallback_reason": hero.fallback_reason,
        "optical_diagnostics": typography.optical_diagnostics,
        "body_scale": style.normal_scale,
        "base_size_multiplier": preset.font_size_multiplier,
        "font_size": style.font_size,
        "primary_size": round(style.font_size * style.normal_scale),
        "hero_effective_size": round(style.font_size * style.editorial_scale),
        "hero_scale": style.editorial_scale,
        "hero_casing": "uppercase" if style.uppercase else "preserve",
        "hero_baseline_adjustment_em": style.highlight_baseline_shift_em,
        "keyword_color": style.highlight_color,
        "uppercase": style.uppercase,
        "primary_tracking_em": style.primary_tracking_em,
        "highlight_tracking_em": style.highlight_tracking_em,
        "max_emphasis_words": style.editorial_word_limit,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,

        "animation_policy": preset.animation_policy.value,
        "animation": {
            "enabled": style.enable_animation,
            "caption_enter_enabled": style.caption_enter_enabled,
            "caption_enter_duration_ms": style.caption_enter_duration_ms,
            "caption_enter_scale_start": style.caption_enter_scale_start,
            "caption_enter_y_offset_ratio": style.caption_enter_y_offset_ratio,
            "word_reveal_duration_ms": style.word_reveal_duration_ms,
            "highlight_reveal_duration_ms": style.highlight_reveal_duration_ms,
            "highlight_reveal_scale_start": style.highlight_reveal_scale_start,
        },
        "shadow": {
            "color": style.shadow_color,
            "alpha": style.shadow_alpha,
            "offset": style.shadow_offset,
            "blur": style.shadow_blur,
        },
        "glow": {
            "enabled": style.white_glow_enabled,
            "alpha": style.white_glow_alpha,
            "highlight_alpha": style.white_glow_highlight_alpha,
            "blur_ratio": style.white_glow_blur_ratio,
        },
        "stroke": {
            "width": style.outline_width,
            "color": style.outline_color,
        },
    }
