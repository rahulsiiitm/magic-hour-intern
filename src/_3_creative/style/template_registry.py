"""Deterministic template selection from a validated content/style profile."""

from __future__ import annotations

from dataclasses import dataclass

from .caption_style_presets import CaptionStylePresetName
from ..._1_understanding.content_profile import ContentStyleProfile, ProfileTone
from src.core.contracts import ContentCategory, ContentFormat, PodcastFormat


TEMPLATE_REGISTRY_VERSION = 1


@dataclass(frozen=True)
class TemplateSelection:
    template_id: str
    preset: CaptionStylePresetName
    version: int
    reason_codes: tuple[str, ...]
    fallback: bool = False


def resolve_production_template(
    profile: ContentStyleProfile,
    *,
    podcast_format: PodcastFormat | None = None,
) -> TemplateSelection:
    """Choose only renderer-backed templates; never invent visual parameters."""
    common = (
        f"format:{profile.primary_format.value}",
        f"presentation:{profile.presentation_format.value}",
        f"tone:{profile.tone.value}",
    )
    if profile.primary_format is ContentFormat.PODCAST_INTERVIEW:
        preset = (
            CaptionStylePresetName.PODCAST_SHORT_EDITORIAL
            if podcast_format is PodcastFormat.SHORT_CLIP
            or profile.tone in {ProfileTone.REFLECTIVE, ProfileTone.VULNERABLE}
            else CaptionStylePresetName.PODCAST_SHORT_CLEAN
        )
        reasons = (*common, f"delivery:{podcast_format.value}") if podcast_format else common
        return TemplateSelection(f"podcast/{preset.value}", preset, 1, reasons)
    if profile.primary_format is ContentFormat.TALKING_HEAD:
        preset = (
            CaptionStylePresetName.CREATOR_STORY
            if profile.tone in {ProfileTone.REFLECTIVE, ProfileTone.VULNERABLE}
            else CaptionStylePresetName.CLEAN_EDITORIAL
        )
        return TemplateSelection(f"talking-head/{preset.value}", preset, 1, common)
    if profile.primary_format is ContentFormat.EDUCATIONAL_TUTORIAL:
        preset = CaptionStylePresetName.EDUCATIONAL_FOCUS
        return TemplateSelection("education/focus", preset, 1, common)
    if profile.primary_format is ContentFormat.PRODUCT_DEMO:
        preset = CaptionStylePresetName.TECH_PREMIUM
        return TemplateSelection("product/tech-premium", preset, 1, common)
    if profile.primary_format is ContentFormat.STORY_VLOG:
        preset = (
            CaptionStylePresetName.CREATOR_STORY
            if profile.tone in {
                ProfileTone.REFLECTIVE, ProfileTone.VULNERABLE, ProfileTone.DRAMATIC,
            }
            else CaptionStylePresetName.CREATOR_CASUAL
        )
        return TemplateSelection(f"story/{preset.value}", preset, 1, common)
    if profile.primary_format is ContentFormat.HIGH_ENERGY_ENTERTAINMENT:
        preset = (
            CaptionStylePresetName.SPORTS_HYPE
            if profile.category is ContentCategory.SPORTS
            else CaptionStylePresetName.SOCIAL_PUNCH
        )
        return TemplateSelection(f"energy/{preset.value}", preset, 1, common)
    if profile.primary_format is ContentFormat.CINEMATIC_EMOTIONAL:
        preset = CaptionStylePresetName.CINEMATIC_MINIMAL
        return TemplateSelection("cinematic/minimal", preset, 1, common)

    return TemplateSelection(
        "fallback/universal-fallback",
        CaptionStylePresetName.UNIVERSAL_FALLBACK,
        TEMPLATE_REGISTRY_VERSION,
        (*common, "fallback:unknown-profile"),
        fallback=True,
    )
