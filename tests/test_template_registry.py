"""Profile-driven production template selection."""

from dataclasses import replace

import pytest

from src._3_creative.style.caption_style_presets import CaptionStylePresetName
from src.understanding.content_profile import (
    CameraMode,
    ContentFormat,
    ContentStyleProfile,
    EditEnergy,
    Pace,
    ProfileTone,
    SpeakerMode,
)
from src._3_creative.semantics.creative_profile import VisualCharacter, VisualDensity
from src._3_creative.style.style_profiles import ContentCategory, PodcastFormat
from src._3_creative.style.template_registry import resolve_production_template


def profile(content_format, category, tone=ProfileTone.CALM):
    return ContentStyleProfile(
        content_format,
        category,
        tone,
        Pace.MEDIUM,
        SpeakerMode.UNKNOWN,
        VisualDensity.MEDIUM,
        VisualCharacter.NEUTRAL,
        EditEnergy.LOW,
        CameraMode.UNKNOWN,
        .8,
    )


@pytest.mark.parametrize("content_format,category,expected", [
    (ContentFormat.EDUCATIONAL_TUTORIAL, ContentCategory.EDUCATIONAL_TUTORIAL, CaptionStylePresetName.EDUCATIONAL_FOCUS),
    (ContentFormat.PRODUCT_DEMO, ContentCategory.PRODUCT_TECH, CaptionStylePresetName.TECH_PREMIUM),
    (ContentFormat.HIGH_ENERGY_ENTERTAINMENT, ContentCategory.SOCIAL_ENTERTAINMENT, CaptionStylePresetName.SOCIAL_PUNCH),
    (ContentFormat.HIGH_ENERGY_ENTERTAINMENT, ContentCategory.SPORTS, CaptionStylePresetName.SPORTS_HYPE),
    (ContentFormat.CINEMATIC_EMOTIONAL, ContentCategory.CINEMATIC_STORY, CaptionStylePresetName.CINEMATIC_MINIMAL),
])
def test_profile_resolves_registered_renderer_template(content_format, category, expected):
    selection = resolve_production_template(profile(content_format, category))
    assert selection.preset is expected
    assert selection.version == 1
    assert selection.fallback is False


def test_tone_changes_only_within_compatible_template_family():
    base = profile(ContentFormat.PODCAST_INTERVIEW, ContentCategory.PODCAST_INTERVIEW)
    assert resolve_production_template(base).preset is CaptionStylePresetName.PODCAST_SHORT_CLEAN
    reflective = replace(base, tone=ProfileTone.REFLECTIVE)
    assert resolve_production_template(reflective).preset is CaptionStylePresetName.PODCAST_SHORT_EDITORIAL


def test_short_podcast_uses_existing_reference_derived_editorial_template():
    base = profile(ContentFormat.PODCAST_INTERVIEW, ContentCategory.PODCAST_INTERVIEW)
    selection = resolve_production_template(
        base, podcast_format=PodcastFormat.SHORT_CLIP
    )
    assert selection.preset is CaptionStylePresetName.PODCAST_SHORT_EDITORIAL
    assert "delivery:short-clip" in selection.reason_codes


def test_unknown_profile_uses_explicit_clean_fallback():
    selection = resolve_production_template(
        profile(ContentFormat.UNKNOWN, ContentCategory.OTHER)
    )
    # Unknown content format routes to the universal fallback preset.
    assert selection.preset is CaptionStylePresetName.UNIVERSAL_FALLBACK
    assert selection.fallback is True
    assert "fallback:unknown-profile" in selection.reason_codes
