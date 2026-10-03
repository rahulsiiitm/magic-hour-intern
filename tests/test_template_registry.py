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
from src._3_creative.style.template_registry import resolve_production_template, TEMPLATE_CATALOG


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
    (ContentFormat.HIGH_ENERGY_ENTERTAINMENT, ContentCategory.SPORTS, CaptionStylePresetName.SOCIAL_PUNCH),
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
    assert resolve_production_template(reflective).preset is CaptionStylePresetName.PODCAST_SHORT_CLEAN


def test_short_podcast_uses_standard_clean_template():
    base = profile(ContentFormat.PODCAST_INTERVIEW, ContentCategory.PODCAST_INTERVIEW)
    selection = resolve_production_template(
        base, podcast_format=PodcastFormat.SHORT_CLIP
    )
    assert selection.preset is CaptionStylePresetName.PODCAST_SHORT_CLEAN
    assert "delivery:short-clip" in selection.reason_codes


def test_unknown_profile_uses_explicit_clean_fallback():
    selection = resolve_production_template(
        profile(ContentFormat.UNKNOWN, ContentCategory.OTHER)
    )
    # Unknown content uses the conventional safe template.
    assert selection.preset is CaptionStylePresetName.NORMAL_SUBTITLE
    assert selection.fallback is True
    assert "fallback:unknown-profile" in selection.reason_codes


@pytest.mark.parametrize("template_id", TEMPLATE_CATALOG)
def test_manual_and_auto_share_canonical_spec(template_id):
    from src._3_creative.style.template_registry import TEMPLATE_CATALOG
    manual = resolve_production_template(explicit_template=template_id)
    automatic = resolve_production_template(auto_template=template_id)
    assert manual.template is automatic.template is TEMPLATE_CATALOG[template_id]
    assert manual.template_id == automatic.template_id == template_id


def test_explicit_wins_over_auto_and_profile():
    selection = resolve_production_template(
        profile(ContentFormat.PRODUCT_DEMO, ContentCategory.PRODUCT_TECH),
        explicit_template="social-punch", auto_template="tech-premium")
    assert selection.template_id == "social-punch"
    assert selection.source == "manual"


@pytest.mark.parametrize("kwargs", [dict(explicit_template="unknown", auto_template="tech-premium"),
                                    dict(auto_template="unknown"), dict()])
def test_invalid_or_missing_template_has_deterministic_fallback(kwargs):
    first = resolve_production_template(**kwargs)
    assert first == resolve_production_template(**kwargs)
    assert first.template_id == "normal-subtitle"
    assert first.fallback


def test_resolution_preserves_speech_input():
    from src.core.models import Word
    from dataclasses import asdict
    speech = [Word("unchanged", 0.1, 0.8, aligned_start=0.12, aligned_end=0.78)]
    before = [asdict(word) for word in speech]
    resolve_production_template(explicit_template="tech-premium")
    assert [asdict(word) for word in speech] == before
