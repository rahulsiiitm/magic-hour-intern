"""Profile-driven production template selection."""


import pytest

from src._3_creative.style.caption_style_presets import CaptionStylePresetName
from src._1_understanding.content_profile import (
    CameraMode,
    ContentFormat,
    ContentStyleProfile,
    EditEnergy,
    Pace,
    ProfileTone,
    SpeakerMode,
)
from src._3_creative.semantics.creative_profile import VisualCharacter, VisualDensity
from src._3_creative.style.style_profiles import ContentCategory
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


@pytest.mark.parametrize("content_format", list(ContentFormat))
def test_profiles_cannot_select_manual_designs(content_format):
    context = profile(content_format, ContentCategory.OTHER)
    assert resolve_production_template(context).fallback
    selected = resolve_production_template(context, explicit_template="inline_accent")
    assert selected.template_id == "inline_accent"
    assert selected.preset is CaptionStylePresetName.INLINE_ACCENT


def test_retired_alias_is_not_a_current_product_identity():
    alias = resolve_production_template(explicit_template="podcast-short-clean")
    canonical = resolve_production_template(explicit_template="inline_accent")
    assert alias.fallback
    assert alias.template_id == "normal-subtitle"
    assert canonical.template_id == "inline_accent"
    assert "podcast-short-clean" not in TEMPLATE_CATALOG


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
        explicit_template="redline_kinetic", auto_template="handwritten_hero")
    assert selection.template_id == "redline_kinetic"
    assert selection.source == "manual"


@pytest.mark.parametrize("kwargs", [dict(explicit_template="unknown", auto_template="handwritten_hero"),
                                    dict(auto_template="unknown"), dict()])
def test_invalid_or_missing_template_has_deterministic_fallback(kwargs):
    first = resolve_production_template(**kwargs)
    assert first == resolve_production_template(**kwargs)
    assert first.template_id == "normal-subtitle"
    assert first.fallback
