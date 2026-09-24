"""Unit tests for Phase 2B Creative Typography Architecture.

Covers:
1. Short talking-head clip retains identity (not hijacked by podcast-short-editorial).
2. Duration alone does not determine typography style family.
3. Truthful metadata reporting (requested vs resolved family/weight/file).
4. Alias reporting (is_alias=True, fallback_reason, true underlying asset).
5. Bundled font reporting (is_alias=False, requested == resolved).
6. Preset fallback with truthful explanation when fonts missing.
7. Weight 800 (ExtraBold) resolves to genuine ExtraBold (Montserrat-ExtraBold.ttf).
8. Apparent font metric measurement via FreeType glyph bounds.
9. Optical scale compensation dynamically computed without hardcoded family names.
10. Catalog-driven script font identification without family-name special-casing.
11. Bounded layout fitting (fit_caption_font_size) within [min_font_size, max_font_size].
12. Determinism across multiple invocations.
"""
from pathlib import Path
from dataclasses import replace
import pytest

from src.core.models import (
    Caption, CaptionPlan, CaptionStyle, LayoutConfig, StyleConfig, Tone, VideoInfo, Word,
)
from src._3_creative.style.caption_style_presets import (
    CaptionStylePreset,
    CaptionStylePresetName,
    FontCategory,
    StyleFamily,
    AnimationPolicy,
    apply_caption_style_preset,
    caption_style_preset_metadata,
    resolve_caption_style_preset,
)
from src._3_creative.style.podcast_short_form import select_short_form_preset
from src._3_creative.style.style_profiles import ContentCategory, PodcastFormat, resolve_podcast_format
from src._3_creative.typography.typography import (
    FONT_REGISTRY,
    FontPair,
    compute_optical_scale_ratio,
    is_script_font,
    measure_apparent_font_metric,
    resolve_font_pair,
)
from src._4_layout.layout import LayoutEngine, fit_caption_font_size


def test_short_talking_head_not_hijacked_by_podcast_editorial():
    """Requirement 1: Talking-head clip (<60s) is NOT hijacked by podcast-short-editorial."""
    format_type, _ = resolve_podcast_format(ContentCategory.TALKING_HEAD, 24.5)
    preset = select_short_form_preset(
        ContentCategory.TALKING_HEAD,
        format_type,
        is_v3=True,
    )
    assert preset is None, "Talking-head should not be hijacked by podcast short-form preset"


def test_duration_alone_does_not_override_style_family():
    """Requirement 2: Duration does not arbitrarily switch typography family for non-podcasts."""
    fmt_short, _ = resolve_podcast_format(ContentCategory.TALKING_HEAD, 30.0)
    fmt_long, _ = resolve_podcast_format(ContentCategory.TALKING_HEAD, 120.0)
    p_short = select_short_form_preset(ContentCategory.TALKING_HEAD, fmt_short, is_v3=True)
    p_long = select_short_form_preset(ContentCategory.TALKING_HEAD, fmt_long, is_v3=True)
    assert p_short == p_long is None


def test_truthful_metadata_reporting():
    """Requirement 3: Metadata truthfully reports requested vs resolved family/weight/file."""
    preset = resolve_caption_style_preset(CaptionStylePresetName.PODCAST_SHORT_EDITORIAL)
    style = apply_caption_style_preset(StyleConfig(style_v3=True), preset)
    meta = caption_style_preset_metadata(preset, style)

    assert "normal_requested_family" in meta
    assert "normal_resolved_family" in meta
    assert "normal_requested_weight" in meta
    assert "normal_resolved_weight" in meta
    assert "normal_is_alias" in meta
    assert "normal_fallback_reason" in meta
    assert "normal_actual_file" in meta
    assert "hero_requested_family" in meta
    assert "hero_resolved_family" in meta
    assert "optical_diagnostics" in meta


def test_alias_truthfulness_manrope():
    """Requirement 4: Manrope ExtraBold reports is_alias=True, resolved=Montserrat, weight=800."""
    manrope = FONT_REGISTRY["manrope_extra_bold"]
    assert manrope.is_alias is True
    assert manrope.requested_family == "Manrope"
    assert manrope.family == "Montserrat"
    assert manrope.weight == 800
    assert manrope.path.name == "Montserrat-ExtraBold.ttf"
    assert manrope.fallback_reason is not None
    assert "Manrope" in manrope.fallback_reason


def test_bundled_direct_font_reporting():
    """Requirement 5: Bundled fonts report is_alias=False and requested == resolved."""
    montserrat = FONT_REGISTRY["montserrat_bold"]
    assert montserrat.is_alias is False
    assert montserrat.requested_family == "Montserrat"
    assert montserrat.family == "Montserrat"
    assert montserrat.weight == 700
    assert montserrat.fallback_reason is None


def test_preset_missing_font_truthful_fallback():
    """Requirement 6: Preset requesting unavailable font falls back with explicit explanation."""
    test_preset = CaptionStylePreset(
        CaptionStylePresetName.PODCAST_SHORT_CLEAN,
        StyleFamily.CLEAN_EDITORIAL,
        FontCategory.MODERN_GROTESK,
        "non_existent_body_font", "non_existent_hero_font",
        1.0, 1.0, "#FFFFFF", False, 0.0, 0.0, 0.0, 0,
        AnimationPolicy.SUBTLE,
        False, 0, 1.0, 0.0, 0, 0, 0, 0.0, 0.0, False, 0, 0, 0.0, 1.0,
    )
    style = apply_caption_style_preset(StyleConfig(style_v3=True), test_preset)
    meta = caption_style_preset_metadata(test_preset, style)
    assert meta["fallback_used"] is True
    assert meta["fallback_reason"] is not None
    assert "missing preset font assets" in meta["fallback_reason"]


def test_weight_800_resolves_to_extrabold_asset():
    """Requirement 7: Weight 800 resolves to genuine ExtraBold font file, not Regular."""
    extrabold = FONT_REGISTRY["montserrat_extra_bold"]
    assert extrabold.weight == 800
    assert extrabold.path.name == "Montserrat-ExtraBold.ttf"
    assert extrabold.path.is_file()


def test_apparent_font_metric_measurement():
    """Requirement 8: Apparent font metric measures x-height and cap-height via FreeType glyph bounds."""
    font_path = FONT_REGISTRY["montserrat_bold"].path
    metric, method = measure_apparent_font_metric(font_path)

    assert method == "measured_glyph_bounds"
    assert metric > 0


def test_optical_scale_ratio_script_vs_sans():
    """Requirement 9: Optical scale compensation dynamically gives script font larger ratio without font-name hardcoding."""
    primary_path = FONT_REGISTRY["montserrat_bold"].path
    script_path = FONT_REGISTRY["allura_regular"].path

    ratio, diag = compute_optical_scale_ratio(primary_path, script_path)
    # Delicate script fonts have much smaller x-height, so ratio > 1.3
    assert ratio >= 1.30, f"Expected script optical scale ratio >= 1.30, got {ratio}"
    assert "primary:measured_glyph_bounds" in diag["optical_measurement_method"]
    assert diag["primary_apparent_metric"] > diag["highlight_apparent_metric"]


def test_is_script_font_catalog_driven():
    """Requirement 10: is_script_font identifies script/handwritten fonts without family name checks."""
    assert is_script_font("allura_regular") is True
    assert is_script_font("parisienne_regular") is True
    assert is_script_font("italianno_regular") is True
    assert is_script_font("caveat_bold") is True
    assert is_script_font("montserrat_bold") is False
    assert is_script_font("inter_medium") is False
    assert is_script_font("anton_regular") is False


def test_fit_caption_font_size_bounded_reduction():
    """Requirement 11: fit_caption_font_size reduces size within bounds when caption overflows line limit."""
    video = VideoInfo(720, 1280, 30.0, 10.0)
    style = StyleConfig(style_v3=True, font_size=60)
    layout = LayoutConfig(max_lines=2, margin_x=40, margin_y=80)

    # Long caption that would take 3+ lines at 60px
    words = [
        Word(f"word{i}", i * 0.4, (i + 1) * 0.4)
        for i in range(12)
    ]
    caption_style = CaptionStyle(
        font_color="#FFFFFF",
        active_color="#FFFF00",
        keyword_color="#00FF00",
    )
    plan = CaptionPlan(
        caption=Caption(words=words),
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=caption_style,
    )

    fitted_size, diags = fit_caption_font_size(
        video,
        style,
        layout,
        plan,
        min_font_size=28,
        max_font_size=70,
    )

    assert fitted_size < 60, f"Expected fitted size < 60, got {fitted_size}"
    assert fitted_size >= 28, f"Fitted size {fitted_size} violated min_font_size 28"
    assert diags["overflow_reduced"] is True
    assert diags["final_font_size"] == fitted_size


def test_typography_determinism():
    """Requirement 12: Typography resolution is 100% deterministic across multiple calls."""
    preset = resolve_caption_style_preset(CaptionStylePresetName.PODCAST_SHORT_EDITORIAL)
    style = apply_caption_style_preset(StyleConfig(style_v3=True), preset)
    meta1 = caption_style_preset_metadata(preset, style)
    meta2 = caption_style_preset_metadata(preset, style)
    assert meta1 == meta2
