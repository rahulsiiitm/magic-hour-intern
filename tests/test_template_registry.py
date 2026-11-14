"""Profile-driven production template selection."""


import pytest
from types import SimpleNamespace

from magic_hour_subtitles._3_creative.style.caption_style_presets import CaptionStylePresetName
from magic_hour_subtitles._1_understanding.content_profile import (
    CameraMode,
    ContentFormat,
    ContentStyleProfile,
    EditEnergy,
    Pace,
    ProfileTone,
    SpeakerMode,
)
from magic_hour_subtitles._3_creative.semantics.creative_profile import VisualCharacter, VisualDensity
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template, TEMPLATE_CATALOG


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
    selected = resolve_production_template(context, explicit_template="sara")
    assert selected.template_id == "sara"
    assert selected.preset is CaptionStylePresetName.SARA


def test_retired_alias_is_not_a_current_product_identity():
    alias = resolve_production_template(explicit_template="podcast-short-clean")
    canonical = resolve_production_template(explicit_template="sara")
    assert alias.fallback
    assert alias.template_id == "normal-subtitle"
    assert canonical.template_id == "sara"
    assert "podcast-short-clean" not in TEMPLATE_CATALOG


@pytest.mark.parametrize("template_id", TEMPLATE_CATALOG)
def test_manual_and_auto_share_canonical_spec(template_id):
    from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
    manual = resolve_production_template(explicit_template=template_id)
    automatic = resolve_production_template(auto_template=template_id)
    assert manual.template is automatic.template is TEMPLATE_CATALOG[template_id]
    assert manual.template_id == automatic.template_id == template_id


def test_explicit_wins_over_auto_and_profile():
    selection = resolve_production_template(
        profile(ContentFormat.PRODUCT_DEMO, ContentCategory.PRODUCT_TECH),
        explicit_template="redline_kinetic", auto_template="sara")
    assert selection.template_id == "redline_kinetic"
    assert selection.source == "manual"


@pytest.mark.parametrize("kwargs", [dict(explicit_template="unknown", auto_template="sara"),
                                    dict(auto_template="unknown"), dict()])
def test_invalid_or_missing_template_has_deterministic_fallback(kwargs):
    first = resolve_production_template(**kwargs)
    assert first == resolve_production_template(**kwargs)
    assert first.template_id == "normal-subtitle"
    assert first.fallback
    assert first.version == TEMPLATE_CATALOG["normal-subtitle"].version == first.template.version


def test_package_exposes_placement_policy_module():
    import magic_hour_subtitles._3_creative as creative
    from magic_hour_subtitles._3_creative.placement import placement_policy
    assert creative.placement_policy is placement_policy


def test_every_manual_template_has_a_label_and_one_face_side_planner():
    from magic_hour_subtitles._3_creative.style.template_registry import MANUAL_TEMPLATE_IDS
    from magic_hour_subtitles._3_creative.style.template_adaptation import landscape_face_side_planner
    for template_id in MANUAL_TEMPLATE_IDS:
        spec = TEMPLATE_CATALOG[template_id]
        assert spec.label and spec.listed
        if spec.landscape_face_side:
            assert callable(landscape_face_side_planner(spec))
    with pytest.raises(ValueError):
        landscape_face_side_planner(TEMPLATE_CATALOG["sara"])


def test_readable_floor_is_shared_by_every_template():
    from dataclasses import replace
    from magic_hour_subtitles.core.models import VideoInfo, StyleConfig, ResolvedWordStyle
    from magic_hour_subtitles._4_layout.resolved_caption_fit import below_readable_floor, minimum_readable_font_size
    video = VideoInfo(1280, 720, 30, 1.)
    style = replace(StyleConfig(), font_size=40)
    plan = SimpleNamespace(resolved_word_styles=(ResolvedWordStyle("f", 1., "#FFFFFF"),))
    assert minimum_readable_font_size(video) == 33 and not below_readable_floor(plan, style, video)
    small = SimpleNamespace(resolved_word_styles=(ResolvedWordStyle("f", .8, "#FFFFFF"),))
    assert below_readable_floor(small, style, video)


def test_placement_and_readability_are_settings_not_template_names():
    """Any template reuses a behavior by turning its setting on."""
    from dataclasses import replace
    from magic_hour_subtitles.pipeline import _uses_face_side_placement
    from magic_hour_subtitles._3_creative.style.template_registry import TemplateSelection
    from magic_hour_subtitles._3_creative.style.caption_style_presets import caption_style_preset_named

    def selection(template_id):
        spec = TEMPLATE_CATALOG[template_id]
        return TemplateSelection(template_id, spec.preset.name, spec.version, ())
    classic, automatic = SimpleNamespace(face_side_policy="classic"), SimpleNamespace(face_side_policy=None)
    assert _uses_face_side_placement(selection("redline_kinetic"), automatic)
    assert _uses_face_side_placement(selection("sara"), SimpleNamespace(face_side_policy="face-side"))
    assert not _uses_face_side_placement(selection("sara"), classic)
    assert not _uses_face_side_placement(selection("ezra"), automatic)
    original = TEMPLATE_CATALOG["ezra"]
    try:
        TEMPLATE_CATALOG["ezra"] = replace(original, face_side_placement=True)
        assert _uses_face_side_placement(selection("ezra"), automatic)
    finally:
        TEMPLATE_CATALOG["ezra"] = original
    assert [k for k, v in TEMPLATE_CATALOG.items() if v.face_side_placement] == ["redline_kinetic", "sara", "swatch", "caret", "spotlight"]
    assert caption_style_preset_named("pastor").large_display
    assert caption_style_preset_named("glow_script").authored_readability
    assert caption_style_preset_named("not-a-preset") is None


TEXT_GRAMMARS = ('kinetic_grammar', 'stressed_headline_grammar', 'isolated_word_grammar',
                 'script_word_grammar', 'balanced_row_width_ratio', 'background_card')


@pytest.mark.parametrize('template_id', sorted(TEMPLATE_CATALOG))
def test_every_template_is_fully_wired(template_id):
    """Adding a template: everything docs/TEMPLATES.md#adding-a-template lists is in place."""
    from pathlib import Path
    from magic_hour_subtitles._3_creative.motion.keyframe_motion import resolve_motion_preset
    from magic_hour_subtitles._3_creative.style.caption_style_presets import CAPTION_STYLE_PRESETS
    from magic_hour_subtitles._3_creative.style.template_registry import (
        CLI_ONLY_TEMPLATE_IDS, FALLBACK_TEMPLATE_ID, MANUAL_TEMPLATE_IDS)
    from scripts.showcase.run_founder_showcase import SHOWCASE
    spec = TEMPLATE_CATALOG[template_id]
    assert spec.template_id == template_id and spec.label
    assert spec.preset.name in CAPTION_STYLE_PRESETS
    assert sum(getattr(spec, flag) not in (False, None) for flag in TEXT_GRAMMARS) <= 1
    if spec.keyframe_motion is not None:
        resolve_motion_preset(spec.keyframe_motion)
    statuses = (template_id == FALLBACK_TEMPLATE_ID, template_id in MANUAL_TEMPLATE_IDS,
                template_id in CLI_ONLY_TEMPLATE_IDS)
    assert sum(statuses) == 1, 'declare the template in exactly one status list'
    if template_id in MANUAL_TEMPLATE_IDS:
        assert template_id in SHOWCASE, 'give the template a showcase clip'
    if spec.variants:
        from magic_hour_subtitles._3_creative.style.caption_overrides import supported_overrides
        from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
        names = [name for name, _ in spec.variants]
        assert len(set(names)) == len(names), 'look names must be unique'
        default = spec.variants[0][1]
        assert default.preset is spec.preset and default.background_card in (None, spec.background_card), (
            'the first look is the template itself')
        for name in names:
            look = resolve_production_template(explicit_template=template_id, variant=name).template
            assert supported_overrides(look) == supported_overrides(spec), "looks share the template's user controls"
    catalog = (Path(__file__).resolve().parents[1] / 'docs' / 'TEMPLATES.md').read_text(encoding='utf-8')
    assert f'| `{template_id}` |' in catalog, 'add the template to the docs/TEMPLATES.md catalog table'
