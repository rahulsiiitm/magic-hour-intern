"""Deterministic template selection from a validated content/style profile."""

from __future__ import annotations

from dataclasses import dataclass

from .caption_style_presets import (CaptionStylePresetName, CaptionStylePreset, CAPTION_STYLE_PRESETS)
from src._4_layout.caption_composition import CaptionCompositionPolicy
from ..._1_understanding.content_profile import ContentStyleProfile, ProfileTone
from src.core.contracts import ContentFormat, PodcastFormat


TEMPLATE_REGISTRY_VERSION = 1


@dataclass(frozen=True)
class CaptionTemplateSpec:
    """V1 styling authority composed from existing renderer primitives.

    Frame containment, platform margins and aspect fitting remain LayoutConfig /
    LayoutEngine responsibilities. Local contrast support remains a safety pass.
    """
    template_id: str
    preset: CaptionStylePreset
    composition: CaptionCompositionPolicy = CaptionCompositionPolicy()
    version: int = TEMPLATE_REGISTRY_VERSION
    listed: bool = False


LAUNCH_TEMPLATE_IDS = (
    "podcast-short-clean", "clean-editorial",
    "educational-focus", "tech-premium", "social-punch",
    "cinematic-minimal",
)
TEMPLATE_CATALOG = {
    name.value: CaptionTemplateSpec(name.value, preset, listed=name.value in LAUNCH_TEMPLATE_IDS)
    for name, preset in CAPTION_STYLE_PRESETS.items()
}
FALLBACK_TEMPLATE_ID = "normal-subtitle"


@dataclass(frozen=True)
class TemplateSelection:
    template_id: str
    preset: CaptionStylePresetName
    version: int
    reason_codes: tuple[str, ...]
    fallback: bool = False
    source: str = "automatic"

    @property
    def template(self) -> CaptionTemplateSpec:
        return TEMPLATE_CATALOG[self.template_id]


def resolve_production_template(
    profile: ContentStyleProfile | None = None,
    *,
    podcast_format: PodcastFormat | None = None,
    explicit_template: str | CaptionStylePresetName | None = None,
    auto_template: str | CaptionStylePresetName | None = None,
) -> TemplateSelection:
    """Resolve explicit > Auto > safe fallback to one canonical catalog object.

    An invalid explicit request falls back; it never silently becomes Auto.
    Existing non-launch preset IDs remain accepted for CLI compatibility.
    """
    requested = explicit_template if explicit_template is not None else auto_template
    if requested is not None:
        key = requested.value if isinstance(requested, CaptionStylePresetName) else requested
        spec = TEMPLATE_CATALOG.get(key)
        if spec is not None:
            return TemplateSelection(spec.template_id, spec.preset.name, spec.version,
                                     ("selection:explicit" if explicit_template is not None else "selection:auto",),
                                     source="manual" if explicit_template is not None else "automatic")
        return TemplateSelection(FALLBACK_TEMPLATE_ID, CaptionStylePresetName.NORMAL_SUBTITLE,
                                 TEMPLATE_REGISTRY_VERSION, ("fallback:unknown-template",), True, "fallback")
    if profile is None:
        return TemplateSelection(FALLBACK_TEMPLATE_ID, CaptionStylePresetName.NORMAL_SUBTITLE,
                                 TEMPLATE_REGISTRY_VERSION, ("fallback:no-profile",), True, "fallback")
    common = (
        f"format:{profile.primary_format.value}",
        f"presentation:{profile.presentation_format.value}",
        f"tone:{profile.tone.value}",
    )
    if profile.primary_format is ContentFormat.PODCAST_INTERVIEW:
        preset = CaptionStylePresetName.PODCAST_SHORT_CLEAN
        reasons = (*common, f"delivery:{podcast_format.value}") if podcast_format else common
        return TemplateSelection(preset.value, preset, TEMPLATE_REGISTRY_VERSION, reasons)
    if profile.primary_format is ContentFormat.TALKING_HEAD:
        preset = (
            CaptionStylePresetName.CREATOR_STORY
            if profile.tone in {ProfileTone.REFLECTIVE, ProfileTone.VULNERABLE}
            else CaptionStylePresetName.CLEAN_EDITORIAL
        )
        return TemplateSelection(preset.value, preset, TEMPLATE_REGISTRY_VERSION, common)
    if profile.primary_format is ContentFormat.EDUCATIONAL_TUTORIAL:
        preset = CaptionStylePresetName.EDUCATIONAL_FOCUS
        return TemplateSelection(preset.value, preset, TEMPLATE_REGISTRY_VERSION, common)
    if profile.primary_format is ContentFormat.PRODUCT_DEMO:
        preset = CaptionStylePresetName.TECH_PREMIUM
        return TemplateSelection(preset.value, preset, TEMPLATE_REGISTRY_VERSION, common)
    if profile.primary_format is ContentFormat.STORY_VLOG:
        preset = (
            CaptionStylePresetName.CREATOR_STORY
            if profile.tone in {
                ProfileTone.REFLECTIVE, ProfileTone.VULNERABLE, ProfileTone.DRAMATIC,
            }
            else CaptionStylePresetName.CLEAN_EDITORIAL
        )
        return TemplateSelection(preset.value, preset, TEMPLATE_REGISTRY_VERSION, common)
    if profile.primary_format is ContentFormat.HIGH_ENERGY_ENTERTAINMENT:
        preset = CaptionStylePresetName.SOCIAL_PUNCH
        return TemplateSelection(preset.value, preset, TEMPLATE_REGISTRY_VERSION, common)
    if profile.primary_format is ContentFormat.CINEMATIC_EMOTIONAL:
        preset = CaptionStylePresetName.CINEMATIC_MINIMAL
        return TemplateSelection(preset.value, preset, TEMPLATE_REGISTRY_VERSION, common)

    return TemplateSelection(
        FALLBACK_TEMPLATE_ID,
        CaptionStylePresetName.NORMAL_SUBTITLE,
        TEMPLATE_REGISTRY_VERSION,
        (*common, "fallback:unknown-profile"),
        fallback=True,
        source="fallback",
    )
