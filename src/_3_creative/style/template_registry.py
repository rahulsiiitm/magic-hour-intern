"""Explicit manual template identities composed from production primitives."""

from __future__ import annotations

from dataclasses import dataclass

from .caption_style_presets import (CaptionStylePresetName, CaptionStylePreset, CAPTION_STYLE_PRESETS)
from src._4_layout.caption_composition import CaptionCompositionPolicy
from ..palette.palette_registry import PaletteId
from ..motion.motion_style_plan import MotionStylePlan, MotionProvenance
from .style_profiles import PlacementPolicyType
from ..._1_understanding.content_profile import ContentStyleProfile
from src.core.contracts import PodcastFormat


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
    palette_id: PaletteId | None = None
    motion: MotionStylePlan | None = None
    max_lines: int | None = None
    default_placement: PlacementPolicyType | None = None
    accent_active_only: bool = False
    emphasis_threshold: float | None = None
    emphasis_fraction: float = 1.0
    emphasis_gap_seconds: float = 0.0
    preferred_regions: tuple[str, ...] = ()
    allowed_placements: tuple[str, ...] = ()
    quiet_typography: bool = False
    kinetic_grammar: bool = False
    handwritten_grammar: bool = False
    stack_grammar: bool = False
    rail_grammar: bool = False
    text_blend_mode: str = "normal"
    hero_threshold: float = 15.0
    hero_fraction: float = .10
    hero_gap_seconds: float = 6.0


LAUNCH_TEMPLATE_IDS = (
    "inline_accent", "serif_rail",
    "stacked_condensed", "handwritten_hero", "redline_kinetic",
    "monochrome_microtype",
)
TEMPLATE_CATALOG = {
    name.value: CaptionTemplateSpec(name.value, preset, listed=name.value in LAUNCH_TEMPLATE_IDS)
    for name, preset in CAPTION_STYLE_PRESETS.items()
    if name not in (CaptionStylePresetName.CLEAN_EDITORIAL, CaptionStylePresetName.PODCAST_SHORT_CLEAN, CaptionStylePresetName.CINEMATIC_MINIMAL,
                    CaptionStylePresetName.SOCIAL_PUNCH, CaptionStylePresetName.TECH_PREMIUM,
                    CaptionStylePresetName.EDUCATIONAL_FOCUS)
}
TEMPLATE_CATALOG["inline_accent"] = CaptionTemplateSpec(
    "inline_accent", CAPTION_STYLE_PRESETS[CaptionStylePresetName.INLINE_ACCENT],
    version=2, listed=True, palette_id=PaletteId.INLINE_MINT, max_lines=2,
    default_placement=PlacementPolicyType.BOTTOM_CENTER_SAFE, accent_active_only=True,
    emphasis_threshold=11.0, emphasis_fraction=.45, emphasis_gap_seconds=1.4,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=80., highlight_reveal_duration_ms=80.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:inline_accent",))),
)
TEMPLATE_CATALOG["monochrome_microtype"] = CaptionTemplateSpec(
    "monochrome_microtype", CAPTION_STYLE_PRESETS[CaptionStylePresetName.MONOCHROME_MICROTYPE],
    version=2, listed=True, palette_id=PaletteId.MICRO_MONO, max_lines=2,
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    quiet_typography=True, emphasis_threshold=float("inf"), emphasis_fraction=0.,
    preferred_regions=("middle-left", "middle-right", "middle-center", "bottom-center"),
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=40., highlight_reveal_duration_ms=40.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:monochrome_microtype",))),
)
TEMPLATE_CATALOG["redline_kinetic"] = CaptionTemplateSpec(
    "redline_kinetic", CAPTION_STYLE_PRESETS[CaptionStylePresetName.REDLINE_KINETIC],
    version=3, listed=True, palette_id=PaletteId.MOTORSPORT_RED, max_lines=3,
    composition=CaptionCompositionPolicy(caption_width_ratio=.24),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-left", "middle-right", "middle-center", "bottom-center"),
    allowed_placements=("FACE_LEFT", "FACE_RIGHT", "middle-left", "middle-right",
                        "middle-center", "bottom-center"),
    kinetic_grammar=True, emphasis_threshold=11., emphasis_fraction=.35,
    emphasis_gap_seconds=1.4,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=60., highlight_reveal_duration_ms=60.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:redline_kinetic",))),
)
TEMPLATE_CATALOG["handwritten_hero"] = CaptionTemplateSpec(
    "handwritten_hero", CAPTION_STYLE_PRESETS[CaptionStylePresetName.HANDWRITTEN_HERO],
    version=2, listed=True, palette_id=PaletteId.HANDWRITTEN_LIME, max_lines=3,
    composition=CaptionCompositionPolicy(hero_uppercase=True),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-left", "middle-right", "middle-center", "bottom-center"),
    handwritten_grammar=True, emphasis_threshold=11., emphasis_fraction=.35,
    emphasis_gap_seconds=1.4, hero_threshold=15., hero_fraction=.10,
    hero_gap_seconds=6.,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=70., highlight_reveal_duration_ms=70.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:handwritten_hero",))),
)
TEMPLATE_CATALOG["stacked_condensed"] = CaptionTemplateSpec(
    "stacked_condensed", CAPTION_STYLE_PRESETS[CaptionStylePresetName.STACKED_CONDENSED],
    version=3, listed=True, palette_id=PaletteId.NEUTRAL, max_lines=4,
    composition=CaptionCompositionPolicy(line_gap_multiplier=.8,whole_caption_reveal=True,word_spacing_multiplier=2.4),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-center", "middle-left", "middle-right", "bottom-center"),
    stack_grammar=True, text_blend_mode="difference", emphasis_fraction=0.,
    motion=MotionStylePlan(caption_enter_enabled=True,caption_enter_duration_ms=60.,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=60., highlight_reveal_duration_ms=60.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:stacked_condensed",))),
)
TEMPLATE_CATALOG["serif_rail"] = CaptionTemplateSpec(
    "serif_rail", CAPTION_STYLE_PRESETS[CaptionStylePresetName.SERIF_RAIL],
    version=2, listed=True, palette_id=PaletteId.NEUTRAL, max_lines=4,
    composition=CaptionCompositionPolicy(caption_width_ratio=.9),
    default_placement=PlacementPolicyType.BOTTOM_CENTER_SAFE,
    preferred_regions=("bottom-center",), allowed_placements=("bottom-center",),
    rail_grammar=True, emphasis_threshold=11., emphasis_fraction=.45, emphasis_gap_seconds=2.,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=60., highlight_reveal_duration_ms=60.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:serif_rail",))),
)

TEMPLATE_ALIASES = {"clean-editorial": "serif_rail", "podcast-short-clean": "inline_accent", "cinematic-minimal": "monochrome_microtype",
                    "social-punch": "redline_kinetic", "tech-premium": "handwritten_hero", "educational-focus": "stacked_condensed"}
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
    """Resolve explicit selection (including legacy aliases) or safe fallback.

    An invalid explicit request falls back; it never silently becomes Auto.
    Profile arguments are accepted for compatibility, but cannot select designs.
    auto_template is a legacy explicit-selection argument, not the Auto product.
    """
    requested = explicit_template if explicit_template is not None else auto_template
    if requested is not None:
        key = requested.value if isinstance(requested, CaptionStylePresetName) else requested
        spec = TEMPLATE_CATALOG.get(TEMPLATE_ALIASES.get(key, key))
        if spec is not None:
            return TemplateSelection(spec.template_id, spec.preset.name, spec.version,
                                     ("selection:explicit" if explicit_template is not None else "selection:auto",),
                                     source="manual" if explicit_template is not None else "automatic")
        return TemplateSelection(FALLBACK_TEMPLATE_ID, CaptionStylePresetName.NORMAL_SUBTITLE,
                                 TEMPLATE_REGISTRY_VERSION, ("fallback:unknown-template",), True, "fallback")
    return TemplateSelection(FALLBACK_TEMPLATE_ID, CaptionStylePresetName.NORMAL_SUBTITLE,
                             TEMPLATE_REGISTRY_VERSION, ("fallback:no-selection",), True, "fallback")
