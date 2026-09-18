"""Authored grammar and immutable, explicitly resolved execution contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
from math import isfinite

from ..palette.palette_registry import PaletteId, PaletteSelection
from ..typography.typography import FONT_REGISTRY


class VisualRole(str, Enum):
    SUPPORT = "support"
    BODY = "body"
    KEY = "key"
    HERO = "hero"
    MEGA = "mega"


class CompositionIntent(str, Enum):
    SINGLE_HERO = "single_hero"
    COMPACT_PHRASE = "compact_phrase"
    INLINE_ACCENT = "inline_accent"
    SUPPORT_HERO_STACK = "support_hero_stack"
    HERO_SANDWICH = "hero_sandwich"
    VERTICAL_BUILD = "vertical_build"
    ASYMMETRIC_STACK = "asymmetric_stack"


class PresentationMode(str, Enum):
    LIVE_OVERLAY = "live_overlay"
    TYPOGRAPHIC_INTERSTITIAL = "typographic_interstitial"


class EvaluationRegion(str, Enum):
    UPPER_LEFT = "upper-left"
    UPPER_RIGHT = "upper-right"
    MID_LEFT = "mid-left"
    MID_RIGHT = "mid-right"
    CENTER = "center"
    CENTER_OVER_SUBJECT = "center-over-subject"


@dataclass(frozen=True)
class TypographyGrammar:
    body_font: str
    hero_font: str
    family_class: str = "heavy_geometric_grotesk"
    case: str = "uppercase"
    body_weight: int = 800
    hero_weight: int = 900
    scales: tuple[float, ...] = (.60, 1., 1.20, 1.50, 2.)
    max_visible_words: int = 5

    def __post_init__(self):
        for key, weight in ((self.body_font, self.body_weight), (self.hero_font, self.hero_weight)):
            if key not in FONT_REGISTRY or not FONT_REGISTRY[key].path.is_file():
                raise ValueError(f"DesignSystem font is not bundled: {key}")
            if FONT_REGISTRY[key].weight != weight:
                raise ValueError(f"Font weight does not match bundled face: {key}")
        if self.case != "uppercase" or not 1 <= self.max_visible_words <= 5:
            raise ValueError("Unsupported case or visible word budget")
        if (not isinstance(self.scales, tuple) or len(self.scales) != len(VisualRole)
                or any(not isfinite(x) or x <= 0 for x in self.scales)
                or tuple(sorted(self.scales)) != self.scales):
            raise ValueError("Visual scales must be five ordered, positive finite values")

    def scale(self, role: VisualRole) -> float:
        return self.scales[list(VisualRole).index(role)]


@dataclass(frozen=True)
class CadenceGrammar:
    min_state_ms: int = 220
    preferred_state_ms: tuple[int, int] = (300, 600)
    completed_phrase_hold_ms: tuple[int, int] = (500, 1000)
    pause_reset_ms: int = 300
    semantic_beat_reset: bool = True
    reset_on_scene_cut: bool = False
    preserve_phrase_across_cut: bool = True

    def __post_init__(self):
        for bounds in (self.preferred_state_ms, self.completed_phrase_hold_ms):
            if not isinstance(bounds, tuple) or len(bounds) != 2 or not 0 < bounds[0] <= bounds[1]:
                raise ValueError("Cadence bounds must be ordered positive pairs")
        if not 0 < self.min_state_ms <= self.preferred_state_ms[0] or self.pause_reset_ms <= 0:
            raise ValueError("Invalid state duration or pause threshold")
        if self.reset_on_scene_cut or not self.preserve_phrase_across_cut:
            raise ValueError("This milestone preserves speech across cuts")


@dataclass(frozen=True)
class DesignVariant:
    id: str
    palette_id: PaletteId

    def __post_init__(self):
        if not self.id or self.id != self.id.lower() or not self.id.replace('_', '').isalnum():
            raise ValueError("Variant ID must be a lowercase identifier")
        if not isinstance(self.palette_id, PaletteId):
            raise ValueError("Variant must reference a registered palette")


@dataclass(frozen=True)
class DesignSystem:
    id: str
    family: str
    variants: tuple[DesignVariant, ...]
    typography: TypographyGrammar
    cadence: CadenceGrammar = CadenceGrammar()
    energy: str = "high"
    motion_intensity: str = "low"
    semantic_intensity: str = "high"
    eligible_genres: tuple[str, ...] = (
        "cinematic_story", "sports", "entertainment", "trailer", "documentary", "product_story")
    eligible_pace: tuple[str, ...] = ("medium", "fast")
    preferred_formats: tuple[str, ...] = ("landscape", "cinematic_wide")
    compositions: tuple[CompositionIntent, ...] = tuple(CompositionIntent)
    allowed_placements: tuple[EvaluationRegion, ...] = tuple(EvaluationRegion)
    phrase_based: bool = True
    allow_scale_hero: bool = True
    allow_color_hero: bool = True
    color_and_scale_independent: bool = True
    max_mega_words: int = 1
    de_emphasize_function_words: bool = True
    function_word_role: VisualRole = VisualRole.SUPPORT
    placement_strategy: str = "composition_aware"
    prefer_negative_space: bool = True
    face_overlap_preferred: str = "avoid"
    face_overlap_hard_forbid: bool = False
    motion: tuple[str, str, str] = ("hard_cut", "hard_cut", "hard_cut")
    presentation_modes: tuple[tuple[PresentationMode, str], ...] = (
        (PresentationMode.LIVE_OVERLAY, "supported"),
        (PresentationMode.TYPOGRAPHIC_INTERSTITIAL, "experimental"))
    deterministic: bool = True
    seeded_selection: bool = False

    def __post_init__(self):
        if not self.id or self.id != self.id.lower() or not self.id.replace('_', '').isalnum():
            raise ValueError("DesignSystem ID must be a lowercase identifier")
        for name in ('variants', 'compositions', 'allowed_placements', 'eligible_genres',
                     'eligible_pace', 'preferred_formats', 'motion', 'presentation_modes'):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not value or len(value) != len(set(value)) and name != 'motion':
                raise ValueError(f"{name} must be an immutable nonempty unique tuple")
        if len({v.id for v in self.variants}) != len(self.variants):
            raise ValueError("Duplicate variant IDs")
        if any(not isinstance(x, CompositionIntent) for x in self.compositions):
            raise ValueError("Unknown composition intent")
        if any(not isinstance(x, EvaluationRegion) for x in self.allowed_placements):
            raise ValueError("Unknown evaluation placement")
        if self.motion != ("hard_cut",) * 3 or self.seeded_selection or not self.deterministic:
            raise ValueError("Only deterministic hard-cut grammar is implemented")
        if self.max_mega_words not in (0, 1) or not self.color_and_scale_independent:
            raise ValueError("Invalid independent emphasis grammar")


@dataclass(frozen=True)
class CreativePolicy:
    """One resolved family/variant; selection has no category-routing side effects."""
    design_system: DesignSystem
    variant_id: str
    palette: PaletteSelection
    presentation_mode: PresentationMode = PresentationMode.LIVE_OVERLAY
    evaluation_only: bool = True

    def __post_init__(self):
        variant = next((v for v in self.design_system.variants if v.id == self.variant_id), None)
        if variant is None or variant.palette_id != self.palette.palette_id:
            raise ValueError("Policy variant/palette mismatch")
        if not self.evaluation_only or self.presentation_mode not in dict(self.design_system.presentation_modes):
            raise ValueError("DesignSystem requires an explicit supported evaluation mode")

    @property
    def allowed_placements(self) -> tuple[EvaluationRegion, ...]:
        return self.design_system.allowed_placements

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class WordPresentation:
    word_index: int
    role: VisualRole
    accent: bool = False


@dataclass(frozen=True)
class EditorialBeat:
    """Display-only indices into an untouched CaptionPlan, not a new transcript."""
    caption_index: int
    segment_index: int
    start: float
    end: float
    segment_words: tuple[int, ...]
    visible_words: tuple[int, ...]
    presentation: tuple[WordPresentation, ...]
    composition: CompositionIntent
    reset_reason: str | None
    scene_cut_inside: bool = False
