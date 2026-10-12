"""Bounded caption palettes selected from content-profile evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from ..._1_understanding.content_profile import ContentStyleProfile, ProfileTone
from ..semantics.creative_profile import VisualCharacter
from src.core.models import StyleConfig


PALETTE_REGISTRY_VERSION = 1


class PaletteId(str, Enum):
    HANDWRITTEN_LIME = "handwritten-neutral-lime"
    INLINE_MINT = "inline-neutral-mint"
    MICRO_MONO = "microtype-monochrome"
    MICRO_MONO_DARK = "microtype-monochrome-dark"
    NEUTRAL = "neutral-white"
    WARM = "warm-editorial"
    HUMAN = "human-rose"
    TECHNICAL = "technical-blue"
    ENERGY = "energy-amber"
    DRAMATIC = "dramatic-gold"
    MOTORSPORT_RED = "motorsport-red"
    PASTOR_YELLOW = "pastor-yellow"


@dataclass(frozen=True)
class PaletteSelection:
    palette_id: PaletteId
    primary: str
    accent: str
    glow_rgb: tuple[int, int, int]
    reason_codes: tuple[str, ...]
    version: int = PALETTE_REGISTRY_VERSION


_PALETTES = {
    PaletteId.HANDWRITTEN_LIME: ("#FFFFFF", "#ADFF00", (173, 255, 0)),
    PaletteId.INLINE_MINT: ("#AEB4B2", "#77EAC4", (119, 234, 196)),
    PaletteId.MICRO_MONO: ("#D8D8D8", "#D8D8D8", (216, 216, 216)),
    PaletteId.MICRO_MONO_DARK: ("#252525", "#252525", (37, 37, 37)),
    PaletteId.NEUTRAL: ("#FFFFFF", "#E7ECF2", (231, 236, 242)),
    PaletteId.WARM: ("#FFFDF8", "#F2DFC2", (242, 223, 194)),
    PaletteId.HUMAN: ("#FFFDF9", "#F2C6B8", (242, 198, 184)),
    PaletteId.TECHNICAL: ("#FFFFFF", "#9BD8FF", (155, 216, 255)),
    PaletteId.ENERGY: ("#FFFFFF", "#FFCA5C", (255, 202, 92)),
    PaletteId.DRAMATIC: ("#FFFDF7", "#F4D6A0", (244, 214, 160)),
    PaletteId.MOTORSPORT_RED: ("#FFFFFF", "#FD060A", (253, 6, 10)),
    # Pastor: near-white soft yellow support under a saturated yellow headline.
    PaletteId.PASTOR_YELLOW: ("#FBF4D2", "#F2E14C", (242, 225, 76)),
}


def resolve_palette(palette_id: PaletteId) -> PaletteSelection:
    """Explicit palette lookup; does not change automatic profile routing."""
    palette_id = PaletteId(palette_id)
    primary, accent, glow_rgb = _PALETTES[palette_id]
    return PaletteSelection(palette_id, primary, accent, glow_rgb, ("explicit-selection",))


def resolve_profile_palette(profile: ContentStyleProfile) -> PaletteSelection:
    """Choose an inspectable palette; no arbitrary model-produced hex values."""
    if profile.tone in {ProfileTone.VULNERABLE, ProfileTone.REFLECTIVE}:
        palette_id = PaletteId.HUMAN
    elif profile.tone is ProfileTone.TECHNICAL:
        palette_id = PaletteId.TECHNICAL
    elif profile.tone is ProfileTone.PLAYFUL:
        palette_id = PaletteId.ENERGY
    elif profile.tone is ProfileTone.DRAMATIC:
        palette_id = PaletteId.DRAMATIC
    elif profile.visual_character in {VisualCharacter.DARK, VisualCharacter.SOFT}:
        palette_id = PaletteId.WARM
    else:
        palette_id = PaletteId.NEUTRAL

    primary, accent, glow_rgb = _PALETTES[palette_id]
    return PaletteSelection(
        palette_id=palette_id,
        primary=primary,
        accent=accent,
        glow_rgb=glow_rgb,
        reason_codes=(
            f"tone:{profile.tone.value}",
            f"visual:{profile.visual_character.value}",
        ),
    )


def apply_profile_palette(style: StyleConfig, palette: PaletteSelection) -> StyleConfig:
    return replace(
        style,
        font_color=palette.primary,
        highlight_color=palette.accent,
        white_glow_color=palette.glow_rgb,
    )


@dataclass(frozen=True)
class CanonicalPaletteDefinition:
    palette_id: PaletteId
    name: str
    primary: str
    accent: str
    secondary: str
    muted: str
    glow_rgb: tuple[int, int, int]
    warmth: str  # "cool" | "neutral" | "warm"
    saturation_tier: str  # "muted" | "moderate" | "vibrant"
    appropriate_categories: tuple[str, ...]
    appropriate_tones: tuple[str, ...]
    description: str


CANONICAL_PALETTES: dict[PaletteId, CanonicalPaletteDefinition] = {
    PaletteId.TECHNICAL: CanonicalPaletteDefinition(
        palette_id=PaletteId.TECHNICAL,
        name="Technical Cyan",
        primary="#FFFFFF",
        accent="#38BDF8",  # Electric sky cyan - crisp, high tech, clear contrast
        secondary="#BAE6FD",
        muted="#94A3B8",
        glow_rgb=(56, 189, 248),
        warmth="cool",
        saturation_tier="moderate",
        appropriate_categories=("product-tech", "technology", "tutorial", "educational", "tech"),
        appropriate_tones=("technical", "analytical", "direct"),
        description="Clean high-contrast electric cyan for tech, engineering, and product showcases.",
    ),
    PaletteId.DRAMATIC: CanonicalPaletteDefinition(
        palette_id=PaletteId.DRAMATIC,
        name="Dramatic Gold",
        primary="#FFFDF7",
        accent="#F59E0B",  # Deep cinematic amber gold
        secondary="#FDE68A",
        muted="#A8A29E",
        glow_rgb=(245, 158, 11),
        warmth="warm",
        saturation_tier="moderate",
        appropriate_categories=("cinematic-story", "storytelling", "documentary", "film", "story"),
        appropriate_tones=("dramatic", "solemn", "serious", "epic"),
        description="Rich cinematic warm gold for narrative storytelling and emotional gravity.",
    ),
    PaletteId.ENERGY: CanonicalPaletteDefinition(
        palette_id=PaletteId.ENERGY,
        name="Energy Amber",
        primary="#FFFFFF",
        accent="#FBBF24",  # Punchy warm amber gold
        secondary="#FDE047",
        muted="#9CA3AF",
        glow_rgb=(251, 191, 36),
        warmth="warm",
        saturation_tier="vibrant",
        appropriate_categories=("talking-head", "motivation", "fitness", "speed", "commentary"),
        appropriate_tones=("playful", "excited", "energetic", "motivational", "confident"),
        description="Energetic high-visibility amber for punchy talking-head and motivational content.",
    ),
    PaletteId.WARM: CanonicalPaletteDefinition(
        palette_id=PaletteId.WARM,
        name="Warm Editorial",
        primary="#FFFFFF",
        accent="#F6D8A8",  # Refined champagne gold - restrained, elegant
        secondary="#FBF0DC",
        muted="#B8AFA6",
        glow_rgb=(246, 216, 168),
        warmth="warm",
        saturation_tier="muted",
        appropriate_categories=("podcast-interview", "interview", "conversational", "editorial", "podcast"),
        appropriate_tones=("conversational", "calm", "reflective"),
        description="Restrained champagne gold tailored for conversational podcast and editorial interviews.",
    ),
    PaletteId.HUMAN: CanonicalPaletteDefinition(
        palette_id=PaletteId.HUMAN,
        name="Human Rose",
        primary="#FFFDF9",
        accent="#F87171",  # Warm terracotta / soft coral rose
        secondary="#FECACA",
        muted="#A8A29E",
        glow_rgb=(248, 113, 113),
        warmth="warm",
        saturation_tier="moderate",
        appropriate_categories=("personal", "confessional", "intimate", "vlog"),
        appropriate_tones=("vulnerable", "reflective", "emotional", "intimate"),
        description="Gentle terracotta rose for personal reflection, emotional openness, and vulnerability.",
    ),
    PaletteId.MOTORSPORT_RED: CanonicalPaletteDefinition(
        palette_id=PaletteId.MOTORSPORT_RED,
        name="Motorsport Red",
        primary="#FFFFFF",
        accent="#EF4444",  # Vivid racing crimson
        secondary="#FCA5A5",
        muted="#9CA3AF",
        glow_rgb=(239, 68, 68),
        warmth="warm",
        saturation_tier="vibrant",
        appropriate_categories=("sports", "racing", "action", "motorsport"),
        appropriate_tones=("high_energy", "competitive", "bold"),
        description="High-velocity racing red for sports, action, and dynamic competitive content.",
    ),
    PaletteId.NEUTRAL: CanonicalPaletteDefinition(
        palette_id=PaletteId.NEUTRAL,
        name="Neutral Silver",
        primary="#FFFFFF",
        accent="#CBD5E1",  # Crisp soft slate silver
        secondary="#F1F5F9",
        muted="#94A3B8",
        glow_rgb=(203, 213, 225),
        warmth="neutral",
        saturation_tier="muted",
        appropriate_categories=("corporate", "finance", "legal", "minimal"),
        appropriate_tones=("objective", "neutral", "formal"),
        description="Restrained monochrome slate accent for austere, legal, or purely typographic emphasis.",
    ),
}


SEMANTIC_COMPATIBILITY_PRIORS: dict[str, dict[PaletteId, float]] = {
    "talking-head": {
        PaletteId.ENERGY: 0.80,         # Punchy warm amber gold
        PaletteId.NEUTRAL: 0.65,        # Clean refined slate silver
        PaletteId.WARM: 0.60,           # Restrained champagne
        PaletteId.DRAMATIC: 0.50,       # Cinematic warm gold
        PaletteId.TECHNICAL: 0.40,      # Modern tech cyan
        PaletteId.HUMAN: 0.35,          # Terracotta rose
        PaletteId.MOTORSPORT_RED: 0.10, # Racing red (incompatible)
    },
    "podcast": {
        PaletteId.WARM: 0.85,           # Restrained champagne gold
        PaletteId.NEUTRAL: 0.70,        # Clean slate silver
        PaletteId.HUMAN: 0.55,          # Personal conversational rose
        PaletteId.DRAMATIC: 0.45,       # Intimate cinematic gold
        PaletteId.TECHNICAL: 0.30,      # Cool electric cyan
        PaletteId.ENERGY: 0.25,         # High-energy punch
        PaletteId.MOTORSPORT_RED: 0.10, # Racing red
    },
    "product-tech": {
        PaletteId.TECHNICAL: 0.80,      # Electric cyan
        PaletteId.NEUTRAL: 0.70,        # Minimal monochrome silver
        PaletteId.ENERGY: 0.55,         # Hardware power amber
        PaletteId.DRAMATIC: 0.50,       # Premium luxury gold
        PaletteId.WARM: 0.35,           # Champagne editorial
        PaletteId.HUMAN: 0.20,          # Coral rose
        PaletteId.MOTORSPORT_RED: 0.20, # Bold crimson
    },
    "cinematic-story": {
        PaletteId.DRAMATIC: 0.85,       # Deep cinematic gold
        PaletteId.WARM: 0.65,           # Narrative champagne
        PaletteId.HUMAN: 0.60,          # Emotional terracotta
        PaletteId.NEUTRAL: 0.50,        # Muted slate
        PaletteId.ENERGY: 0.35,         # High-energy amber
        PaletteId.TECHNICAL: 0.25,      # Electric cyan
        PaletteId.MOTORSPORT_RED: 0.15, # Racing red
    },
}


@dataclass(frozen=True)
class PaletteScoringResult:
    selected_palette: CanonicalPaletteDefinition
    candidate_scores: dict[str, float]
    winning_reasons: tuple[str, ...]
    evidence_confidence: float = 1.0


def score_palette_candidates(
    category: str | None = None,
    profile: ContentStyleProfile | None = None,
    chroma: Any | None = None,
    is_script_emphasis: bool = False,
) -> PaletteScoringResult:
    """Deterministically score canonical palette candidates against semantic and visual evidence.

    Calibrated Formula: score = 0.35 * semantic_fit + 0.50 * chromatic_fit + 0.15 * readability_prior
    Uses graded semantic suitability matrix and continuous chromatic harmony.
    """
    cat_str = (category or "").lower()
    tone_str = (profile.tone.value if profile and hasattr(profile.tone, "value") else "").lower()

    scores: dict[str, float] = {}
    reasons: dict[str, list[str]] = {p.value: [] for p in PaletteId}

    for pid, cpal in CANONICAL_PALETTES.items():
        score = 0.0

        # 1. Semantic Prior (Weight: 0.35)
        # Look up graded suitability
        semantic_prior = 0.40
        matched_genre = None
        for g_key, p_map in SEMANTIC_COMPATIBILITY_PRIORS.items():
            if g_key in cat_str:
                semantic_prior = p_map.get(pid, 0.35)
                matched_genre = g_key
                break
        if matched_genre:
            reasons[pid.value].append(f"genre_suitability:{matched_genre}={semantic_prior:.2f}")

        # Minor tone bonus
        if tone_str and any(t in tone_str for t in cpal.appropriate_tones):
            semantic_prior = min(1.0, semantic_prior + 0.10)
            reasons[pid.value].append(f"tone_bonus:{tone_str}")

        score += semantic_prior * 0.35

        # 2. Chromatic Fit (Weight: 0.50)
        chromatic_score = 0.35
        if chroma is not None:
            # Continuous warmth harmony (-1.0 to +1.0)
            target_w = 0.8 if cpal.warmth == "warm" else (-0.8 if cpal.warmth == "cool" else 0.0)
            cur_w = getattr(chroma, "warm_cool_score", 0.0)
            warmth_diff = abs(cur_w - target_w)
            warmth_harmony = max(0.0, 1.0 - (warmth_diff / 1.6))

            # Continuous saturation harmony (0.0 to 1.0)
            target_s = 0.75 if cpal.saturation_tier == "vibrant" else (0.25 if cpal.saturation_tier == "muted" else 0.50)
            cur_s = getattr(chroma, "mean_saturation", 0.5)
            sat_diff = abs(cur_s - target_s)
            sat_harmony = max(0.0, 1.0 - (sat_diff / 0.8))

            conf = getattr(chroma, "confidence", 1.0)
            chromatic_score = (0.60 * warmth_harmony + 0.40 * sat_harmony) * (0.60 + 0.40 * conf)
            reasons[pid.value].append(f"chroma_harmony:w={warmth_harmony:.2f},s={sat_harmony:.2f}")

        score += min(1.0, chromatic_score) * 0.50

        # 3. Readability Prior (Weight: 0.15)
        readability_score = 0.85
        score += readability_score * 0.15

        # 4. Editorial / Script Restraint Rule (Section 15)
        if is_script_emphasis or "podcast" in cat_str:
            if pid == PaletteId.WARM:
                score += 0.15
                reasons[pid.value].append("script_restraint_champagne_boost")
            elif pid in (PaletteId.MOTORSPORT_RED, PaletteId.ENERGY):
                score -= 0.25

        scores[pid.value] = round(score, 4)

    # Sort descending
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    winner_id_str, top_score = sorted_items[0]
    winner_pid = PaletteId(winner_id_str)
    winner_palette = CANONICAL_PALETTES[winner_pid]

    winning_reasons = tuple(reasons[winner_id_str]) if reasons[winner_id_str] else ("default_fallback",)
    evidence_conf = getattr(chroma, "confidence", 1.0) if chroma is not None else 0.5

    return PaletteScoringResult(
        selected_palette=winner_palette,
        candidate_scores=scores,
        winning_reasons=winning_reasons,
        evidence_confidence=evidence_conf,
    )
