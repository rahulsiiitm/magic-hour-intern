"""Caption Treatment Director: art-direction intent and per-caption treatment planning.

Owns VideoStyleBible derivation and per-caption treatment planning (emphasis span,
composition, animation, typography). Renamed from CreativeDirector to free that
name for the future high-level DesignSystem / CreativePolicy architecture.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import re
from typing import Any, Sequence

import importlib

from ..._4_layout.caption_composition import CaptionComposition
from magic_hour_subtitles.core.models import ContentCategory, SemanticFontRole, Word, CaptionPlan


def _get_prosody_module():
    return importlib.import_module("magic_hour_subtitles._2_speech.prosody")


class CaptionIntent(str, Enum):
    # Quiet / Informational
    NEUTRAL_INFORMATION = "neutral_information"
    EXPLANATION = "explanation"
    CONCLUSION = "conclusion"

    # Reflective / Narrative / Emotional
    EMOTIONAL_CONFESSION = "emotional_confession"
    REFLECTIVE_THOUGHT = "reflective_thought"
    PERSONAL_MEMORY = "personal_memory"
    CONTRAST = "contrast"
    PUNCHLINE = "punchline"

    # Technical / Product / Commercial
    TECHNICAL_SPEC = "technical_spec"
    NUMERIC_SPEC = "numeric_spec"
    PRODUCT_FEATURE = "product_feature"
    PRODUCT_NAME = "product_name"
    REVEAL = "reveal"

    # High-Energy / Engagement
    WARNING = "warning"
    QUESTION = "question"
    EXCITED_REACTION = "excited_reaction"


class TypographyRole(str, Enum):
    BASE_ONLY = "base_only"
    ACCENT_EMOTIONAL = "accent_emotional"    # Script / human face (e.g. Allura)
    ACCENT_TECHNICAL = "accent_technical"    # Geometric / bold face (e.g. Space Grotesk / Poppins)
    ACCENT_NUMERIC = "accent_numeric"        # Technical spec / readout face (e.g. Rajdhani / Anton)
    ACCENT_IMPACT = "accent_impact"          # Heavy punch face (e.g. Anton / Barlow Condensed)
    ACCENT_EDITORIAL = "accent_editorial"    # Classical serif / editorial (e.g. Instrument Serif)


class ColorRole(str, Enum):
    BASE_WHITE = "base_white"                # Clean #FFFFFF
    WARM_WHITE = "warm_white"                # Soft #FFF9F2 for reflective/intimate
    COOL_WHITE = "cool_white"                # Crisp #F2F7FA for tech/modern
    MUTED_SECONDARY = "muted_secondary"      # Soft grey #D0D4DC for setup clauses
    ACCENT_WARM = "accent_warm"              # Subtle champagne #FFE8D1
    ACCENT_COOL = "accent_cool"              # Subtle ice blue #D6F2FF
    ACCENT_TECH = "accent_tech"              # Cyber/tech highlight #00E5FF
    ACCENT_EMOTIONAL = "accent_emotional"    # Soft rose/warm accent #FFE6EB


class EffectProfileId(str, Enum):
    NONE = "none"
    SOFT_WHITE_GLOW = "soft_white_glow"      # Gentle 45-60 alpha soft diffusion
    WARM_BLOOM = "warm_bloom"                # Warm candle-like gentle glow
    CRISP_TECH_GLOW = "crisp_tech_glow"      # Tight, high-clarity halo
    LIGHT_STROKE = "light_stroke"            # Subtle boundary enhancement
    SOFT_BACKPLATE = "soft_backplate"        # Bounded contrast backplate
    HERO_GLOW = "hero_glow"                  # Focused glow only on hero span
    SUBTLE_SHADOW = "subtle_shadow"          # Quiet standard shadow


class AnimationProfileId(str, Enum):
    CALM_REVEAL = "calm_reveal"              # Smooth standard reveal, soft settle
    EMOTIONAL_LAND = "emotional_land"        # Elongated entrance, gentle settle, soft glow ramp
    TECH_SPEC = "tech_spec"                  # Snappy entrance, tight snap settle, crisp peak
    IMPACT = "impact"                        # Strong bounded active scale, tight settle
    SOFT_EDITORIAL = "soft_editorial"        # Slower reveal, minimal scale expansion


COLOR_ROLE_PALETTES: dict[ColorRole, dict[str, str]] = {
    ColorRole.BASE_WHITE: {"text": "#FFFFFF", "highlight": "#FFFFFF", "glow": "#FFFFFF"},
    ColorRole.WARM_WHITE: {"text": "#FFFDF9", "highlight": "#FFF7EB", "glow": "#FFEED6"},
    ColorRole.COOL_WHITE: {"text": "#F5F9FD", "highlight": "#EBF4FA", "glow": "#DDF0FC"},
    ColorRole.MUTED_SECONDARY: {"text": "#E2E5EB", "highlight": "#FFFFFF", "glow": "#FFFFFF"},
    ColorRole.ACCENT_WARM: {"text": "#FFFDF9", "highlight": "#FFE6C7", "glow": "#FFD59E"},
    ColorRole.ACCENT_COOL: {"text": "#F5F9FD", "highlight": "#CFEEFF", "glow": "#A8E1FF"},
    ColorRole.ACCENT_TECH: {"text": "#FFFFFF", "highlight": "#4DF4FF", "glow": "#00E5FF"},
    ColorRole.ACCENT_EMOTIONAL: {"text": "#FFFDF9", "highlight": "#FFDFE6", "glow": "#FFBAC7"},
}


@dataclass(frozen=True)
class CaptionTreatmentPlan:
    """Production-safe art direction decision for a single caption segment."""

    intent: CaptionIntent
    emphasis_span: tuple[int, ...] | None
    emphasis_role: SemanticFontRole
    composition: CaptionComposition
    typography_role: TypographyRole
    effect_profile: EffectProfileId
    animation_profile: AnimationProfileId
    color_role: ColorRole
    intensity: float = 1.0
    confidence: float = 1.0
    motion_factors: Any | None = None


@dataclass(frozen=True)
class VideoStyleBible:
    """Immutable design identity for an entire video."""

    category: ContentCategory
    primary_font_pairing: str
    secondary_accent_font: str | None
    numeric_font: str | None
    impact_font: str | None
    base_palette: str
    glow_family: str
    default_motion_family: str
    allowed_compositions: tuple[CaptionComposition, ...]
    maximum_intensity: float = 1.0
    decorative_density: float = 0.35


# --- Semantic lexicons and contextual detection ---

TECHNICAL_SPEC_TOKENS = frozenset({
    "rtx", "gpu", "cpu", "oled", "intel", "amd", "ryzen", "geforce", "processor",
    "ram", "ssd", "display", "hz", "hertz", "refresh", "ports", "duo", "zephyrus",
    "laptop", "ghz", "mhz", "watt", "watts", "terabyte", "gigabyte", "specs", "spec",
})

EMOTIONAL_TOKENS = frozenset({
    "memory", "feeling", "brothers", "brother", "dad", "mum", "mom", "father", "mother",
    "family", "kids", "parents", "parent", "dream", "childhood", "home", "grief", "love", "loved",
    "anxiety", "vulnerable", "afraid", "scared", "miss", "heart", "tear", "tears",
    "proud", "solid", "grateful", "amazing", "blessed",
    "comedian", "photographer", "foundation", "house", "job", "bed", "work", "existed",
})

PRODUCT_FEATURE_TOKENS = frozenset({
    "keyboard", "screen", "trackpad", "hinge", "chassis", "battery", "cooling",
    "camera", "speakers", "audio", "mic", "microphone", "unboxing", "review",
})

CONTRAST_TOKENS = frozenset({
    "however", "but", "although", "instead", "whereas", "rather", "differently",
})


def _extract_numeric_spec(caption_text: str) -> tuple[int | None, str | None]:
    """Detect if caption contains a genuine specification quantity/unit."""
    text_lower = caption_text.lower()
    # Patterns like "16 inch", "120 hertz", "5090", "386h", "4k", "144hz"
    spec_patterns = [
        r"\b(\d{3,4})\s*(gpu|cpu|h|k)?\b",             # 5090, 386h, 4090, 1080
        r"\b(\d{1,4})\s*(inch|inches|\"|hz|hertz|fps|w|watt|watts|gb|tb|mb)\b", # 16 inch, 120 hertz
    ]
    tokens = text_lower.split()
    for pat in spec_patterns:
        m = re.search(pat, text_lower)
        if m:
            matched_word = m.group(0).strip()
            # find index in tokens
            for i, t in enumerate(tokens):
                clean_t = re.sub(r"[^\w]", "", t)
                clean_m = re.sub(r"[^\w]", "", m.group(1))
                if clean_m and clean_m in clean_t:
                    return i, matched_word
    return None, None


class CaptionTreatmentDirector:
    """Production Creative Director coordinating video style bible and caption treatments."""

    def __init__(self, *, use_local_model: bool = True):
        self._use_local_model = use_local_model
        self._embedding_model = None
        self._tokenizer = None
        self._model_checked = False

    def _init_local_model(self):
        if self._model_checked:
            return
        self._model_checked = True
        if not self._use_local_model:
            return
        try:
            from transformers import AutoTokenizer, AutoModel
            self._tokenizer = AutoTokenizer.from_pretrained(
                "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True
            )
            self._embedding_model = AutoModel.from_pretrained(
                "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True
            )
            self._embedding_model.eval()
        except Exception:
            self._tokenizer = None
            self._embedding_model = None

    def plan_video(
        self,
        words: list[Word],
        category: ContentCategory,
        *,
        visual_density: str = "medium",
        visual_character: str = "neutral",
    ) -> VideoStyleBible:
        """Derive an immutable VideoStyleBible for the video."""
        if category in (ContentCategory.PODCAST_INTERVIEW, ContentCategory.TALKING_HEAD):
            # Intimate conversation / podcast
            return VideoStyleBible(
                category=category,
                primary_font_pairing="podcast_emotional",  # Montserrat Bold + Allura Regular
                secondary_accent_font="instrument_serif_italic",
                numeric_font=None,
                impact_font="barlow_condensed_bold",
                base_palette="warm_neutral",
                glow_family="warm_white",
                default_motion_family="calm_editorial",
                allowed_compositions=(
                    CaptionComposition.INLINE,
                    CaptionComposition.TWO_LINE_BALANCED,
                    CaptionComposition.HERO_SECOND_LINE,
                ),
                maximum_intensity=1.15,
                decorative_density=0.30,
            )
        elif category in (ContentCategory.PRODUCT_TECH, ContentCategory.GAMING_STREAM):
            # Technical showcase / specification
            return VideoStyleBible(
                category=category,
                primary_font_pairing="tech_specification",  # Space Grotesk Bold + Poppins ExtraBold
                secondary_accent_font="barlow_condensed_bold",
                numeric_font="rajdhani_bold",             # Distinctive technical spec font
                impact_font="anton_regular",
                base_palette="crisp_tech",
                glow_family="crisp_tech_glow",
                default_motion_family="tech_spec",
                allowed_compositions=(
                    CaptionComposition.INLINE,
                    CaptionComposition.TWO_LINE_BALANCED,
                    CaptionComposition.HERO_SECOND_LINE,
                ),
                maximum_intensity=1.20,
                decorative_density=0.45,
            )
        else:
            # Clean default
            return VideoStyleBible(
                category=category,
                primary_font_pairing="clean_information",
                secondary_accent_font=None,
                numeric_font=None,
                impact_font="anton_regular",
                base_palette="clean_white",
                glow_family="soft_white",
                default_motion_family="calm_reveal",
                allowed_compositions=(CaptionComposition.INLINE, CaptionComposition.TWO_LINE_BALANCED),
                maximum_intensity=1.0,
                decorative_density=0.25,
            )

    def plan_captions(
        self,
        plans: list[CaptionPlan],
        bible: VideoStyleBible,
        prosody_profiles: list[Any] | None = None,
        word_prominence: Sequence[Sequence[Any]] | None = None,
    ) -> list[CaptionTreatmentPlan]:
        """Generate structured CaptionTreatmentPlan for each caption with contextual awareness and pacing."""
        M = len(plans)
        if M == 0:
            return []

        treatments: list[CaptionTreatmentPlan] = []
        is_podcast = bible.category in (ContentCategory.PODCAST_INTERVIEW, ContentCategory.TALKING_HEAD)
        is_tech = bible.category in (ContentCategory.PRODUCT_TECH, ContentCategory.GAMING_STREAM)

        # First pass: contextual analysis per caption window
        raw_candidates = []
        for i in range(M):
            curr_text = " ".join(w.text for w in plans[i].caption.words)
            prev_text = " ".join(w.text for w in plans[i - 1].caption.words) if i > 0 else ""
            next_text = " ".join(w.text for w in plans[i + 1].caption.words) if i + 1 < M else ""

            intent, span, role = self._classify_moment_intent(
                curr_text, prev_text, next_text, plans[i], bible
            )
            if word_prominence and i < len(word_prominence):
                prominent = next(
                    (item for item in word_prominence[i] if item.selected),
                    None,
                )
                if prominent is not None and prominent.semantic_score >= 0.70:
                    span = (prominent.word_index,)
                    role = prominent.role
                    if intent is CaptionIntent.NEUTRAL_INFORMATION:
                        intent = CaptionIntent.EXPLANATION
            raw_candidates.append((intent, span, role))

        # Second pass: pacing budget enforcement
        # For podcast: target ~50-65% quiet/neutral, 20-30% mild, 10-20% strong
        # For tech: target ~35-50% quiet/neutral, 30-40% tech, 15-25% strong specs
        treated_count = sum(1 for (intent, span, _) in raw_candidates if intent != CaptionIntent.NEUTRAL_INFORMATION and span is not None)
        max_allowed_treated = math.ceil(M * (0.70 if is_podcast else 0.65))

        # If too many highlights, downgrade low-confidence candidates to preserve contrast
        if treated_count > max_allowed_treated:
            # Demote short filler or borderline items
            downgraded = 0
            for idx in range(len(raw_candidates)):
                intent, span, role = raw_candidates[idx]
                if intent != CaptionIntent.NEUTRAL_INFORMATION and span is not None:
                    if intent not in (CaptionIntent.EMOTIONAL_CONFESSION, CaptionIntent.NUMERIC_SPEC,
                                      CaptionIntent.TECHNICAL_SPEC):
                        raw_candidates[idx] = (CaptionIntent.NEUTRAL_INFORMATION, None, SemanticFontRole.BASE)
                        downgraded += 1
                        if treated_count - downgraded <= max_allowed_treated:
                            break

        # Third pass: resolve design primitives and integrate prosody factors
        for i in range(M):
            intent, span, role = raw_candidates[i]
            plan = plans[i]

            # Acoustic prosody modulation if available
            motion_factors = None
            intensity = 1.0
            if prosody_profiles and i < len(prosody_profiles):
                motion_factors = _get_prosody_module().compute_motion_factors(prosody_profiles[i], has_hero=(span is not None))
                intensity = motion_factors.hero_scale

            treatment = self._resolve_treatment_primitives(
                intent, span, role, plan, bible, motion_factors, intensity
            )
            treatments.append(treatment)

        return treatments

    def _classify_moment_intent(
        self,
        curr_text: str,
        prev_text: str,
        next_text: str,
        plan: CaptionPlan,
        bible: VideoStyleBible,
    ) -> tuple[CaptionIntent, tuple[int, ...] | None, SemanticFontRole]:
        """Contextually evaluate intent, emphasis span, and semantic role."""
        words = plan.caption.words
        tokens = [re.sub(r"[^\w]", "", w.text.lower()) for w in words]
        curr_lower = curr_text.lower()
        is_tech = bible.category in (ContentCategory.PRODUCT_TECH, ContentCategory.GAMING_STREAM)
        is_podcast = bible.category in (ContentCategory.PODCAST_INTERVIEW, ContentCategory.TALKING_HEAD)

        # 1. Technical / Numeric Spec detection
        if is_tech:
            spec_idx, spec_type = _extract_numeric_spec(curr_text)
            if spec_idx is not None and spec_idx < len(words):
                return CaptionIntent.NUMERIC_SPEC, (spec_idx,), SemanticFontRole.NUMERIC

            # Check for core product/technical entities
            tech_matches = [i for i, t in enumerate(tokens) if t in TECHNICAL_SPEC_TOKENS]
            if tech_matches:
                # Pick the most specific tech entity
                best_i = tech_matches[0]
                for i in tech_matches:
                    if tokens[i] in {"zephyrus", "5090", "rtx", "intel", "processor", "oled"}:
                        best_i = i
                        break
                return CaptionIntent.TECHNICAL_SPEC, (best_i,), SemanticFontRole.TECHNICAL

            feature_matches = [i for i, t in enumerate(tokens) if t in PRODUCT_FEATURE_TOKENS]
            if feature_matches:
                return CaptionIntent.PRODUCT_FEATURE, (feature_matches[0],), SemanticFontRole.TECHNICAL

        # 2. Emotional / Reflective / Memory detection
        if is_podcast or not is_tech:
            stemmed = []
            for t in tokens:
                s = t
                if s.endswith("s") and len(s) > 3 and s[:-1] in EMOTIONAL_TOKENS:
                    s = s[:-1]
                stemmed.append(s)

            emotional_matches = [i for i, t in enumerate(stemmed) if t in EMOTIONAL_TOKENS]
            if emotional_matches:
                # Distinguish deep emotional words (family, feeling, dad, memory, dream, comedian, photographer, etc.)
                best_i = emotional_matches[0]
                for i in emotional_matches:
                    if stemmed[i] in {
                        "memory", "feeling", "family", "dad", "mum", "dream", "brothers", "kids",
                        "parents", "comedian", "photographer", "foundation", "house", "home",
                        "amazing", "solid", "work", "job", "bed", "existed"
                    }:
                        best_i = i
                        break
                word_str = stemmed[best_i]
                if word_str in {"feeling", "vulnerable", "grief", "anxiety", "love", "dad", "comedian", "photographer", "foundation"}:
                    return CaptionIntent.EMOTIONAL_CONFESSION, (best_i,), SemanticFontRole.EMOTIONAL
                elif word_str in {"memory", "childhood", "home", "family", "mum", "parents", "brothers", "kids", "house", "bed", "job", "work", "existed", "solid", "amazing", "dream"}:
                    return CaptionIntent.PERSONAL_MEMORY, (best_i,), SemanticFontRole.EMOTIONAL
                else:
                    return CaptionIntent.REFLECTIVE_THOUGHT, (best_i,), SemanticFontRole.EMOTIONAL

            if any(t in CONTRAST_TOKENS for t in tokens):
                return CaptionIntent.CONTRAST, None, SemanticFontRole.BASE

        # 3. Question / Exclamation
        if curr_text.endswith("?"):
            return CaptionIntent.QUESTION, None, SemanticFontRole.BASE
        if curr_text.endswith("!"):
            return CaptionIntent.EXCITED_REACTION, None, SemanticFontRole.IMPACT

        # 4. Default: Quiet informational baseline
        return CaptionIntent.NEUTRAL_INFORMATION, None, SemanticFontRole.BASE

    def _resolve_treatment_primitives(
        self,
        intent: CaptionIntent,
        span: tuple[int, ...] | None,
        role: SemanticFontRole,
        plan: CaptionPlan,
        bible: VideoStyleBible,
        prosody_factors: Any | None,
        intensity: float,
    ) -> CaptionTreatmentPlan:
        """Map abstract art-direction intent to validated design tokens."""
        is_podcast = bible.category in (ContentCategory.PODCAST_INTERVIEW, ContentCategory.TALKING_HEAD)
        words = plan.caption.words
        word_count = len(words)

        if intent == CaptionIntent.NEUTRAL_INFORMATION or span is None:
            return CaptionTreatmentPlan(
                intent=CaptionIntent.NEUTRAL_INFORMATION,
                emphasis_span=None,
                emphasis_role=SemanticFontRole.BASE,
                composition=CaptionComposition.INLINE,
                typography_role=TypographyRole.BASE_ONLY,
                effect_profile=EffectProfileId.SUBTLE_SHADOW,
                animation_profile=AnimationProfileId.CALM_REVEAL,
                color_role=ColorRole.BASE_WHITE,
                intensity=1.0,
                confidence=0.95,
                motion_factors=prosody_factors,
            )

        # Reflective & Emotional Intents
        if intent in (CaptionIntent.EMOTIONAL_CONFESSION, CaptionIntent.PERSONAL_MEMORY, CaptionIntent.REFLECTIVE_THOUGHT):
            composition = (
                CaptionComposition.HERO_SECOND_LINE
                if word_count >= 4 and span[0] >= word_count // 2
                else CaptionComposition.TWO_LINE_BALANCED if word_count >= 5
                else CaptionComposition.INLINE
            )
            return CaptionTreatmentPlan(
                intent=intent,
                emphasis_span=span,
                emphasis_role=SemanticFontRole.EMOTIONAL,
                composition=composition,
                typography_role=TypographyRole.ACCENT_EMOTIONAL,
                effect_profile=EffectProfileId.WARM_BLOOM if intent == CaptionIntent.EMOTIONAL_CONFESSION else EffectProfileId.SOFT_WHITE_GLOW,
                animation_profile=AnimationProfileId.EMOTIONAL_LAND,
                color_role=ColorRole.WARM_WHITE,
                intensity=intensity * (1.10 if intent == CaptionIntent.EMOTIONAL_CONFESSION else 1.05),
                confidence=0.90,
                motion_factors=prosody_factors,
            )

        # Technical Specifications & Numbers
        if intent == CaptionIntent.NUMERIC_SPEC:
            composition = (
                CaptionComposition.HERO_SECOND_LINE
                if word_count >= 3 and span[0] >= 1
                else CaptionComposition.INLINE
            )
            return CaptionTreatmentPlan(
                intent=intent,
                emphasis_span=span,
                emphasis_role=SemanticFontRole.NUMERIC,
                composition=composition,
                typography_role=TypographyRole.ACCENT_NUMERIC,
                effect_profile=EffectProfileId.CRISP_TECH_GLOW,
                animation_profile=AnimationProfileId.TECH_SPEC,
                color_role=ColorRole.ACCENT_TECH if not is_podcast else ColorRole.BASE_WHITE,
                intensity=intensity * 1.12,
                confidence=0.95,
                motion_factors=prosody_factors,
            )

        if intent in (CaptionIntent.TECHNICAL_SPEC, CaptionIntent.PRODUCT_FEATURE, CaptionIntent.PRODUCT_NAME):
            composition = (
                CaptionComposition.TWO_LINE_BALANCED
                if word_count >= 4
                else CaptionComposition.INLINE
            )
            return CaptionTreatmentPlan(
                intent=intent,
                emphasis_span=span,
                emphasis_role=SemanticFontRole.TECHNICAL,
                composition=composition,
                typography_role=TypographyRole.ACCENT_TECHNICAL,
                effect_profile=EffectProfileId.CRISP_TECH_GLOW,
                animation_profile=AnimationProfileId.TECH_SPEC,
                color_role=ColorRole.COOL_WHITE,
                intensity=intensity * 1.08,
                confidence=0.90,
                motion_factors=prosody_factors,
            )

        # High Energy / Impact
        if intent in (CaptionIntent.EXCITED_REACTION, CaptionIntent.PUNCHLINE):
            return CaptionTreatmentPlan(
                intent=intent,
                emphasis_span=span,
                emphasis_role=SemanticFontRole.IMPACT,
                composition=CaptionComposition.INLINE,
                typography_role=TypographyRole.ACCENT_IMPACT,
                effect_profile=EffectProfileId.HERO_GLOW,
                animation_profile=AnimationProfileId.IMPACT,
                color_role=ColorRole.ACCENT_WARM,
                intensity=intensity * 1.15,
                confidence=0.88,
                motion_factors=prosody_factors,
            )

        # Fallback quiet treatment
        return CaptionTreatmentPlan(
            intent=intent,
            emphasis_span=span,
            emphasis_role=role,
            composition=CaptionComposition.INLINE,
            typography_role=TypographyRole.BASE_ONLY,
            effect_profile=EffectProfileId.SOFT_WHITE_GLOW,
            animation_profile=AnimationProfileId.CALM_REVEAL,
            color_role=ColorRole.BASE_WHITE,
            intensity=1.0,
            confidence=0.80,
            motion_factors=prosody_factors,
        )
