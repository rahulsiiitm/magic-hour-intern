"""Creative Direction V1: Evaluation-only abstraction for intentional caption editing.

Translates caption semantics, sentence role, content category, and acoustic
signals into bounded creative intent decisions (mode, intensity, span,
composition, reveal, placement) executed by existing deterministic V3 rendering.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
import re
from typing import Any

from ..._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from ...chunking_rules import normalize_chunk_token
from src.core.models import Caption, CaptionPlan, ExpressionType, FontRole, StyleConfig, Tone


class CreativeIntentMode(str, Enum):
    NEUTRAL = "neutral"          # Ordinary explanatory or transitional speech
    EMPHASIS = "emphasis"        # Meaningful noun/action/idea receiving visual focus
    PUNCH = "punch"              # Short reaction, payoff, joke, or strong exclamation
    CINEMATIC = "cinematic"      # Reflective, emotional, or storytelling statement


class VisualIntensity(str, Enum):
    LOW = "low"                  # Quiet, restrained typography; minimal glow; subtle motion
    MEDIUM = "medium"            # Standard MVP emphasis; balanced hero scale; standard glow
    HIGH = "high"                # High impact; elevated hero pop; uppercase or entrance punch


class RevealMode(str, Enum):
    WORD = "word"                          # Existing speech-anchored progressive word reveal
    PHRASE_ACCUMULATE = "phrase_accumulate"# Speech-safe progressive phrase accumulation
    PHRASE_BUILD = PHRASE_ACCUMULATE      # Backward-compatible alias


class PlacementTendency(str, Enum):
    BOTTOM_SAFE = "bottom_safe"  # Standard bottom-center-safe placement
    CENTER_WEIGHTED = "center_weighted"  # Isolated punch or dramatic statement placement


# Semantic phrase pairs/triplets that carry cohesive meaning
COHESIVE_PHRASE_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("dragon", "warrior"),
    ("jade", "palace"),
    ("brand", "new"),
    ("gaming", "laptop"),
    ("social", "anxiety"),
    ("fourteen", "thousand"),
    ("most", "buildings"),
    ("first", "girlfriend"),
    ("closest", "friendships"),
    ("own", "head"),
    ("secret", "ingredient"),
    ("no", "accidents"),
    ("more", "than"),
    ("all", "of"),
    ("each", "of"),
    ("both", "of"),
    ("kind", "of"),
    ("sort", "of"),
    ("a", "little"),
    ("get", "started"),
})

# Words indicating punchy exclamations, reactions, or payoffs
PUNCH_TRIGGER_WORDS: frozenset[str] = frozenset({
    "what", "stop", "boom", "never", "wow", "crazy", "huge", "insane",
    "wait", "whoa", "disaster", "collapse",
})

# Words indicating emotional, reflective, or cinematic themes
CINEMATIC_TRIGGER_WORDS: frozenset[str] = frozenset({
    "memory", "feeling", "brothers", "family", "dream", "fear", "disappears",
    "understood", "friendships", "accident", "accidents", "prophecy", "special",
    "forever", "explain", "alone", "disgrace", "heart", "moment", "alive",
    "quiet", "soul", "mindset", "warrior", "palace",
})


@dataclass(frozen=True)
class CreativeCaptionIntent:
    """Bounded evaluation-only creative intent for a single caption."""

    mode: CreativeIntentMode = CreativeIntentMode.NEUTRAL
    intensity: VisualIntensity = VisualIntensity.LOW
    emphasis_span: tuple[int, ...] = ()
    composition: CaptionComposition = CaptionComposition.INLINE
    reveal_mode: RevealMode = RevealMode.WORD
    placement_tendency: PlacementTendency = PlacementTendency.BOTTOM_SAFE
    typography_preset: str | None = None
    reason: str = "default neutral"
    signals: tuple[str, ...] = ()
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "intensity": self.intensity.value,
            "emphasis_span": list(self.emphasis_span),
            "composition": self.composition.value,
            "reveal_mode": self.reveal_mode.value,
            "placement_tendency": self.placement_tendency.value,
            "typography_preset": self.typography_preset,
            "reason": self.reason,
            "signals": list(self.signals),
            "fallback_used": self.fallback_used,
        }

    def to_composition_policy(
        self,
        base_policy: CaptionCompositionPolicy | None = None,
    ) -> CaptionCompositionPolicy:
        """Translate creative intent into the existing LayoutEngine composition policy."""
        hero_upper = (
            self.mode is CreativeIntentMode.PUNCH
            and self.intensity is VisualIntensity.HIGH
            and len(self.emphasis_span) <= 2
        )
        return CaptionCompositionPolicy(
            composition=self.composition,
            hero_span=self.emphasis_span,
            hero_uppercase=hero_upper,
            line_gap_multiplier=1.0,
            phrase_accumulate=(
                self.reveal_mode in (RevealMode.PHRASE_ACCUMULATE, RevealMode.PHRASE_BUILD)
                and len(self.emphasis_span) >= 2
            ),
        )

    def apply_to_style(self, base_style: StyleConfig) -> StyleConfig:
        """Apply bounded visual intensity to the existing style configuration."""
        from dataclasses import replace

        if self.intensity is VisualIntensity.LOW:
            return replace(
                base_style,
                editorial_scale=min(base_style.editorial_scale, 1.06),
                white_glow_alpha=0,
                white_glow_highlight_alpha=30,
            )
        elif self.intensity is VisualIntensity.MEDIUM:
            return replace(
                base_style,
                editorial_scale=min(max(base_style.editorial_scale, 1.08), 1.12),
                white_glow_alpha=55,
                white_glow_highlight_alpha=75,
            )
        else:  # HIGH
            return replace(
                base_style,
                editorial_scale=min(max(base_style.editorial_scale, 1.15), 1.20),
                white_glow_alpha=80,
                white_glow_highlight_alpha=110,
                caption_enter_enabled=True,
                caption_enter_scale_start=1.10,
                caption_enter_duration_ms=100,
            )


def find_semantic_phrase_span(
    caption: Caption,
    v3_hero_index: int | None,
) -> tuple[int, ...]:
    """Identify contiguous multi-word semantic emphasis spans (at most 3 words).

    Preserves single-word hero as fallback if no cohesive multi-word unit exists.
    """
    if not caption.words or v3_hero_index is None:
        return ()

    M = len(caption.words)
    tokens = [normalize_chunk_token(w.text) for w in caption.words]

    # 1. Check known cohesive phrase pairs containing the hero
    for i in range(M - 1):
        pair = (tokens[i], tokens[i + 1])
        if pair in COHESIVE_PHRASE_PAIRS:
            if v3_hero_index in (i, i + 1):
                # Check for 3-word expansion e.g. "all of my"
                if i + 2 < M and (tokens[i], tokens[i + 1]) == ("all", "of") and tokens[i + 2] in ("my", "our", "the"):
                    return (i, i + 1, i + 2)
                return (i, i + 1)

    # 2. Check compound numeric phrases e.g. "fourteen thousand"
    for i in range(M - 1):
        if (tokens[i].isdigit() or tokens[i] in {"fourteen", "fifteen", "twenty", "hundred"}) and tokens[i + 1] in {"thousand", "million", "billion", "percent"}:
            if v3_hero_index in (i, i + 1):
                return (i, i + 1)

    # 3. Check adjective + hero noun (where preceding word is descriptive and not a stopword)
    if v3_hero_index > 0:
        prev = tokens[v3_hero_index - 1]
        hero = tokens[v3_hero_index]
        if prev in {"brand", "dragon", "jade", "closest", "secret", "own", "little", "big", "real"} and len(hero) >= 3:
            return (v3_hero_index - 1, v3_hero_index)

    # 4. Fallback to authoritative single-word hero
    return (v3_hero_index,)


def resolve_creative_intent(
    plan: CaptionPlan,
    category: str | None = None,
    is_portrait: bool = True,
    *,
    force_fallback: bool = False,
) -> CreativeCaptionIntent:
    """Deterministically select creative intent for a caption plan."""
    if force_fallback or not plan.caption.words:
        return CreativeCaptionIntent(
            mode=CreativeIntentMode.NEUTRAL,
            intensity=VisualIntensity.LOW,
            emphasis_span=(),
            composition=CaptionComposition.INLINE,
            reveal_mode=RevealMode.WORD,
            placement_tendency=PlacementTendency.BOTTOM_SAFE,
            reason="safe fallback triggered",
            fallback_used=True,
        )

    words = plan.caption.words
    word_count = len(words)
    tokens = [normalize_chunk_token(w.text) for w in words]
    raw_text = plan.caption.text.strip()
    signals: list[str] = []

    # Semantic phrase span selection
    span = find_semantic_phrase_span(plan.caption, plan.v3_hero_index)
    if len(span) > 1:
        signals.append(f"multi_word_span({'-'.join(tokens[i] for i in span)})")

    # Signal collection
    has_exclamation = raw_text.endswith("!")
    has_question = raw_text.endswith("?")
    has_punch_token = any(t in PUNCH_TRIGGER_WORDS for t in tokens)
    has_cinematic_token = any(t in CINEMATIC_TRIGGER_WORDS for t in tokens)
    hero_score = plan.hero_score
    tone = plan.tone

    cat_str = (category or "").lower()
    is_cinematic_context = any(c in cat_str for c in ("cinematic", "story", "podcast", "interview"))
    is_punch_context = any(c in cat_str for c in ("gaming", "promo", "tech", "social"))

    # Mode and intensity selection logic
    # CINEMATIC: any line with a cinematic-trigger word and sufficient hero weight;
    # not gated on video category — these signals dominate across contexts.
    cinematic_eligible = (
        (has_cinematic_token or tone == Tone.SERIOUS)
        and hero_score >= 3.0
        and not has_exclamation  # exclamations override to PUNCH
    )
    # PUNCH: short high-arousal payoff lines — explicitly exclude lines that
    # carry reflective or emotional content (cinematic tokens disqualify).
    punch_eligible = (
        word_count <= 4
        and (has_exclamation or has_punch_token or tone in (Tone.EXCITED, Tone.QUESTION))
        and not has_cinematic_token
    )

    if cinematic_eligible:
        # CINEMATIC INTENT
        mode = CreativeIntentMode.CINEMATIC
        intensity = VisualIntensity.HIGH if hero_score >= 4.0 else VisualIntensity.MEDIUM
        # In cinematic storytelling, balanced or hero-second-line gives an intentional editorial landing
        if word_count >= 5 and plan.v3_hero_index is not None and plan.v3_hero_index >= word_count // 2:
            composition = CaptionComposition.HERO_SECOND_LINE
            signals.append("cinematic_hero_landing")
        elif word_count >= 5:
            composition = CaptionComposition.TWO_LINE_BALANCED
            signals.append("cinematic_balanced_flow")
        else:
            composition = CaptionComposition.INLINE
        reveal = RevealMode.PHRASE_ACCUMULATE if len(span) >= 2 else RevealMode.WORD
        placement = PlacementTendency.BOTTOM_SAFE
        reason = "reflective storytelling line with cohesive landing"
        signals.append("cinematic_token_match")

    elif punch_eligible:
        # PUNCH INTENT
        mode = CreativeIntentMode.PUNCH
        intensity = VisualIntensity.HIGH
        # Very short isolated punch lines can use centered placement/composition
        if word_count <= 2:
            composition = CaptionComposition.INLINE
            placement = PlacementTendency.CENTER_WEIGHTED
            signals.append("isolated_punch_center")
        else:
            composition = CaptionComposition.INLINE
            placement = PlacementTendency.BOTTOM_SAFE
        reveal = RevealMode.WORD
        reason = "short high-arousal statement or punchy reaction"
        signals.append("punch_triggers")

    elif plan.v3_hero_index is not None and (
        len(span) > 1
        or hero_score >= 5.0
        or any(e in (ExpressionType.NUMERIC_MAGNITUDE, ExpressionType.CONTRAST_REVEAL, ExpressionType.TONE_TRIGGER) for e in plan.expression_types)
    ):
        # EMPHASIS INTENT
        mode = CreativeIntentMode.EMPHASIS
        intensity = VisualIntensity.MEDIUM
        composition = CaptionComposition.TWO_LINE_BALANCED if (word_count >= 6 and is_portrait) else CaptionComposition.INLINE
        reveal = RevealMode.PHRASE_ACCUMULATE if len(span) >= 2 else RevealMode.WORD
        placement = PlacementTendency.BOTTOM_SAFE
        reason = f"content hero with score {hero_score:.2f}"
        signals.append(f"hero_score_{hero_score:.1f}")

    else:
        # NEUTRAL INTENT
        mode = CreativeIntentMode.NEUTRAL
        intensity = VisualIntensity.LOW
        span = ()  # Ordinary explanatory lines remain clean primary text
        composition = CaptionComposition.INLINE
        reveal = RevealMode.WORD
        placement = PlacementTendency.BOTTOM_SAFE
        reason = "ordinary explanatory speech; visually quieter"
        signals.append("neutral_baseline")

    return CreativeCaptionIntent(
        mode=mode,
        intensity=intensity,
        emphasis_span=span,
        composition=composition,
        reveal_mode=reveal,
        placement_tendency=placement,
        reason=reason,
        signals=tuple(signals),
        fallback_used=False,
    )


def resolve_creative_intents(
    plans: list[CaptionPlan],
    category: str | None = None,
    is_portrait: bool = True,
) -> list[CreativeCaptionIntent]:
    """Resolve creative intents across all captions in an edit sequence."""
    return [
        resolve_creative_intent(plan, category=category, is_portrait=is_portrait)
        for plan in plans
    ]
