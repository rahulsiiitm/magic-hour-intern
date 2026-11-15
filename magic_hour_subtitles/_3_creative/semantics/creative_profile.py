"""Bounded creative intent from existing category, lexical semantics and visual evidence.

No generative model, font names, colors, placement or renderer parameters enter this profile.
"""
from dataclasses import dataclass, replace
from enum import Enum
import math
import re

from magic_hour_subtitles.core.models import CaptionPlan, SemanticFontRole, Tone, Word
from .semantic_rules import EXCITED_WORDS, SERIOUS_WORDS
from ..style.content_style_policies import MotionIntensity
from magic_hour_subtitles.core.contracts import ContentCategory


class Mood(str, Enum):
    REFLECTIVE = "reflective"
    VULNERABLE = "vulnerable"
    CALM = "calm"
    CONFIDENT = "confident"
    PLAYFUL = "playful"
    DRAMATIC = "dramatic"
    TECHNICAL = "technical"
    SERIOUS = "serious"


class VisualDensity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VisualCharacter(str, Enum):
    SOFT = "soft"
    DARK = "dark"
    CRISP = "crisp"
    NEUTRAL = "neutral"


class TypographyIntent(str, Enum):
    CLEAN = "clean"
    EDITORIAL = "editorial"
    HUMAN = "human"
    TECHNICAL = "technical"
    IMPACT = "impact"


class MotionIntent(str, Enum):
    MINIMAL = "minimal"
    CALM_EDITORIAL = "calm-editorial"
    CONTROLLED_ENERGETIC = "controlled-energetic"


class EffectIntent(str, Enum):
    NONE = "none"
    SOFT_WHITE = "soft-white"
    WARM_WHITE = "warm-white"
    CRISP_WHITE = "crisp-white"
    SOFT_SHADOW = "soft-neutral-shadow"
    SUBTLE_BLOOM = "subtle-bloom"


class EmphasisDensity(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class EmphasisIntent(str, Enum):
    NEUTRAL = "neutral"
    SOFT = "soft"
    REFLECTIVE = "reflective"
    EMOTIONAL = "emotional"
    CONFIDENT = "confident"
    EXCITED = "excited"
    IMPACT = "impact"


STOP_WORDS = frozenset({
    # Articles
    "a", "an", "the",
    # Pronouns
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers",
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    # Conjunctions & prepositions
    "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "than", "so",
    # Auxiliaries & common verbs
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "would", "should", "could", "ought", "i'm", "you're", "he's", "she's", "it's",
    "we're", "they're", "i've", "you've", "we've", "they've", "i'd", "you'd", "he'd",
    "she'd", "we'd", "they'd", "i'll", "you'll", "he'll", "she'll", "we'll", "they'll",
    "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "doesn't",
    "don't", "didn't", "won't", "wouldn't", "shan't", "shouldn't", "can't", "cannot",
    "couldn't", "mustn't", "let's", "that's", "who's", "what's", "here's", "there's",
    "when's", "where's", "why's", "how's", "can", "will", "shall", "may", "might", "must",
    # Fillers & generic conversational words
    "um", "uh", "like", "just", "well", "actually", "basically", "literally", "totally",
    "really", "very", "kind", "sort", "thing", "things", "stuff", "way", "get", "got",
    "going", "went", "come", "came", "see", "saw", "know", "knew", "say", "said", "saying",
    # Generic adjectives without context (strictly forbidden)
    "little", "first", "great", "good", "bad", "big", "small", "much", "many", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "too",
    "any", "every", "all", "both", "few", "there", "here", "when", "where", "why", "how",
    "also", "always", "never", "ever", "somewhat", "already",
})

EMOTIONAL_WORDS = frozenset({
    "memory", "memories", "feeling", "feelings", "anxiety", "anxious",
    "afraid", "fear", "lonely", "alone", "heart", "family", "brothers", "sisters",
    "friendship", "friendships", "grief", "love", "loved", "vulnerable", "shame",
    "healing", "hope", "miss", "loss", "scared", "dream", "dreams", "dad", "mum", "mom",
    "parents", "kids", "father", "mother", "child", "children", "passion", "pain",
    "tears", "joy", "proud", "pride", "trust", "honest", "honesty", "struggle",
})

TECHNICAL_WORDS = frozenset({
    "oled", "rtx", "gpu", "cpu", "processor", "display", "laptop", "gaming",
    "screen", "graphics", "resolution", "hz", "gb", "ssd", "performance", "battery",
    "zephyrus", "refresh", "intel", "amd", "nvidia", "ryzen", "core", "ultra",
    "chassis", "aluminum", "cooling", "thermal", "watt", "watts", "nits", "hdr",
    "benchmark", "benchmarks", "fps", "frames", "panel", "pixels", "ghz",
})


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class CreativeProfile:
    category: ContentCategory
    mood: Mood = Mood.CALM
    energy: MotionIntensity = MotionIntensity.LOW
    tone: Tone = Tone.NEUTRAL
    visual_density: VisualDensity = VisualDensity.MEDIUM
    visual_character: VisualCharacter = VisualCharacter.NEUTRAL
    typography_intent: TypographyIntent = TypographyIntent.CLEAN
    motion_intent: MotionIntent = MotionIntent.MINIMAL
    effect_intent: EffectIntent = EffectIntent.SOFT_SHADOW
    emphasis_density: EmphasisDensity = EmphasisDensity.LOW
    confidence: float = 0.0

    def __post_init__(self):
        types = dict(category=ContentCategory,mood=Mood,energy=MotionIntensity,tone=Tone,
                     visual_density=VisualDensity,visual_character=VisualCharacter,
                     typography_intent=TypographyIntent,motion_intent=MotionIntent,
                     effect_intent=EffectIntent,emphasis_density=EmphasisDensity)
        for name,kind in types.items():
            if not isinstance(getattr(self,name),kind): raise ValueError(f"Invalid creative {name}")
        if not math.isfinite(self.confidence) or not 0<=self.confidence<=1:
            raise ValueError("Creative confidence must be finite and in [0,1]")


class CreativeProfiler:
    """Deterministic fallback implementation; energy is textual, not acoustic prosody."""
    def profile(self, words: list[Word], category: ContentCategory | None, *,
                category_confidence: float = 1.0, visual_density=VisualDensity.MEDIUM,
                visual_character=VisualCharacter.NEUTRAL) -> CreativeProfile:
        if category is None or category_confidence < .60:
            return CreativeProfile(ContentCategory.OTHER)
        ts=tokens(" ".join(w.text for w in words)); unique=set(ts)
        personal=bool(unique & {"i","my","me","we","our"})
        emotional=len(unique & EMOTIONAL_WORDS)
        excited=len(unique & EXCITED_WORDS)
        serious=len(unique & SERIOUS_WORDS)
        mood=Mood.CALM; energy=MotionIntensity.LOW; tone=Tone.NEUTRAL
        typography=TypographyIntent.CLEAN; motion=MotionIntent.MINIMAL; effect=EffectIntent.SOFT_SHADOW
        confidence=min(category_confidence,.72 if len(ts)>=3 else .35)
        if personal and emotional>=2:
            mood=Mood.VULNERABLE if unique & {"anxiety","afraid","grief","shame","scared"} else Mood.REFLECTIVE
            typography=TypographyIntent.HUMAN; motion=MotionIntent.CALM_EDITORIAL; effect=EffectIntent.SOFT_WHITE
            confidence=min(category_confidence,.90)
        elif category is ContentCategory.PRODUCT_TECH and len(unique & TECHNICAL_WORDS)>=2:
            mood=Mood.TECHNICAL; energy=MotionIntensity.MODERATE
            typography=TypographyIntent.TECHNICAL; motion=MotionIntent.CONTROLLED_ENERGETIC; effect=EffectIntent.CRISP_WHITE
            confidence=min(category_confidence,.88)
        elif serious:
            mood=Mood.SERIOUS; tone=Tone.SERIOUS; typography=TypographyIntent.EDITORIAL
        elif excited>=2 or unique & {"joke","funny","hilarious"}:
            mood=Mood.PLAYFUL; tone=Tone.EXCITED; energy=MotionIntensity.HIGH
            typography=TypographyIntent.IMPACT; motion=MotionIntent.CONTROLLED_ENERGETIC; effect=EffectIntent.SUBTLE_BLOOM
        elif category is ContentCategory.CINEMATIC_STORY:
            mood=Mood.DRAMATIC; typography=TypographyIntent.EDITORIAL; effect=EffectIntent.WARM_WHITE
        elif category in {ContentCategory.GAMING_STREAM,ContentCategory.SPORTS}:
            mood=Mood.CONFIDENT; energy=MotionIntensity.MODERATE; typography=TypographyIntent.IMPACT
        density = (
            EmphasisDensity.HIGH if energy is MotionIntensity.HIGH
            else EmphasisDensity.MODERATE if (energy is MotionIntensity.MODERATE or category is ContentCategory.PRODUCT_TECH)
            else EmphasisDensity.LOW
        )
        return CreativeProfile(category,mood,energy,tone,visual_density,visual_character,typography,motion,effect,
                               density,confidence)


def sample_visual_intent(path, duration, analyses=None):
    """Three reduced frames; bounded lighting/density signals, no model download.

    If existing Layer 1 analyses are provided, reuses their cached gray_maps
    without a redundant video decode pass.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        # Creative typography must also work without optional vision extras.
        return VisualDensity.MEDIUM, VisualCharacter.NEUTRAL

    edges, light, contrast = [], [], []

    if analyses:
        frames_with_gray = [f for f in analyses if getattr(f, "gray_map", None) is not None]
        if frames_with_gray:
            for fraction in (0.2, 0.5, 0.8):
                target_t = duration * fraction
                closest_f = min(frames_with_gray, key=lambda f: abs(f.timestamp - target_t))
                gm = closest_f.gray_map
                edges.append(float(np.mean(cv2.Canny(gm, 80, 160) > 0)))
                light.append(float(gm.mean()))
                contrast.append(float(gm.std()))

    if not edges:
        from magic_hour_subtitles._0_media.frames import open_video_capture
        capture = open_video_capture(path)
        try:
            for fraction in (0.2, 0.5, 0.8):
                capture.set(cv2.CAP_PROP_POS_MSEC, duration * fraction * 1000)
                ok, frame = capture.read()
                if not ok:
                    continue
                gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                edges.append(float(np.mean(cv2.Canny(gray, 80, 160) > 0)))
                light.append(float(gray.mean()))
                contrast.append(float(gray.std()))
        finally:
            capture.release()

    if not edges:
        return VisualDensity.MEDIUM, VisualCharacter.NEUTRAL
    density = VisualDensity.HIGH if np.median(edges) > 0.16 else VisualDensity.LOW if np.median(edges) < 0.07 else VisualDensity.MEDIUM
    character = VisualCharacter.DARK if np.median(light) < 65 else VisualCharacter.SOFT if np.median(contrast) < 55 else VisualCharacter.CRISP
    return density, character


def classify_caption_emphasis_intent(
    plan: CaptionPlan,
    category: ContentCategory | None = None,
    mood: Mood = Mood.CALM,
) -> EmphasisIntent:
    """Classify local emotion and emphasis intent from semantics, rhythm, and category."""
    words = plan.caption.words
    text = plan.caption.text
    ts = set(tokens(text))
    if not ts:
        return EmphasisIntent.NEUTRAL

    is_personal = bool(ts & {"i", "my", "me", "we", "our"})
    num_emotional = len(ts & EMOTIONAL_WORDS)
    num_technical = len(ts & TECHNICAL_WORDS)
    num_excited = len(ts & EXCITED_WORDS)
    has_spec = any(w.isdigit() or (any(c.isdigit() for c in w) and len(w) > 1) for w in ts)
    is_short = len(words) <= 3
    has_exclamation = "!" in text

    if num_emotional >= 1:
        if ts & {"anxiety", "afraid", "grief", "shame", "scared", "pain", "struggle", "vulnerable", "alone", "lonely"}:
            return EmphasisIntent.EMOTIONAL
        if is_personal or mood in (Mood.REFLECTIVE, Mood.VULNERABLE):
            return EmphasisIntent.REFLECTIVE
        return EmphasisIntent.EMOTIONAL

    if has_exclamation or num_excited >= 2 or (num_excited >= 1 and is_short):
        return EmphasisIntent.EXCITED

    if num_technical >= 1 or (has_spec and category is ContentCategory.PRODUCT_TECH):
        return EmphasisIntent.CONFIDENT if (num_technical >= 2 or has_spec) else EmphasisIntent.IMPACT

    if is_personal and mood in (Mood.REFLECTIVE, Mood.VULNERABLE, Mood.CALM) and not is_short:
        return EmphasisIntent.SOFT

    return EmphasisIntent.NEUTRAL


def assign_semantic_roles(
    plans: list[CaptionPlan],
    profile: CreativeProfile | None = None,
) -> list[CaptionPlan]:
    """Map meaningful candidate words into controlled emphasis roles (primary accent & secondary keywords).

    Respects density profiles (LOW: ~1/2-3 captions, MODERATE: ~1/caption, HIGH: up to 1-2/caption).
    Strictly filters out stop words, articles, pronouns, auxiliaries, and generic adjectives.
    Attaches per-caption EmphasisIntent.
    """
    category = profile.category if profile else None
    mood = profile.mood if profile else Mood.CALM
    density = profile.emphasis_density if profile else EmphasisDensity.MODERATE

    result = []
    for plan in plans:
        intent = classify_caption_emphasis_intent(plan, category, mood)
        words = plan.caption.words
        roles = [SemanticFontRole.BASE] * len(words)
        context_tokens = set(tokens(plan.caption.text))

        # Identify candidate scoring for every word
        candidates: list[tuple[float, int, SemanticFontRole]] = []
        for idx, word in enumerate(words):
            raw_token = word.text.lower().strip(".,!?:;\"'()[]{}")
            if not raw_token or raw_token in STOP_WORDS:
                continue

            word_tokens = set(tokens(word.text))
            score = 0.0
            role = SemanticFontRole.KEYWORD

            if word_tokens & EMOTIONAL_WORDS:
                role = SemanticFontRole.EMOTIONAL
                score = 12.0
            elif word_tokens & TECHNICAL_WORDS:
                role = SemanticFontRole.TECHNICAL
                score = 11.0
            elif any(t.isdigit() for t in word_tokens) and (context_tokens & TECHNICAL_WORDS or category is ContentCategory.PRODUCT_TECH):
                role = SemanticFontRole.NUMERIC
                score = 10.0
            elif word_tokens & EXCITED_WORDS:
                role = SemanticFontRole.IMPACT
                score = 9.0
            elif len(raw_token) >= 3:
                role = SemanticFontRole.KEYWORD
                score = 5.0 + (1.5 if len(raw_token) >= 5 else 0.0)

            # Boost if this was already an identified hero candidate
            if plan.dynamic_hero_index == idx:
                score += 4.0

            candidates.append((score, idx, role))

        candidates.sort(key=lambda item: item[0], reverse=True)

        # Apply density-governed role assignment
        if candidates:
            top_score, top_idx, top_role = candidates[0]
            # In LOW density, require meaningful candidate (score >= 8.0, e.g. EMOTIONAL, TECHNICAL, NUMERIC, IMPACT, or hero keyword)
            if density is EmphasisDensity.LOW:
                if top_score >= 8.0:
                    roles[top_idx] = top_role
            else:
                # MODERATE and HIGH assign top candidate
                if top_score >= 5.0:
                    roles[top_idx] = top_role

                # Secondary keyword assignment if density allows
                if len(candidates) > 1 and density in (EmphasisDensity.MODERATE, EmphasisDensity.HIGH):
                    sec_score, sec_idx, sec_role = candidates[1]
                    # Never duplicate decorative font families: secondary uses KEYWORD or NUMERIC
                    if sec_score >= 6.0:
                        sec_assigned = SemanticFontRole.NUMERIC if sec_role is SemanticFontRole.NUMERIC else SemanticFontRole.KEYWORD
                        roles[sec_idx] = sec_assigned

        result.append(replace(
            plan,
            semantic_font_roles=tuple(roles),
            emphasis_intent=intent.value,
        ))
    return result

