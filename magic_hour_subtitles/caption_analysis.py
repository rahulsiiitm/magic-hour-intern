"""Deterministic tone classification, keyword ranking, and caption styles."""

from __future__ import annotations

import re
from collections import Counter

from .display_text import format_display_tokens
from .models import Caption, CaptionPlan, CaptionStyle, ExpressionType, Tone, Word


INTERROGATIVE_WORDS = {
    "why", "what", "how", "when", "where", "who",
}

QUESTION_AUXILIARIES = {
    "am", "are", "can", "could", "did", "do", "does", "had", "has",
    "have", "is", "may", "might", "must", "should", "was", "were",
    "will", "would",
}

QUESTION_SUBJECT_STARTERS = {
    "i", "you", "he", "she", "it", "we", "they", "this", "that",
    "these", "those", "there",
}

EXCITED_WORDS = {
    "amazing", "incredible", "huge", "massive", "largest", "insane",
    "crazy", "powerful", "excited",
    "breakthrough", "everything", "fastest", "best", "love", "wow",
    "finally", "game-changing", "gamechanging",
}

SERIOUS_WORDS = {
    "warning", "dangerous", "failure", "fail", "critical", "serious",
    "risk", "problem", "issue", "mistake", "never", "important",
    "scared", "die", "dead", "death", "kill", "killing", "gun", "danger",
    "impossible", "trapped", "void", "terrifying",
}

TONE_ALIASES = {
    "critically": "critical",
    "dangerous": "danger",
    "excite": "excited",
    "exciting": "excited",
    "insanely": "insane",
    "power": "powerful",
    "powerfully": "powerful",
    "terrified": "terrifying",
    "terrify": "terrifying",
}

QUESTION_CUE_WORDS = {
    "why", "how", "what", "who", "where", "when", "could", "would",
    "should",
}

CONTRAST_WORDS = {
    "but", "however", "actually", "instead", "even", "still", "yet",
    "although", "except",
}

CONTRAST_PHRASE_STARTS = {"that's", "thats", "here's", "heres"}

MAGNITUDE_WORDS = {
    "largest", "smallest", "fastest", "slowest", "million", "billion",
    "thousand", "tons", "percent",
}

MAX_EXPRESSIONS_PER_CAPTION = 2
_NUMERIC_TOKEN = re.compile(
    r"^[\$€£]?\d[\d,]*(?:\.\d+)?(?:%|x)?$",
    re.IGNORECASE,
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can",
    "do", "does", "for", "from", "had", "has", "have", "he", "her",
    "his", "how", "i", "if", "in", "is", "it", "its", "me", "my",
    "of", "on", "or", "our", "she", "so", "that", "the", "their",
    "them", "they", "this", "to", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "oh", "well", "did", "all", "these", "those", "about", "there", "here",
    "really",
}

EMPHASIS_WORDS = EXCITED_WORDS | SERIOUS_WORDS

TONE_STYLES: dict[Tone, CaptionStyle] = {
    Tone.NEUTRAL: CaptionStyle(
        font_color="#FFFFFF",
        active_color="#FFD166",
        keyword_color="#FFE29A",
        keyword_scale=1.09,
        active_scale=1.15,
        combined_scale=1.20,
    ),
    Tone.EXCITED: CaptionStyle(
        font_color="#FFFFFF",
        active_color="#FF6B4A",
        keyword_color="#FF8A65",
        outline_width_delta=1,
        keyword_scale=1.12,
        active_scale=1.17,
        combined_scale=1.21,
    ),
    Tone.SERIOUS: CaptionStyle(
        font_color="#FFFFFF",
        active_color="#4DD0E1",
        keyword_color="#80DEEA",
        outline_width_delta=2,
        keyword_scale=1.07,
        active_scale=1.08,
        combined_scale=1.12,
    ),
    Tone.QUESTION: CaptionStyle(
        font_color="#FFFFFF",
        active_color="#B8FF5A",
        keyword_color="#45E6E6",
        outline_width_delta=1,
        keyword_scale=1.09,
        active_scale=1.13,
        combined_scale=1.18,
        active_y_offset_frac=-0.04,
    ),
}


def select_hero_emphasis_index(
    caption: Caption,
    ranked_keyword_indices: list[int],
    expression_types: tuple[ExpressionType, ...],
) -> int | None:
    """Select the single strongest semantic emphasis candidate index in the caption.

    Priority:
      1. Contrast reveal / numeric magnitude (strong semantic anchors)
      2. Content keyword (informative semantic noun/verb)
      3. Tone trigger / question cue
      4. Highest-ranked keyword index by rarity/emphasis score
    """
    if not caption.words:
        return None

    for expr_target in (
        ExpressionType.CONTRAST_REVEAL,
        ExpressionType.NUMERIC_MAGNITUDE,
        ExpressionType.CONTENT_KEYWORD,
        ExpressionType.TONE_TRIGGER,
        ExpressionType.QUESTION_CUE,
    ):
        for index, expr in enumerate(expression_types):
            if expr is expr_target:
                return index

    if ranked_keyword_indices:
        return ranked_keyword_indices[0]

    return None


WEAK_EMPHASIS_WORDS = STOPWORDS | QUESTION_AUXILIARIES | {
    "i'd", "i'm", "it's", "that's", "there's", "we're", "they're", "don't",
    "didn't", "doesn't", "sort", "kind", "more", "most", "much", "very",
    "just", "say", "said", "like", "really", "literally", "actually",
    "basically", "probably", "perhaps", "maybe", "something", "anything",
    "everything", "nothing", "someone", "anyone", "because", "although",
    "however", "instead", "even", "still", "yet", "than", "then", "only",
    "ever", "always", "once", "again", "also", "such", "some", "being",
    "having", "getting", "doing", "going", "um", "uh", "okay", "well",
    "through", "across", "around", "between", "before", "after", "during",
    "within", "without", "into", "onto", "upon", "until", "since",
    "towards", "among", "against", "behind", "under", "over", "out",
    "off", "up", "down", "away", "back", "together", "another", "either",
    "neither", "both", "each", "every", "turning", "bringing", "starting",
    "putting", "existed", "forever",
}


def select_confident_emphasis_index(
    caption: Caption, ranked: list[int], expressions: tuple[ExpressionType, ...],
) -> int | None:
    """Conservative semantic candidate, with no arbitrary keyword fallback.

    Explicit magnitude/tone signals are strong. Long, ranked content tokens
    are a lexical specificity heuristic, not a claim of syntactic analysis.
    Contrast boosts its content target rather than the connecting word.
    """
    candidates = []
    normalized = [normalize_word(w.text) for w in caption.words]
    for index, token in enumerate(normalized):
        if not token or token in WEAK_EMPHASIS_WORDS:
            continue
        expression = expressions[index] if index < len(expressions) else ExpressionType.NONE
        tone_token = canonical_tone_word(token)
        if expression is ExpressionType.NUMERIC_MAGNITUDE:
            score = 4
        elif tone_token in EMPHASIS_WORDS:
            score = 3
        elif index in ranked and len(token) >= 7 and not token.endswith("ly"):
            score = 2
        else:
            continue
        if any(t in CONTRAST_WORDS for t in normalized[max(0, index - 2):index]):
            score += 2
        # Keep the confidence choice local: line fitting analyzes one caption,
        # while the final pass analyzes the transcript. Both must choose the
        # same candidate so hybrid font measurements remain valid.
        candidates.append((-score, -len(token), index))
    return min(candidates)[2] if candidates else None


V3_HERO_REJECT = STOPWORDS | QUESTION_AUXILIARIES | WEAK_EMPHASIS_WORDS | {
    "a", "an", "the", "and", "or", "but", "nor", "so", "to", "of", "in", "for",
    "with", "at", "by", "from", "as", "into", "onto", "upon", "through", "across",
    "around", "between", "before", "after", "during", "without", "within", "under",
    "over", "off", "up", "down", "out", "about", "i", "you", "he", "she", "it",
    "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "our",
    "their", "this", "that", "these", "those", "which", "who", "whom", "whose",
    "what", "where", "how", "why", "i'd", "i'm", "i've", "i'll", "it's",
    "that's", "there's", "we're", "they're", "you're", "don't",
    "didn't", "doesn't", "wasn't", "weren't", "haven't", "hasn't",
    "isn't", "aren't", "can't", "couldn't", "won't", "wouldn't",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "can", "could", "will", "would", "shall",
    "should", "may", "might", "must", "um", "uh", "like", "sort", "kind",
    "just", "say", "said", "really", "literally", "actually", "basically",
    "probably", "maybe", "perhaps", "well", "okay", "yeah", "yep", "nah",
    "oh", "ah", "something", "anything", "nothing", "everything", "someone",
    "anyone", "no one", "everyone", "some", "any", "all", "both", "each",
    "every", "either", "neither", "too", "very", "much", "more", "most",
    "only", "ever", "always", "once", "again", "also", "still", "yet", "then",
    "than", "now", "here", "there", "away", "back", "one", "day", "because",
    "although", "instead", "even", "such", "another", "having", "putting",
    "getting", "doing", "going", "them", "see", "look", "tell", "know",
    "think", "thought", "time", "way", "thing", "things"
}

NOUN_LY_WORDS = {"family", "assembly", "friendly", "lovely", "lonely", "early", "daily"}


def select_v3_hero_index(
    caption: Caption,
    ranked_keywords: list[int],
    expressions: tuple[ExpressionType, ...],
    frequencies: Counter | None = None,
) -> tuple[int | None, float, str]:
    """Select at most one hero/highlight word for Style V3 using a two-tier policy.

    Level 1: Emotional, contrast, magnitude, or explicit emphasis words.
    Level 2: Strong content nouns/adjectives/verbs with phrase landing & rarity.
    Target density: ~35%-55% of meaningful caption chunks.
    """
    if not caption.words:
        return None, 0.0, "Empty caption"

    candidates = []
    M = len(caption.words)
    norm_words = [normalize_word(w.text) for w in caption.words]

    for idx, word in enumerate(caption.words):
        raw_token = norm_words[idx]
        token = raw_token
        if not token or token in V3_HERO_REJECT or raw_token in V3_HERO_REJECT:
            continue
        if len(token) < 3:
            continue

        # Reject possessive/contracted forms (e.g. dad's)
        if raw_token.endswith("'s"):
            continue

        # Reject bound idiom parts
        if token == "matter" and idx > 0 and norm_words[idx - 1] == "no":
            continue
        if token in ("kind", "sort") and idx + 1 < M and norm_words[idx + 1] == "of":
            continue
        if token == "of" and idx > 0 and norm_words[idx - 1] in ("kind", "sort"):
            continue
        if token == "than" and idx > 0 and norm_words[idx - 1] == "more":
            continue

        score = 0.0
        reasons = []

        # LEVEL 1
        if token in EMPHASIS_WORDS:
            score += 4.5
            reasons.append("Level 1: Emotional/emphasis word")
        expr = expressions[idx] if idx < len(expressions) else ExpressionType.NONE
        if expr is ExpressionType.NUMERIC_MAGNITUDE:
            score += 4.0
            reasons.append("Level 1: Numeric magnitude")
        elif expr is ExpressionType.CONTRAST_REVEAL:
            score += 3.5
            reasons.append("Level 1: Contrast reveal")

        # LEVEL 2: Content qualities
        # Length
        if len(token) >= 7:
            score += 2.0
            reasons.append(f"length {len(token)}")
        elif len(token) == 6:
            score += 1.7
            reasons.append(f"length {len(token)}")
        elif len(token) == 5:
            score += 1.4
            reasons.append(f"length {len(token)}")
        elif len(token) == 4:
            score += 1.0
            reasons.append(f"length {len(token)}")
        elif len(token) == 3:
            score += 0.5
            reasons.append(f"length {len(token)}")

        # Lexical rarity
        if frequencies:
            f = frequencies.get(token, 1)
            if f <= 1:
                score += 1.2
                reasons.append("rare in transcript")
            elif f == 2:
                score += 0.8
                reasons.append("low frequency")
            elif f >= 4:
                score -= 0.6

        # Phrase landing (last word in caption chunk)
        if idx == M - 1:
            score += 1.0
            reasons.append("phrase landing")

        # Acoustic duration
        dur = word.end - word.start
        if dur >= 0.35:
            score += 0.8
            reasons.append("sustained acoustic weight")
        elif dur >= 0.22:
            score += 0.4

        # Adverb penalty (excluding nouns/adjectives like family, friendly)
        if token.endswith("ly") and token not in EMPHASIS_WORDS and token not in NOUN_LY_WORDS:
            score -= 1.8

        # Content morphology
        if any(token.endswith(end) for end in ("tion", "ment", "ness", "ity", "er", "or", "ist", "ian")):
            score += 0.6
            reasons.append("noun morphology")

        candidates.append((score, len(token), idx, word.text, reasons))

    if not candidates:
        return None, 0.0, "No candidate content words (all function/weak words)"

    candidates.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
    best = candidates[0]
    if best[0] >= 3.0:
        return best[2], round(best[0], 2), "; ".join(best[4])
    else:
        return None, round(best[0], 2), f"Best candidate '{best[3]}' scored {best[0]:.2f} (below threshold 3.0)"


def analyze_captions(captions: list[Caption], *, opening_word: Word | None = None) -> list[CaptionPlan]:
    """Analyze captions using transcript-wide frequencies and fixed rules."""
    frequencies = Counter(
        token
        for caption in captions
        for word in caption.words
        if (token := normalize_word(word.text))
    )

    plans: list[CaptionPlan] = []
    for caption in captions:
        tone = classify_tone(caption)
        keyword_indices = select_keyword_indices(caption, frequencies)
        ranked_keywords = _rank_keyword_indices(
            caption,
            frequencies,
        )
        expression_types = classify_expressions(
            caption,
            tone,
            keyword_indices,
            ranked_keyword_indices=ranked_keywords,
        )
        hero_emphasis_index = select_hero_emphasis_index(
            caption,
            ranked_keywords,
            expression_types,
        )
        v3_hero_index, hero_score, hero_reason = select_v3_hero_index(
            caption,
            ranked_keywords,
            expression_types,
            frequencies,
        )
        if caption.words and caption.words[0] is opening_word:
            v3_hero_index, hero_reason = 0, "opening-word"
            keyword_indices = tuple(sorted({0, *keyword_indices}))
        plans.append(CaptionPlan(
            caption=caption,
            tone=tone,
            keyword_indices=keyword_indices,
            style=TONE_STYLES[tone],
            expression_types=expression_types,
            hero_emphasis_index=hero_emphasis_index,
            confident_emphasis_index=select_confident_emphasis_index(
                caption, ranked_keywords, expression_types,
            ),
            v3_hero_index=v3_hero_index,
            hero_score=hero_score,
            hero_reason=hero_reason,
        ))
    return plans


def classify_tone(caption: Caption) -> Tone:
    tokens = [canonical_tone_word(word.text) for word in caption.words]
    token_set = {token for token in tokens if token}
    text = caption.text

    if "?" in text or _is_strong_interrogative(tokens):
        return Tone.QUESTION
    if "!" in text or token_set & EXCITED_WORDS:
        return Tone.EXCITED
    if token_set & SERIOUS_WORDS:
        return Tone.SERIOUS
    return Tone.NEUTRAL


def select_keyword_indices(
    caption: Caption,
    transcript_frequencies: Counter[str],
) -> tuple[int, ...]:
    """Return stable word indices for at most one or two important words."""
    limit = 1 if len(caption.words) <= 4 else 2
    selected = _rank_keyword_indices(caption, transcript_frequencies)[:limit]
    return tuple(sorted(selected))


def _rank_keyword_indices(
    caption: Caption,
    transcript_frequencies: Counter[str],
) -> list[int]:
    """Return every eligible keyword index in the existing score order."""
    ranked: list[tuple[float, int]] = []

    for index, word in enumerate(caption.words):
        token = normalize_word(word.text)
        tone_token = canonical_tone_word(token)
        if not token or (
            token in STOPWORDS and tone_token not in EMPHASIS_WORDS
        ):
            continue

        frequency = max(1, transcript_frequencies.get(token, 1))
        rarity = 1.0 / frequency
        emphasis = 1.0 if tone_token in EMPHASIS_WORDS else 0.0
        length = min(len(token) / 10.0, 1.0)
        punctuation = 1.0 if re.search(r"[!?;]", word.text) else 0.0
        score = (
            0.45 * rarity
            + 0.30 * emphasis
            + 0.15 * length
            + 0.10 * punctuation
        )
        ranked.append((score, index))

    return [
        index
        for _score, index in sorted(ranked, key=lambda item: (-item[0], item[1]))
    ]


def classify_expressions(
    caption: Caption,
    tone: Tone,
    keyword_indices: tuple[int, ...],
    *,
    ranked_keyword_indices: list[int] | None = None,
) -> tuple[ExpressionType, ...]:
    """Assign at most two deterministic local expressions by fixed priority."""
    count = len(caption.words)
    if count == 0:
        return ()

    tokens = [canonical_tone_word(word.text) for word in caption.words]
    normalized = [normalize_word(word.text) for word in caption.words]
    display_texts = [
        token.text
        for token in format_display_tokens(
            [word.text for word in caption.words]
        )
    ]
    numeric_indices = {
        index
        for index in range(count)
        if _is_numeric_magnitude(index, caption, normalized, display_texts)
    }
    question_index = _question_cue_index(tokens, tone)
    contrast_indices = _contrast_indices(normalized)
    candidates: list[tuple[int, int, ExpressionType]] = []

    for index, token in enumerate(tokens):
        expression = ExpressionType.NONE
        if (
            (tone is Tone.EXCITED and token in EXCITED_WORDS)
            or (tone is Tone.SERIOUS and token in SERIOUS_WORDS)
        ):
            expression = ExpressionType.TONE_TRIGGER
        elif index in numeric_indices:
            expression = ExpressionType.NUMERIC_MAGNITUDE
        elif index == question_index:
            expression = ExpressionType.QUESTION_CUE
        elif index in contrast_indices:
            expression = ExpressionType.CONTRAST_REVEAL
        if expression is not ExpressionType.NONE:
            candidates.append((_expression_priority(expression), index, expression))

    selected: dict[int, ExpressionType] = {}
    for _priority, index, expression in sorted(candidates):
        if len(selected) >= MAX_EXPRESSIONS_PER_CAPTION:
            break
        selected[index] = expression

    content_budget = min(
        len(keyword_indices),
        MAX_EXPRESSIONS_PER_CAPTION - len(selected),
    )
    content_candidates = ranked_keyword_indices or list(keyword_indices)
    for index in content_candidates:
        if content_budget <= 0:
            break
        if index in selected:
            continue
        selected[index] = ExpressionType.CONTENT_KEYWORD
        content_budget -= 1

    return tuple(
        selected.get(index, ExpressionType.NONE)
        for index in range(count)
    )


def _expression_priority(expression: ExpressionType) -> int:
    return {
        ExpressionType.TONE_TRIGGER: 1,
        ExpressionType.NUMERIC_MAGNITUDE: 2,
        ExpressionType.QUESTION_CUE: 3,
        ExpressionType.CONTRAST_REVEAL: 4,
        ExpressionType.CONTENT_KEYWORD: 5,
        ExpressionType.NONE: 6,
    }[expression]


def _question_cue_index(tokens: list[str], tone: Tone) -> int | None:
    if tone is not Tone.QUESTION:
        return None
    return next(
        (index for index, token in enumerate(tokens) if token in QUESTION_CUE_WORDS),
        None,
    )


def _contrast_indices(tokens: list[str]) -> set[int]:
    indices = {
        index for index, token in enumerate(tokens) if token in CONTRAST_WORDS
    }
    for index, token in enumerate(tokens[:-1]):
        if token in CONTRAST_PHRASE_STARTS and tokens[index + 1] == "why":
            indices.add(index)
    return indices


def _is_numeric_magnitude(
    index: int,
    caption: Caption,
    normalized: list[str],
    display_texts: list[str],
) -> bool:
    raw = (
        display_texts[index] or caption.words[index].text
    ).strip().strip("()[]{}\"'.,!?;:")
    token = normalized[index]
    if token in MAGNITUDE_WORDS:
        return any(
            0 <= neighbor < len(caption.words)
            and _looks_numeric(caption.words[neighbor].text)
            for neighbor in (index - 1, index + 1)
        )
    if not _looks_numeric(raw):
        return False
    if any(marker in raw.lower() for marker in ("$", "€", "£", ",", ".", "%")):
        return True
    if raw.lower().endswith("x"):
        return True
    digits = re.sub(r"\D", "", raw)
    if digits and int(digits) >= 100:
        return True
    return any(
        0 <= neighbor < len(normalized)
        and normalized[neighbor] in MAGNITUDE_WORDS
        for neighbor in (index - 1, index + 1)
    )


def _looks_numeric(text: str) -> bool:
    raw = text.strip().strip("()[]{}\"'.,!?;:")
    return bool(_NUMERIC_TOKEN.fullmatch(raw))


def normalize_word(text: str) -> str:
    normalized = text.strip().lower()
    return re.sub(r"^[^\w]+|[^\w]+$", "", normalized)


def canonical_tone_word(text: str) -> str:
    """Map a small set of safe lexical variants without general stemming."""
    token = normalize_word(text)
    return TONE_ALIASES.get(token, token)


def _is_strong_interrogative(tokens: list[str]) -> bool:
    if len(tokens) < 2:
        return False
    first, second = tokens[0], tokens[1]
    return (
        (first in INTERROGATIVE_WORDS and second in QUESTION_AUXILIARIES)
        or (
            first in QUESTION_AUXILIARIES
            and second in QUESTION_SUBJECT_STARTERS
        )
    )
