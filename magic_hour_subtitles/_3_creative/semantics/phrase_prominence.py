"""Deterministic semantic phrase and keyword prominence engine (Layer 3).

Decides WHAT words or phrases deserve visual prominence within a caption chunk,
favoring linguistically meaningful multi-word units (e.g. 'social anxiety',
'RTX 5090', 'three times faster', 'changed my life') over fragmented single tokens.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import re
from typing import Sequence

from magic_hour_subtitles._3_creative.semantics.semantic_rules import (
    EMPHASIS_WORDS,
    EXCITED_WORDS,
    SERIOUS_WORDS,
    TONE_ALIASES,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles.core.models import Caption, CaptionPlan, ExpressionType, SemanticFontRole, Word


# ==============================================================================
# Aggressive Bad Candidate Suppression Lists
# ==============================================================================

STOPWORDS = frozenset({
    # Articles
    "a", "an", "the",
    # Pronouns
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    # Conjunctions & Prepositions
    "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "than", "so", "nor", "yet",
    # Auxiliaries, copulas & contractions
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "would", "should", "could", "ought", "i'm", "you're", "he's", "she's", "it's",
    "we're", "they're", "i've", "you've", "we've", "they've", "i'd", "you'd", "he'd",
    "she'd", "we'd", "they'd", "i'll", "you'll", "he'll", "she'll", "we'll", "they'll",
    "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "doesn't",
    "don't", "didn't", "won't", "wouldn't", "shan't", "shouldn't", "can't", "cannot",
    "couldn't", "mustn't", "let's", "that's", "who's", "what's", "here's", "there's",
    "when's", "where's", "why's", "how's", "can", "will", "shall", "may", "might", "must",
    # Conversational fillers & speech disfluencies
    "um", "uh", "like", "just", "well", "actually", "basically", "literally", "totally",
    "really", "kind", "sort", "okay", "yeah", "yep", "nah", "oh", "ah", "huh",
    # Interrogative, relative & locative adverbs
    "when", "where", "why", "how", "whenever", "wherever", "here", "there",
    "somewhere", "anywhere", "nowhere", "everywhere",
    # Focus, degree & connective adverbs
    "even", "only", "almost", "nearly", "quite", "rather", "instead", "perhaps", "maybe",
    # Generic weak verbs
    "get", "got", "getting", "go", "goes", "went", "going", "gone",
    "come", "came", "coming", "see", "saw", "look", "looking", "looked",
    "make", "made", "making", "put", "putting", "take", "took", "taking",
    "give", "gave", "giving", "tell", "told", "telling", "say", "said", "saying",
    "think", "thought", "thinking", "know", "knew", "knowing", "want", "wanted",
    "guess", "guessed", "guessing", "allow", "allows", "allowed", "allowing",
    "consider", "considers", "considered", "considering", "seem", "seems", "seemed", "seeming",
    # Low-information conversational nouns & pronouns
    "thing", "things", "stuff", "way", "bit", "day", "time", "guy", "guys",
    "lot", "lots", "people", "person", "something", "anything", "nothing",
    "everything", "someone", "anyone", "no one", "everyone", "somebody",
    "part", "parts", "side", "sides",
    # Temporal adverbs & time tokens (must not attach to noun phrases)
    "today", "yesterday", "tomorrow", "tonight", "now", "then", "later", "soon",
    "already", "again", "still", "always", "never", "ever", "someday",
    # Weak qualifiers & standalone adjectives
    "much", "more", "most", "good", "bad", "little", "big", "small", "new", "old",
    "very", "too", "also", "somewhat", "one", "two", "first", "other", "another",
    "any", "some", "both", "each", "every", "least", "several", "few", "fewer", "fewest",
})

# Evaluative reaction adjectives (do not fuse into technical compound nouns)
EVALUATIVE_ADJECTIVES = frozenset({
    "incredible", "amazing", "awesome", "great", "insane", "crazy", "huge",
    "massive", "best", "unbelievable", "wonderful", "terrible", "horrible",
    "cool", "nice", "weird", "strange", "wild",
})

# Supporting lexical cues (supporting signals, not exhaustive dictionaries)
TECHNICAL_CUES = frozenset({
    "asus", "rog", "keyboard", "oled", "rtx", "gpu", "cpu", "processor", "display", "laptop", "gaming",
    "screen", "graphics", "resolution", "hz", "hertz", "gb", "ssd", "performance",
    "battery", "zephyrus", "refresh", "intel", "amd", "nvidia", "ryzen", "core",
    "ultra", "chassis", "aluminum", "cooling", "thermal", "watt", "watts", "nits",
    "hdr", "benchmark", "benchmarks", "fps", "frames", "panel", "pixels", "ghz",
    "silicon", "hardware", "software", "bandwidth", "latency", "excavator",
    "bucket", "wheel", "machine", "ton", "tons", "engine", "motor", "megawatt",
    "intelligence", "artificial", "robotics", "quantum", "neural", "network",
    "product", "demo", "device", "feature", "features", "specs", "specification",
})

EMOTIONAL_CUES = frozenset({
    "anxiety", "anxious", "afraid", "fear", "lonely", "alone", "heart", "family",
    "brothers", "sisters", "friendship", "friendships", "grief", "love", "loved",
    "vulnerable", "shame", "healing", "hope", "miss", "loss", "scared", "dream",
    "dreams", "passion", "pain", "tears", "joy", "proud", "pride", "trust",
    "honest", "honesty", "struggle", "struggles", "depressed", "depression",
    "mental", "health", "panic", "attack", "attacks", "connection", "social",
})

CONTRAST_CUES = frozenset({
    "truth", "reality", "paradox", "secret", "difference", "mistake", "change",
    "changed", "opposite", "instead", "rather", "however", "actually", "surprise",
})

# Specific idiomatic multi-word sequences
IDIOMATIC_ACTION_PHRASES = (
    ("changed", "my", "life"),
    ("changed", "our", "lives"),
    ("blew", "my", "mind"),
    ("blown", "away"),
    ("broke", "down"),
    ("fell", "apart"),
    ("turning", "point"),
    ("game", "changer"),
    ("made", "no", "sense"),
    ("all", "of", "sudden"),
    ("make", "a", "difference"),
    ("no", "matter", "what"),
)


# ==============================================================================
# Helper Functions
# ==============================================================================

def clean_token(text: str) -> str:
    """Normalize a token to lowercase alphabetic/numeric characters."""
    normalized = text.strip().lower()
    return re.sub(r"^[^\w]+|[^\w]+$", "", normalized)


def is_numeric_token(token: str) -> bool:
    """Check if token is a number or contains digits (e.g. '5090', '14,000', '120hz', '$500')."""
    raw = token.strip(".,!?:;\"'()[]{}%$€£")
    if not raw:
        return False
    # Pure digits or formatted number (e.g. 14,000 or 3.5)
    if re.fullmatch(r"\d+([.,]\d+)*", raw):
        return True
    # Digits followed by unit (e.g. 120hz, 4k, 60fps, 500nits, 24gb, 5x)
    if re.fullmatch(r"\d+([.,]\d+)*(hz|fps|k|gb|mb|tb|w|kw|mw|nits|x|%|mm|cm|m)?", raw):
        return True
    return False


def is_acronym_or_model(word_text: str) -> bool:
    """Check if word looks like a model prefix or acronym (e.g. 'RTX', 'OLED', 'ASUS', 'M3')."""
    clean = clean_token(word_text)
    if len(clean) < 2:
        return False
    # Uppercase acronym in original text (e.g. RTX, GPU, AI, CPU)
    raw_clean = word_text.strip(".,!?:;\"'()[]{}")
    if raw_clean.isupper() and len(raw_clean) >= 2:
        return True
    # Alphanumeric model code (e.g. M3, i9, R9, PS5, BWE)
    if any(c.isdigit() for c in clean) and any(c.isalpha() for c in clean):
        return True
    return clean in {"rtx", "gtx", "oled", "gpu", "cpu", "amd", "intel", "asus", "ryzen", "geforce", "sony", "apple"}


# ==============================================================================
# Plausible Phrase Candidate Generator
# ==============================================================================

@dataclass(frozen=True)
class PhraseCandidate:
    span: tuple[int, ...]
    tokens: tuple[str, ...]
    pattern: str
    base_score: float
    reasons: tuple[str, ...]


def generate_phrase_candidates(
    words: Sequence[Word],
    word_prominence_row: Sequence | None = None,
) -> list[PhraseCandidate]:
    """Generate multi-word and single-word candidate emphasis spans from caption words.

    Extraction hierarchy:
    1. Multi-word phrases:
       - Hardware / Model numbers: 'RTX 5090', 'Ryzen 9'
       - Magnitude Units: '14,000 tons', '500 nits'
       - Multiplier/Comparative: 'three times faster', 'five times bigger'
       - Idiomatic Verb/Turning Point Phrases: 'changed my life', 'turning point'
       - Adjacent Content Compounds: 'social anxiety', 'artificial intelligence', 'bucket wheel'
    2. Single content words: high-information standalone terms when no compound exists.
    """
    M = len(words)
    if M == 0:
        return []

    tokens = [clean_token(w.text) for w in words]
    raw_texts = [w.text.strip(".,!?:;\"'()[]{}") for w in words]
    candidates: list[PhraseCandidate] = []

    # 1. Structural Pattern: Idiomatic action / turning point phrases (lengths 2-4)
    for idiom in IDIOMATIC_ACTION_PHRASES:
        L = len(idiom)
        for i in range(M - L + 1):
            if tuple(tokens[i : i + L]) == idiom:
                span = tuple(range(i, i + L))
                candidates.append(PhraseCandidate(
                    span=span,
                    tokens=tuple(tokens[i : i + L]),
                    pattern="idiom_action",
                    base_score=11.5,
                    reasons=(f"idiomatic turning point: {' '.join(idiom)}",),
                ))

    # 2. Structural Pattern: Number + Times + Comparative (e.g. 'three times faster')
    for i in range(M - 2):
        tok0, tok1, tok2 = tokens[i], tokens[i + 1], tokens[i + 2]
        is_num = is_numeric_token(tok0) or tok0 in {"two", "three", "four", "five", "ten", "several", "many"}
        if is_num and tok1 in {"times", "x"} and (tok2.endswith("er") or tok2 in {"more", "less", "as", "greater"}):
            span = (i, i + 1, i + 2)
            candidates.append(PhraseCandidate(
                span=span,
                tokens=(tok0, tok1, tok2),
                pattern="quantified_comparative",
                base_score=12.0,
                reasons=("quantified comparative multiplier",),
            ))

    # 3. Structural Pattern: Acronym / Model + Number (e.g. 'RTX 5090', 'Ryzen 9', 'Core Ultra 9')
    for i in range(M - 1):
        if is_acronym_or_model(words[i].text) and (is_numeric_token(tokens[i + 1]) or tokens[i + 1] in {"pro", "max", "ultra", "super", "plus"}):
            # Check for 3-word expansion (e.g. 'Core Ultra 9' or 'RTX 5090 Ti')
            if i + 2 < M and (is_numeric_token(tokens[i + 2]) or tokens[i + 2] in {"ti", "super", "pro", "max", "xt"}):
                span = (i, i + 1, i + 2)
                candidates.append(PhraseCandidate(
                    span=span,
                    tokens=tuple(tokens[i : i + 3]),
                    pattern="hardware_model_3",
                    base_score=13.5,
                    reasons=(f"hardware entity: {' '.join(tokens[i : i + 3])}",),
                ))
            else:
                span = (i, i + 1)
                candidates.append(PhraseCandidate(
                    span=span,
                    tokens=(tokens[i], tokens[i + 1]),
                    pattern="hardware_model_2",
                    base_score=13.0,
                    reasons=(f"hardware model: {tokens[i]} {tokens[i + 1]}",),
                ))

    # 4. Structural Pattern: Number + Unit / Magnitude (e.g. '14,000 tons', '500 nits', '120 hertz', '100 percent')
    MAGNITUDE_UNITS = frozenset({
        "tons", "ton", "nits", "hz", "hertz", "fps", "frames", "percent", "%",
        "thousand", "million", "billion", "gb", "gigabytes", "mb", "tb",
        "watts", "watt", "pixels", "degrees", "seconds", "minutes", "hours", "years",
    })
    for i in range(M - 1):
        tok0, tok1 = tokens[i], tokens[i + 1]
        is_num = is_numeric_token(tok0) or tok0 in {"fourteen", "fifteen", "twenty", "hundred", "thousand", "million"}
        if is_num and (tok1 in MAGNITUDE_UNITS or is_numeric_token(tok1)):
            # Check for 3-word numeric expansion: 'fourteen thousand tons'
            if i + 2 < M and tokens[i + 2] in MAGNITUDE_UNITS:
                span = (i, i + 1, i + 2)
                candidates.append(PhraseCandidate(
                    span=span,
                    tokens=(tok0, tok1, tokens[i + 2]),
                    pattern="numeric_magnitude_3",
                    base_score=12.0,
                    reasons=(f"quantified magnitude: {tok0} {tok1} {tokens[i + 2]}",),
                ))
            else:
                span = (i, i + 1)
                candidates.append(PhraseCandidate(
                    span=span,
                    tokens=(tok0, tok1),
                    pattern="numeric_magnitude_2",
                    base_score=11.5,
                    reasons=(f"quantified magnitude: {tok0} {tok1}",),
                ))

    # 5. Structural Pattern: Adjacent High-Information Content Words (Compounds & Noun-Noun / Domain Pairs)
    for i in range(M - 1):
        tok0, tok1 = tokens[i], tokens[i + 1]
        if not tok0 or not tok1:
            continue
        if tok0 in STOPWORDS or tok1 in STOPWORDS:
            continue
        if len(tok0) < 3 or len(tok1) < 3:
            continue
        # Evaluative adjectives (e.g. 'incredible', 'awesome') should NOT fuse into compound nouns
        if tok0 in EVALUATIVE_ADJECTIVES or tok1 in EVALUATIVE_ADJECTIVES:
            continue
        # Avoid punctuation fragments or trailing apostrophes
        if raw_texts[i].endswith("'s") or raw_texts[i + 1].endswith("'s"):
            continue

        reasons = []
        score = 8.5  # Base for 2 adjacent content words

        # Semantic boosts for recognized domain pairings
        is_emotional = (tok0 in EMOTIONAL_CUES or tok1 in EMOTIONAL_CUES)
        is_technical = (tok0 in TECHNICAL_CUES or tok1 in TECHNICAL_CUES)
        is_contrast = (tok0 in CONTRAST_CUES or tok1 in CONTRAST_CUES)

        if is_emotional:
            score += 2.5
            reasons.append("emotional/psychological compound")
        elif is_technical:
            score += 2.5
            reasons.append("technical/domain compound")
        elif is_contrast:
            score += 2.0
            reasons.append("contrast/reveal compound")
        else:
            reasons.append("cohesive content compound")

        # Expansion check: can this compound form a 3-word noun phrase? (e.g. 'bucket wheel excavator')
        if i + 2 < M:
            tok2 = tokens[i + 2]
            if tok2 and tok2 not in STOPWORDS and tok2 not in EVALUATIVE_ADJECTIVES and len(tok2) >= 3 and not raw_texts[i + 2].endswith("'s"):
                # tok2 must also belong to domain vocabulary to form a genuine 3-word compound
                if tok2 in TECHNICAL_CUES or tok2 in EMOTIONAL_CUES or (is_technical and len(tok2) >= 5):
                    span3 = (i, i + 1, i + 2)
                    candidates.append(PhraseCandidate(
                        span=span3,
                        tokens=(tok0, tok1, tok2),
                        pattern="content_compound_3",
                        base_score=score + 1.5,
                        reasons=(f"3-word domain compound: {tok0} {tok1} {tok2}",),
                    ))

        span2 = (i, i + 1)
        candidates.append(PhraseCandidate(
            span=span2,
            tokens=(tok0, tok1),
            pattern="content_compound_2",
            base_score=score,
            reasons=tuple(reasons),
        ))

    # 6. Single Content Words (Fallback when no multi-word phrase exists)
    for i in range(M):
        tok = tokens[i]
        if not tok:
            continue

        # A unit without a quantity is often a conversational intensifier.
        if tok in {"ton", "tons"} and (i == 0 or not is_numeric_token(tokens[i - 1])):
            continue

        # Check acoustic prominence signal
        is_acoustic_selected = False
        wp_score = 0.0
        if word_prominence_row and i < len(word_prominence_row):
            wp = word_prominence_row[i]
            if getattr(wp, "selected", False) or getattr(wp, "score", 0.0) >= 0.75:
                is_acoustic_selected = True
                wp_score = getattr(wp, "score", 0.8)

        if not is_acoustic_selected:
            if tok in STOPWORDS:
                continue
            if len(tok) < 3 and not is_numeric_token(tok):
                continue
            if raw_texts[i].endswith("'s"):
                continue

        score = 5.0
        reasons = []

        if is_acoustic_selected:
            score += 6.0 + wp_score * 3.0
            reasons.append("acoustically selected focus")

        if is_numeric_token(tok):
            score += 4.5
            reasons.append("quantified number/spec")
        elif tok in TECHNICAL_CUES:
            score += 4.5
            reasons.append("technical domain term")
        elif tok in EMOTIONAL_CUES:
            score += 4.0
            reasons.append("emotional keyword")
        elif tok in EMPHASIS_WORDS or tok in EXCITED_WORDS or tok in SERIOUS_WORDS:
            score += 3.5
            reasons.append("tone emphasis trigger")
        elif len(tok) >= 7 and not tok.endswith("ly"):
            score += 2.0
            reasons.append(f"specific content noun ({len(tok)} chars)")
        elif len(tok) >= 5 and not tok.endswith("ly"):
            score += 1.0
            reasons.append(f"content word ({len(tok)} chars)")
        elif not is_acoustic_selected:
            reasons.append("standard content word")

        candidates.append(PhraseCandidate(
            span=(i,),
            tokens=(tok,),
            pattern="single_word",
            base_score=score,
            reasons=tuple(reasons),
        ))

    return candidates


# ==============================================================================
# Category-Aware Scoring & Modifier Engine
# ==============================================================================

def score_phrase_candidate(
    candidate: PhraseCandidate,
    caption: Caption,
    category: ContentCategory | str | None,
    transcript_frequencies: Counter[str] | None,
    word_prominence_row: Sequence | None,
) -> tuple[float, list[str]]:
    """Score a candidate phrase using structural patterns, category weighting, and acoustic cues."""
    score = candidate.base_score
    reasons = list(candidate.reasons)
    cat_val = category.value if hasattr(category, "value") else str(category or "").lower()

    # 1. Multi-word phrase preference bonus (Requirements 3 & 4)
    if len(candidate.span) >= 2:
        score += 2.0
        reasons.append("multi-word phrase cohesion bonus")

    # 2. Category-Specific Modifiers (Requirement 5)
    if "product" in cat_val or "tech" in cat_val:
        if candidate.pattern.startswith("hardware") or any(t in TECHNICAL_CUES for t in candidate.tokens):
            score += 3.5
            reasons.append("category bonus: product/tech hardware entity")
        elif candidate.pattern.startswith("numeric") or any(is_numeric_token(t) for t in candidate.tokens):
            score += 2.5
            reasons.append("category bonus: tech specification / measurement")
    elif "podcast" in cat_val or "interview" in cat_val or "talking_head" in cat_val:
        if any(t in EMOTIONAL_CUES for t in candidate.tokens) or candidate.pattern == "idiom_action":
            score += 3.5
            reasons.append("category bonus: podcast/interview emotional turning point")
        elif any(t in CONTRAST_CUES for t in candidate.tokens):
            score += 2.0
            reasons.append("category bonus: conversational contrast/reveal")
    elif "educational" in cat_val:
        if candidate.pattern.startswith("numeric") or any(t in TECHNICAL_CUES for t in candidate.tokens):
            score += 3.0
            reasons.append("category bonus: educational concept / scale")
    elif "sports" in cat_val:
        if candidate.pattern.startswith("numeric") or candidate.pattern.startswith("quantified"):
            score += 3.0
            reasons.append("category bonus: sports statistic / metric")
    elif "gaming" in cat_val:
        if candidate.pattern.startswith("hardware") or any(t in EXCITED_WORDS for t in candidate.tokens):
            score += 3.0
            reasons.append("category bonus: gaming excitement / gear")
    elif "cinematic" in cat_val:
        if any(t in EMOTIONAL_CUES or t in SERIOUS_WORDS for t in candidate.tokens):
            score += 3.0
            reasons.append("category bonus: cinematic narrative motif")

    # 3. Transcript-Wide Rarity / Frequency Signals
    if transcript_frequencies:
        freqs = [transcript_frequencies.get(t, 1) for t in candidate.tokens if t not in STOPWORDS]
        if freqs:
            avg_freq = sum(freqs) / len(freqs)
            if avg_freq <= 1.5:
                score += 1.5
                reasons.append("rare in transcript")
            elif avg_freq >= 5.0:
                score -= 2.0
                reasons.append("repeated transcript word penalty")

    # 4. Phrase Landing / Cadence (last words in caption chunk)
    M = len(caption.words)
    if candidate.span[-1] == M - 1:
        score += 0.8
        reasons.append("phrase cadence landing")

    # 5. Acoustic Prominence Signal Integration (Requirement 2)
    if word_prominence_row:
        acoustic_bonuses = []
        for idx in candidate.span:
            if idx < len(word_prominence_row):
                wp = word_prominence_row[idx]
                ac_score = getattr(wp, "acoustic_score", 0.0)
                tot_score = getattr(wp, "score", 0.0)
                if ac_score >= 0.60 or tot_score >= 0.65:
                    acoustic_bonuses.append(ac_score)
        if acoustic_bonuses:
            best_ac = max(acoustic_bonuses)
            bonus = 2.0 + (best_ac - 0.60) * 3.0
            score += bonus
            reasons.append(f"acoustic prominence synergy (+{bonus:.1f})")

    if (("product" in cat_val or "tech" in cat_val)
            and candidate.pattern == "single_word"
            and candidate.tokens[0] not in TECHNICAL_CUES
            and not is_numeric_token(candidate.tokens[0])):
        # Loudness alone should not turn a filler or generic verb into a spec.
        score = min(score, 6.0)
        reasons.append("technical emphasis requires a subject or specification")
    return score, reasons


# ==============================================================================
# Canonical Phrase Prominence Resolution (Single Resolution Point)
# ==============================================================================

@dataclass(frozen=True)
class ResolvedProminence:
    primary_span: tuple[int, ...]
    keyword_spans: tuple[tuple[int, ...], ...]
    prominence_reasons: tuple[str, ...]
    hero_score: float
    hero_reason: str


def resolve_caption_phrase_prominence(
    caption: Caption,
    category: ContentCategory | str | None = None,
    transcript_frequencies: Counter[str] | None = None,
    word_prominence_row: Sequence | None = None,
    *,
    primary_threshold: float = 9.5,
    keyword_threshold: float = 6.5,
) -> ResolvedProminence:
    """Resolve authoritative PRIMARY and KEYWORD spans for a single caption.

    Editorial Restraint:
    - At most ONE primary hero phrase per caption (only if score >= primary_threshold).
    - At most ONE or TWO keyword secondary phrases (score >= keyword_threshold).
    - Many captions legitimately have NO primary phrase (zero forced emphasis).
    """
    if not caption.words:
        return ResolvedProminence((), (), ("empty caption",), 0.0, "empty")

    candidates = generate_phrase_candidates(caption.words, word_prominence_row=word_prominence_row)
    if not candidates:
        return ResolvedProminence((), (), ("no candidate content phrases",), 0.0, "no candidates")

    scored_candidates = []
    for cand in candidates:
        final_score, reasons = score_phrase_candidate(
            cand, caption, category, transcript_frequencies, word_prominence_row,
        )
        scored_candidates.append((final_score, cand, reasons))

    # Sort descending by score, breaking ties by span length (longer phrase preferred), then earlier index
    scored_candidates.sort(key=lambda item: (item[0], len(item[1].span), -item[1].span[0]), reverse=True)

    primary_span: tuple[int, ...] = ()
    hero_score = 0.0
    hero_reason = "quiet explanatory line (no phrase exceeded primary threshold)"
    reasons_out: list[str] = []

    # 1. Select PRIMARY hero phrase (if top candidate meets primary_threshold)
    top_score, top_cand, top_reasons = scored_candidates[0]
    if top_score >= primary_threshold:
        primary_span = top_cand.span
        hero_score = round(top_score, 2)
        hero_reason = f"PRIMARY [{top_cand.pattern}]: {'; '.join(top_reasons)}"
        reasons_out.append(hero_reason)
    else:
        reasons_out.append(f"below primary threshold: best '{' '.join(top_cand.tokens)}' scored {top_score:.1f} < {primary_threshold:.1f}")

    # 2. Select KEYWORD secondary phrase(s) (non-overlapping with primary)
    primary_indices = set(primary_span)
    keyword_spans_list: list[tuple[int, ...]] = []
    used_indices = set(primary_indices)

    for score, cand, cand_reasons in scored_candidates:
        if len(keyword_spans_list) >= 2:
            break
        # Skip if overlaps with already selected words
        if any(idx in used_indices for idx in cand.span):
            continue
        # Only select if score meets keyword threshold
        if score >= keyword_threshold:
            keyword_spans_list.append(cand.span)
            used_indices.update(cand.span)
            reasons_out.append(f"KEYWORD [{cand.pattern}]: {' '.join(cand.tokens)} (score {score:.1f})")

    # Sort keyword spans chronologically by start index
    keyword_spans_list.sort(key=lambda sp: sp[0])
    keyword_spans = tuple(keyword_spans_list)

    return ResolvedProminence(
        primary_span=primary_span,
        keyword_spans=keyword_spans,
        prominence_reasons=tuple(reasons_out),
        hero_score=hero_score,
        hero_reason=hero_reason,
    )


def resolve_phrase_prominence(
    plans: list[CaptionPlan],
    category: ContentCategory | str | None = None,
    frequencies: Counter[str] | None = None,
    word_prominence: Sequence[Sequence] | None = None,
    *,
    primary_threshold: float = 9.5,
    keyword_threshold: float = 6.5,
) -> list[CaptionPlan]:
    """Canonical single-point resolution for phrase prominence across all captions.

    Updates each CaptionPlan with:
    - primary_span: authoritative hero phrase
    - keyword_spans: authoritative secondary phrases
    - dynamic_hero_index: single-word hero for dynamic layout (primary_span[0] if set else None)
    - keyword_indices: backward-compatibility projection (flattened, sorted keyword indices)
    """
    if frequencies is None:
        frequencies = Counter(
            token
            for plan in plans
            for word in plan.caption.words
            if (token := clean_token(word.text))
        )

    resolved_plans: list[CaptionPlan] = []
    for idx, plan in enumerate(plans):
        wp_row = word_prominence[idx] if word_prominence and idx < len(word_prominence) else None
        res = resolve_caption_phrase_prominence(
            plan.caption,
            category=category,
            transcript_frequencies=frequencies,
            word_prominence_row=wp_row,
            primary_threshold=primary_threshold,
            keyword_threshold=keyword_threshold,
        )

        # Backward-compatibility projections
        compat_hero_index = res.primary_span[0] if res.primary_span else None
        compat_keyword_indices = tuple(sorted(
            idx for span in res.keyword_spans for idx in span
        ))
        primary_span = res.primary_span
        hero_score = res.hero_score
        hero_reason = res.hero_reason

        # Preserve progressive reveal opening word highlight if no phrase met primary_threshold
        cat_value = getattr(category, "value", str(category or ""))
        if (not primary_span and getattr(plan, "hero_reason", "") == "opening-word"
                and "tech" not in cat_value and "product" not in cat_value):
            primary_span = (0,)
            compat_hero_index = 0
            hero_reason = "opening-word"
            hero_score = round(max(hero_score, 7.5), 2)
            compat_keyword_indices = tuple(sorted({0, *compat_keyword_indices}))

        resolved_plans.append(replace(
            plan,
            primary_span=primary_span,
            keyword_spans=res.keyword_spans,
            prominence_reasons=res.prominence_reasons,
            dynamic_hero_index=compat_hero_index,
            hero_score=hero_score,
            hero_reason=hero_reason,
            keyword_indices=compat_keyword_indices,
        ))

    if keyword_threshold < float('inf'):
        from ..planning.caption_analysis import select_phrase_keywords
        existing = {i: (p.primary_span or p.keyword_spans[0])[0]
                    for i, p in enumerate(resolved_plans) if p.primary_span or p.keyword_spans}
        selected = select_phrase_keywords([p.caption for p in resolved_plans], selected=existing)
        for i, key in selected.items():
            p = resolved_plans[i]
            if key in p.primary_span or any(key in span for span in p.keyword_spans):
                continue
            spans = tuple(sorted(((key,), *p.keyword_spans)[:2], key=lambda span: span[0]))
            resolved_plans[i] = replace(p, keyword_spans=spans,
                keyword_indices=tuple(sorted(k for span in spans for k in span)),
                prominence_reasons=(*p.prominence_reasons, 'keyword:two-phrase-cadence'))
    return resolved_plans
