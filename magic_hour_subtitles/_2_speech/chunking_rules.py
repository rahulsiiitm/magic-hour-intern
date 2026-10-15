"""Shared lexical and timing rules used by caption chunking (Layer 2 Speech)."""

from __future__ import annotations

import re

from magic_hour_subtitles.core.models import Word


PAUSE_BREAK_SECONDS = 0.45
PREFERRED_MIN_CAPTION_DURATION = 0.55

AVOID_END_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "to", "of", "in", "for", "with",
    "his", "her", "their", "our", "my", "your", "its", "this", "that",
    "on", "at", "by", "from", "as", "than", "into", "about",
})

AVOID_START_WORDS = frozenset({"of", "than", "nor", "at"})

# Function words that open the phrase which follows them. Left dangling at the
# end of a caption block they read as a cut-off thought ("...because" / "you
# must have realized"), even across a hesitation pause.
PHRASE_OPENING_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "so", "because", "if", "than",
    "of", "to", "in", "on", "for", "with", "at", "by", "from", "into", "about", "as",
    "my", "your", "our", "their", "his", "her", "its",
})

BOUND_PAIRS = frozenset({
    ("kind", "of"),
    ("sort", "of"),
    ("no", "matter"),
    ("more", "than"),
    ("one", "day"),
    ("such", "as"),
    ("all", "of"),
    ("each", "of"),
    ("both", "of"),
    ("some", "of"),
    ("none", "of"),
    ("part", "of"),
    ("front", "of"),
    ("out", "of"),
    ("because", "of"),
    ("instead", "of"),
    ("a", "lot"),
    ("lot", "of"),
    ("a", "few"),
    ("a", "little"),
    ("as", "well"),
    ("so", "that"),
    ("in", "order"),
    ("brand", "new"),
})

_NUMERIC_SCALES = frozenset({
    "hundred", "thousand", "million", "billion", "trillion",
    "percent", "hundreds", "thousands", "millions", "billions",
})
_NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety".split()
)


def is_bound_pair(before: str, after: str) -> bool:
    """Return True if (before, after) forms an idiom, prepositional phrase, or numeric unit."""
    b = normalize_chunk_token(before)
    a = normalize_chunk_token(after)
    if (b, a) in BOUND_PAIRS:
        return True
    if (b.isdigit() or b in _NUMBER_WORDS) and a in _NUMERIC_SCALES:
        return True
    if b in _NUMERIC_SCALES and a in _NUMERIC_SCALES:
        return True
    return False


STRONG_END_RE = re.compile(r"[.!?;][\"')\]]*$")
COMMA_END_RE = re.compile(r",[\"')\]]*$")

ABBREVIATIONS: frozenset[str] = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "vs.", "etc.", "e.g.", "i.e.",
})


def is_strong_sentence_end(text: str) -> bool:
    """Return True if text ends a sentence, excluding abbreviations like Mr. or Dr."""
    clean = text.lower().strip().rstrip("\"')]} ")
    if clean in ABBREVIATIONS:
        return False
    return bool(STRONG_END_RE.search(text))


def normalize_chunk_token(text: str) -> str:
    """Lowercase a token and remove only surrounding punctuation."""
    return re.sub(r"^[^\w']+|[^\w']+$", "", text.lower())


def pause_after(word: Word, next_word: Word | None) -> float:
    if next_word is None:
        return 0.0
    return max(0.0, next_word.start - word.end)
