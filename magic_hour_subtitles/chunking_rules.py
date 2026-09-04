"""Shared lexical and timing rules used by both caption chunkers."""

from __future__ import annotations

import re

from .models import Word


PAUSE_BREAK_SECONDS = 0.45
PREFERRED_MIN_CAPTION_DURATION = 0.55

AVOID_END_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "to", "of", "in", "for", "with",
    "his", "her", "their", "our", "my", "your", "its", "this", "that",
})

BOUND_PAIRS = frozenset({
    ("kind", "of"),
    ("sort", "of"),
    ("no", "matter"),
    ("more", "than"),
    ("one", "day"),
    ("such", "as"),
})

STRONG_END_RE = re.compile(r"[.!?;][\"')\]]*$")
COMMA_END_RE = re.compile(r",[\"')\]]*$")


def normalize_chunk_token(text: str) -> str:
    """Lowercase a token and remove only surrounding punctuation."""

    return re.sub(r"^[^\w']+|[^\w']+$", "", text.lower())


def pause_after(word: Word, next_word: Word | None) -> float:
    if next_word is None:
        return 0.0
    return max(0.0, next_word.start - word.end)
