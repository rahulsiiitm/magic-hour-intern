"""Deterministic normalization of aligned transcript word tokens."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Sequence

from .models import Word


KNOWN_ACRONYMS = frozenset({
    "AI",
    "API",
    "CPU",
    "FPS",
    "GPU",
    "GTX",
    "HDD",
    "HDMI",
    "HDR",
    "LCD",
    "LED",
    "LLM",
    "ML",
    "NPU",
    "OLED",
    "RAM",
    "RTX",
    "SDK",
    "SSD",
    "USB",
    "VLM",
    "VRAM",
})

DEFAULT_MAX_ACRONYM_GAP_SECONDS = 0.25
DEFAULT_MIN_TOKEN_CONFIDENCE = 0.45
MIN_ACRONYM_LENGTH = 2
MAX_ACRONYM_LENGTH = 6

_SINGLE_LETTER_RE = re.compile(
    r"^(?P<prefix>[^A-Za-z]*)(?P<letter>[A-Za-z])(?P<suffix>[^A-Za-z]*)$"
)


def normalize_transcript_words(
    words: Sequence[Word],
    *,
    max_acronym_gap_seconds: float = DEFAULT_MAX_ACRONYM_GAP_SECONDS,
    min_token_confidence: float = DEFAULT_MIN_TOKEN_CONFIDENCE,
) -> list[Word]:
    """Merge confidently timed, known acronyms without mutating input words.

    Unknown letter sequences are intentionally retained. Punctuation between
    letters, low-confidence tokens, or a gap above the configured threshold
    prevents a merge.
    """
    if max_acronym_gap_seconds < 0:
        raise ValueError("max_acronym_gap_seconds must be non-negative")
    if not 0.0 <= min_token_confidence <= 1.0:
        raise ValueError("min_token_confidence must be between 0 and 1")

    normalized: list[Word] = []
    index = 0
    while index < len(words):
        match = _single_letter_parts(words[index].text)
        if match is None or words[index].confidence < min_token_confidence:
            normalized.append(words[index])
            index += 1
            continue

        run: list[tuple[Word, re.Match[str]]] = [(words[index], match)]
        for candidate in words[index + 1:index + MAX_ACRONYM_LENGTH]:
            previous_word, previous_match = run[-1]
            candidate_match = _single_letter_parts(candidate.text)
            if (
                candidate_match is None
                or candidate.confidence < min_token_confidence
                or bool(previous_match.group("suffix"))
                or bool(candidate_match.group("prefix"))
                or candidate.start - previous_word.end > max_acronym_gap_seconds
            ):
                break
            run.append((candidate, candidate_match))
            if candidate_match.group("suffix"):
                break

        merge_length = _longest_known_prefix(run)
        if merge_length is None:
            normalized.append(words[index])
            index += 1
            continue

        normalized.append(_merge_acronym(run[:merge_length]))
        index += merge_length

    return normalized


def _single_letter_parts(text: str) -> re.Match[str] | None:
    return _SINGLE_LETTER_RE.fullmatch(text.strip())


def _longest_known_prefix(
    run: list[tuple[Word, re.Match[str]]],
) -> int | None:
    for length in range(len(run), MIN_ACRONYM_LENGTH - 1, -1):
        acronym = "".join(
            match.group("letter") for _, match in run[:length]
        ).upper()
        if acronym in KNOWN_ACRONYMS:
            return length
    return None


def _merge_acronym(run: list[tuple[Word, re.Match[str]]]) -> Word:
    first_word, first_match = run[0]
    last_word, last_match = run[-1]
    acronym = "".join(match.group("letter") for _, match in run).upper()
    alignment_scores = [word.alignment_score for word, _ in run]

    return replace(
        first_word,
        text=first_match.group("prefix") + acronym + last_match.group("suffix"),
        start=first_word.start,
        end=last_word.end,
        confidence=min(word.confidence for word, _ in run),
        asr_start=first_word.asr_start,
        asr_end=last_word.asr_end,
        aligned_start=first_word.aligned_start,
        aligned_end=last_word.aligned_end,
        alignment_score=(
            min(score for score in alignment_scores if score is not None)
            if all(score is not None for score in alignment_scores)
            else None
        ),
    )
