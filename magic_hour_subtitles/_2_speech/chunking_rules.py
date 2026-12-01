"""Shared lexical and timing rules used by caption chunking (Layer 2 Speech)."""

from __future__ import annotations

import re

from magic_hour_subtitles.core.models import Word


PAUSE_BREAK_SECONDS = 0.45
PREFERRED_MIN_CAPTION_DURATION = 0.55


def has_speaker_change(words: list[Word]) -> bool:
    """Whether a span contains contradictory known speaker labels."""
    return len({w.speaker_id for w in words if w.speaker_id is not None}) > 1


def is_utterance_boundary(before: Word, after: Word) -> bool:
    """Evidence that caption merging must not cross this word boundary.

    Speaker labels are authoritative when supplied. With no diarization,
    explicit dialogue markers are conservative boundaries, not a claim to
    identify an unseen speaker.
    """
    if before.speaker_id is not None and after.speaker_id is not None and before.speaker_id != after.speaker_id:
        return True
    marker = re.match(r'^(?:[-–—](?:\s|$)|["“])', after.text)
    return bool(marker)


def split_utterances(words: list[Word], boundary_times=(), *,
                     min_cut_group_seconds: float = None) -> list[list[Word]]:
    """Partition word order at utterances and cuts, assigning straddlers by midpoint.

    A cut only splits a sentence when the clause fragments it leaves on both
    sides stay readable: a fragment shorter than MIN_CUT_GROUP_SECONDS (the
    words after the last clause mark before the cut, or up to the first one
    after it) joins across the cut. Fast edits such as trailers otherwise
    flash one-word captions. Utterance boundaries and a cut right after clause
    punctuation always split. ``min_cut_group_seconds`` overrides that
    minimum; 0 splits at every cut.
    """
    shortest = MIN_CUT_GROUP_SECONDS if min_cut_group_seconds is None else min_cut_group_seconds
    from bisect import bisect_right
    cuts = sorted(boundary_times)
    groups, cut_only = [], []
    last_speaker = None
    for word in words:
        utterance = bool(groups) and is_utterance_boundary(groups[-1][-1], word)
        # Unknown words do not erase the preceding known voice. Otherwise
        # A / unknown / B can form a caption containing both speakers.
        utterance = utterance or (last_speaker is not None and word.speaker_id is not None
                                  and last_speaker != word.speaker_id)
        crossed = bool(groups) and (bisect_right(cuts, (groups[-1][-1].start + groups[-1][-1].end) / 2)
                                    != bisect_right(cuts, (word.start + word.end) / 2))
        if not groups or utterance or crossed:
            if groups:
                cut_only.append(not utterance and not _ends_clause(groups[-1][-1]))
            groups.append([])
        groups[-1].append(word)
        if utterance:
            last_speaker = None
        if word.speaker_id is not None:
            last_speaker = word.speaker_id
    index = 0
    while index < len(cut_only):
        left, right = groups[index], groups[index + 1]
        if (cut_only[index] and not has_speaker_change(left + right)
                and min(_span(_tail_fragment(left)), _span(_head_fragment(right))) < shortest):
            groups[index:index + 2] = [left + right]
            del cut_only[index]
            index = max(0, index - 1)
            continue
        index += 1
    return groups


MIN_CUT_GROUP_SECONDS = 0.8
SENTENCE_MARKS = (".", "?", "!")
CLAUSE_MARKS = (*SENTENCE_MARKS, ",", ";", ":")


def _span(words: list[Word]) -> float:
    return words[-1].end - words[0].start


def _ends_clause(word: Word, marks=CLAUSE_MARKS) -> bool:
    return word.text.rstrip("\"”’')").endswith(marks)


def _tail_fragment(words: list[Word]) -> list[Word]:
    """Words after the last clause mark (the piece a cut would strand)."""
    for index in range(len(words) - 2, -1, -1):
        if _ends_clause(words[index]):
            return words[index + 1:]
    return words


def _head_fragment(words: list[Word]) -> list[Word]:
    """Words up to and including the first clause mark."""
    for index, word in enumerate(words):
        if _ends_clause(word):
            return words[:index + 1]
    return words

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
