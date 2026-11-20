"""Deterministic normalization of aligned transcript word tokens."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Sequence

from .acronyms import KNOWN_ACRONYMS
from .chunking_rules import PHRASE_OPENING_WORDS, normalize_chunk_token
from magic_hour_subtitles.core.models import Word
    
DEFAULT_MAX_ACRONYM_GAP_SECONDS = 0.25
DEFAULT_MIN_TOKEN_CONFIDENCE = 0.45
MIN_ACRONYM_LENGTH = 2
MAX_ACRONYM_LENGTH = 6


def normalize_sentence_case(words: Sequence[Word]) -> list[Word]:
    """Correct English sentence starts and I without recasing names/brands.

    A caption/line break alone is never a sentence boundary. Preserve lexical
    content, token count, timing and speaker provenance.
    """
    result = []
    sentence_start = True
    previous = None
    for word in words:
        text = re.sub(r"\bi(?=(?:['’](?:m|d|ll|ve)\b)|\b)", "I", word.text)
        turn = previous is not None and previous.speaker_id is not None and word.speaker_id is not None and previous.speaker_id != word.speaker_id
        if sentence_start or turn:
            text = re.sub(r"[A-Za-z]", lambda m: m.group().upper(), text, count=1)
        result.append(replace(word, text=text) if text != word.text else word)
        abbreviation = re.search(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St)\.$|(?:\b[A-Za-z]\.){2,}$", text, re.I)
        sentence_start = bool(re.search(r"[.!?][\"'’”)]*$", text)) and not abbreviation
        previous = word
    return result

LYRIC_MIN_WORDS = 20
# Whisper punctuates speech but often returns sung lyrics with no marks at all,
# capitalizing each lyric line instead ("to say goodbye Remember me Though I").
LYRIC_MAX_PUNCTUATION_RATIO = 1 / 40
LYRIC_LINE_PAUSE_SECONDS = 1.
# A few marks (chant commas, a hallucinated "We'll be right back.") must not
# hide lyrics: everyday words that are never names, capitalized after an
# unpunctuated word, also open lyric lines. At least this many, and this share
# of the words, make a transcript lyrics. On 22 cached transcripts
# (2026-11-19): songs 12-20 (7-12% of words), a recited poem 4 (7%), every
# punctuated speech clip none.
LYRIC_LINE_OPENERS = PHRASE_OPENING_WORDS | frozenset("""
you we they he she it me us them this that these those there here then now when where what whatever
whenever who why how which while nobody somebody someone everybody everyone anybody nothing something
everything oh ooh yeah hey no not never all every just got gonna can could will would should do don't
is was are were let let's""".split())
LYRIC_MIN_OPENER_STARTS = 3
LYRIC_MIN_OPENER_SHARE = .03
_CLAUSE_END_RE = re.compile(r"[.,!?;:][\"'’”)]*$")


def _capitalized_line_starts(words: Sequence[Word]) -> list[int]:
    """Indices of capitalized words other than the pronoun "I"."""
    return [i for i in range(1, len(words)) if re.match(r"[\"“(]?[A-Z]", words[i].text)
            and not re.match(r"I(?:['’]\w+)?\b", words[i].text)]


def _opens_lyric_line(words: Sequence[Word], index: int) -> bool:
    """An everyday word, capitalized after an unpunctuated word, not opening a title ("On Purpose")."""
    following = words[index + 1].text if index + 1 < len(words) else ""
    title_run = (bool(re.match(r"[\"“(]?[A-Z]", following))
                 and not re.match(r"I(?:['’]\w+)?\b", following))
    return (not _CLAUSE_END_RE.search(words[index - 1].text)
            and normalize_chunk_token(words[index].text) in LYRIC_LINE_OPENERS
            and not title_run)


def is_lyric_transcript(words: Sequence[Word]) -> bool:
    """Whether ``words`` are sung or recited lines whose capitals mark line starts."""
    words = list(words)
    starts = _capitalized_line_starts(words)
    if len(words) < LYRIC_MIN_WORDS or not starts:
        return False
    marked = sum(bool(re.search(r"[.,!?;:]", w.text)) for w in words)
    if marked <= len(words) * LYRIC_MAX_PUNCTUATION_RATIO:
        return True
    openers = sum(_opens_lyric_line(words, i) for i in starts)
    return openers >= LYRIC_MIN_OPENER_STARTS and openers >= LYRIC_MIN_OPENER_SHARE * len(words)


def punctuate_lyric_lines(words: Sequence[Word]) -> list[Word]:
    """End unpunctuated lyric lines so captions break at them.

    Applies only to lyrics (``is_lyric_transcript``): a capitalized word
    other than "I" closes the previous line, as does a pause of
    LYRIC_LINE_PAUSE_SECONDS or the last word. Timing, token count and
    provenance are unchanged; punctuated speech is returned as is.
    """
    words = list(words)
    if not is_lyric_transcript(words):
        return words
    starts = set(_capitalized_line_starts(words))
    result = []
    for i, word in enumerate(words):
        last = i + 1 == len(words)
        ends = last or i + 1 in starts or words[i + 1].start - word.end >= LYRIC_LINE_PAUSE_SECONDS
        if ends and not re.search(r"[.,!?;:][\"'’”)]*$", word.text):
            word = replace(word, text=word.text + ".")
        result.append(word)
    return result


_SINGLE_LETTER_RE = re.compile(
    r"^(?P<prefix>[^A-Za-z]*)(?P<letter>[A-Za-z])(?P<suffix>[^A-Za-z]*)$"
)

_COMMA_THOUSAND_RE = re.compile(r"^,[0-9]{3}(?=[.,!?;:]*$|[.,!?;:])")
_DIGITS_WITH_COMMA_END_RE = re.compile(r"^[+-]?[$£€]?[0-9]+,$")
_THREE_DIGITS_RE = re.compile(r"^[0-9]{3}(?=[.,!?;:]*$|[.,!?;:])")
_DECIMAL_START_RE = re.compile(r"^\.[0-9]+(?=[.,!?;:]*$|[.,!?;:])")
_DIGITS_WITH_DOT_END_RE = re.compile(r"^[+-]?[$£€]?[0-9]+\.$")
_DIGITS_RE = re.compile(r"^[+-]?[$£€]?[0-9]+(?:,[0-9]{3})*$")
_CURRENCY_ONLY_RE = re.compile(r"^[$£€]$")


def normalize_numeric_words(
    words: Sequence[Word],
    *,
    max_numeric_gap_seconds: float = 0.5,
) -> list[Word]:
    """Merge fragmented ASR numeric tokens into unified Word tokens.

    Preserves raw ASR provenance (asr_start, asr_end) and outer timestamps.
    Handles common Whisper BPE tokenization splits such as:
      - '14' + ',000' -> '14,000'
      - '14,' + '000' -> '14,000'
      - '1' + ',000' + ',000' -> '1,000,000'
      - '3' + '.14' or '3.' + '14' -> '3.14'
      - '$' + '50' -> '$50'
    """
    if not words:
        return []

    normalized: list[Word] = []
    index = 0
    while index < len(words):
        current = words[index]
        while index + 1 < len(words):
            following = words[index + 1]
            if current.speaker_id is not None and following.speaker_id is not None and current.speaker_id != following.speaker_id:
                break
            if following.start - current.end > max_numeric_gap_seconds:
                break
            merged_text = _try_merge_numeric_tokens(current.text, following.text)
            if merged_text is None:
                break
            current = _merge_numeric_pair(current, following, merged_text)
            index += 1
        normalized.append(current)
        index += 1

    return normalized


def _try_merge_numeric_tokens(t1: str, t2: str) -> str | None:
    if _DIGITS_RE.match(t1) and _COMMA_THOUSAND_RE.match(t2):
        return t1 + t2
    if _DIGITS_WITH_COMMA_END_RE.match(t1) and _THREE_DIGITS_RE.match(t2):
        return t1 + t2
    if _DIGITS_RE.match(t1) and _DECIMAL_START_RE.match(t2):
        return t1 + t2
    if _DIGITS_WITH_DOT_END_RE.match(t1) and _DIGITS_RE.match(t2):
        return t1 + t2
    if _CURRENCY_ONLY_RE.match(t1) and (_DIGITS_RE.match(t2) or _COMMA_THOUSAND_RE.match(t2)):
        return t1 + t2
    return None


def _merge_numeric_pair(first: Word, second: Word, merged_text: str) -> Word:
    asr_start = first.asr_start if first.asr_start is not None else first.start
    asr_end = second.asr_end if second.asr_end is not None else second.end
    aligned_start = first.aligned_start if first.aligned_start is not None else None
    aligned_end = second.aligned_end if second.aligned_end is not None else None
    alignment_score = None
    if first.alignment_score is not None and second.alignment_score is not None:
        alignment_score = min(first.alignment_score, second.alignment_score)
    elif first.alignment_score is not None:
        alignment_score = first.alignment_score
    elif second.alignment_score is not None:
        alignment_score = second.alignment_score

    return replace(
        first,
        text=merged_text,
        start=first.start,
        end=second.end,
        confidence=min(first.confidence, second.confidence),
        asr_start=asr_start,
        asr_end=asr_end,
        aligned_start=aligned_start,
        aligned_end=aligned_end,
        alignment_score=alignment_score,
        alignment_source=(
            first.alignment_source
            if first.alignment_source == second.alignment_source
            else "asr"
        ),
    )


def normalize_transcript_words(
    words: Sequence[Word],
    *,
    max_acronym_gap_seconds: float = DEFAULT_MAX_ACRONYM_GAP_SECONDS,
    min_token_confidence: float = DEFAULT_MIN_TOKEN_CONFIDENCE,
) -> list[Word]:
    """Merge confidently timed acronyms and numeric tokens without mutating input words.

    Unknown letter sequences are intentionally retained. Punctuation between
    letters, low-confidence tokens, or a gap above the configured threshold
    prevents a merge.
    """
    if max_acronym_gap_seconds < 0:
        raise ValueError("max_acronym_gap_seconds must be non-negative")
    if not 0.0 <= min_token_confidence <= 1.0:
        raise ValueError("min_token_confidence must be between 0 and 1")

    words = normalize_numeric_words(words)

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
                or (previous_word.speaker_id is not None and candidate.speaker_id is not None
                    and previous_word.speaker_id != candidate.speaker_id)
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
