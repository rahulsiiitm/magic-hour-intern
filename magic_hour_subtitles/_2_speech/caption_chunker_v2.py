"""Global phrase-aware caption chunking via candidate generation + dynamic programming.

This is an opt-in alternative to the greedy chunk_words algorithm in
caption_chunker.py.  The existing chunker is unchanged.

Entry point
-----------
phrase_chunk_words(words, *, ...)  ->  list[Caption]

Algorithm
---------
1. **Segment** the full word list into utterances at hard syntactic boundaries:
   strong punctuation (.!?;) or a pause exceeding pause_break_seconds.
2. **Generate** all valid candidate chunks within each utterance (O(n²) pairs).
   A candidate is valid if it respects hard_max_words and display-token join
   constraints (the same join rules as chunk_words / format_display_tokens).
3. **Score** every candidate using weighted linguistic, temporal, and visual
   signals — rewarding natural phrase endings, semantic landing words, and
   balanced spoken cadence while penalizing bad grammatical splits.
4. **Optimise** each utterance with a DP over candidate positions, choosing
   the globally best sequence rather than the locally best next chunk.
5. **Merge** residual micro-captions with the shared merge_micro_captions
   helper from caption_chunker.py (unchanged).

Diagnostics
-----------
Pass diagnostics=True to phrase_chunk_words to receive a list of
ChunkDiagnostics objects alongside the captions:

    captions, diag = phrase_chunk_words(words, diagnostics=True)
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from magic_hour_subtitles.core.models import Caption, Word
from magic_hour_subtitles._3_creative.typography.display_text import format_display_tokens
from magic_hour_subtitles._3_creative.semantics.semantic_rules import EMPHASIS_WORDS
from .caption_chunker import merge_micro_captions
from .chunking_rules import (
    BOUND_PAIRS,
    COMMA_END_RE,
    PAUSE_BREAK_SECONDS,
    STRONG_END_RE,
    normalize_chunk_token,
    pause_after,
)

# ---------------------------------------------------------------------------
# Token classification sets
# ---------------------------------------------------------------------------

_ARTICLES = frozenset({"a", "an", "the"})
_CONJUNCTIONS = frozenset({"and", "or", "but", "either", "neither", "nor"})
_WEAK_PREPS = frozenset({"to", "of", "in", "for", "with", "at", "by", "from", "as"})
_SUBJECT_PRONOUNS = frozenset({
    "i", "we", "he", "she", "they", "you", "it",
    "me", "us", "him", "her", "them",
})
_MODALS_NEG = frozenset({
    "didn't", "doesn't", "don't", "wasn't", "weren't", "isn't", "aren't",
    "hasn't", "haven't", "hadn't", "wouldn't", "couldn't", "shouldn't",
    "can't", "won't", "ain't",
})
_AUXILIARIES = _MODALS_NEG | frozenset({
    "would", "could", "should", "will", "can", "have", "had", "has",
    "is", "was", "were", "am", "are", "do", "does", "did",
    "may", "might", "must", "be", "been", "being",
})
_DETERMINERS = _ARTICLES | frozenset({
    "this", "that", "these", "those",
    "my", "your", "his", "its", "our", "their",
})
_CONNECTORS = frozenset({
    "than", "that", "because", "which", "so", "as", "like", "just", "more",
})
_WEAK_ADVERBS = frozenset({
    "really", "very", "always", "quite", "almost", "too", "also",
})
# Expanded weak-end set: connectors and weak words should not end a caption
_WEAK_END_WORDS = (
    _DETERMINERS
    | _CONJUNCTIONS
    | _WEAK_PREPS
    | _SUBJECT_PRONOUNS
    | _CONNECTORS
    | _WEAK_ADVERBS
    | _AUXILIARIES
)

# Simple suffix heuristics for adjective/noun detection (avoids NLP)
_ADJ_SUFFIXES = re.compile(
    r"(?:ing|ed|ful|ous|ive|al|ic|less|ble|ent|ant|ary|ory|some|like|en|ern|ish)$",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "for",
    "with", "at", "by", "is", "was", "are", "were", "be", "been",
    "have", "had", "has", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "can",
    "i", "we", "he", "she", "they", "you", "it", "me", "us",
    "him", "her", "them", "that", "this", "these", "those",
    "my", "your", "his", "its", "our", "their", "so", "just",
    "not", "no", "if", "as", "on", "up", "out", "also",
})

# Default tunable parameters (portrait overrides applied in phrase_chunk_words)
_PREFERRED_MIN_WORDS = 3
_PREFERRED_MAX_WORDS = 5
_HARD_MAX_WORDS = 8
_PREFERRED_MIN_DURATION = 0.90
_PREFERRED_MAX_DURATION = 2.4
_MIN_DURATION = 0.65
_PAUSE_REWARD_THRESHOLD = 0.20   # pause >= this starts earning reward points

# Portrait-specific overrides
_PORTRAIT_PREFERRED_MAX_WORDS = 4
_PORTRAIT_HARD_MAX_WORDS = 6
_PORTRAIT_PREFERRED_MAX_DURATION = 2.0


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

@dataclass
class ChunkDiagnostics:
    """Per-caption explainability record — only populated when diagnostics=True."""

    text: str
    start: float
    end: float
    word_count: int
    duration: float
    total_score: float
    pause_score: float
    linguistic_score: float
    width_score: float
    penalties: list[str] = field(default_factory=list)
    # (display_text, score) of candidate boundaries considered at the same start
    alternatives: list[tuple[str, float]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _looks_like_noun(text: str) -> bool:
    """Rough heuristic: non-stopword of length >= 3."""
    t = normalize_chunk_token(text)
    if not t or t in _STOPWORDS:
        return False
    return len(t) >= 3


def _looks_like_adjective(text: str) -> bool:
    t = normalize_chunk_token(text)
    if not t or t in _STOPWORDS:
        return False
    return bool(_ADJ_SUFFIXES.search(t))


def _is_content_word(text: str) -> bool:
    token = normalize_chunk_token(text)
    return token not in _STOPWORDS and bool(token)


# ---------------------------------------------------------------------------
# Core scoring
# ---------------------------------------------------------------------------

@dataclass
class _ScoreBreakdown:
    """Internal score components used for diagnostics."""
    pause_score: float = 0.0
    linguistic_score: float = 0.0
    width_score: float = 0.0
    penalties: list[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        return self.pause_score + self.linguistic_score + self.width_score


def _score_chunk(
    chunk: list[Word],
    next_word: Word | None,
    *,
    preferred_min_words: int,
    preferred_max_words: int,
    hard_max_words: int,
    preferred_min_duration: float,
    preferred_max_duration: float,
    min_duration: float,
    pause_break_seconds: float,
    pause_reward_threshold: float,
    measure_width: Callable[[list[Word]], float] | None,
    safe_width: float | None,
) -> _ScoreBreakdown:
    """Score one candidate chunk; higher = more natural spoken beat."""
    bd = _ScoreBreakdown()
    if not chunk:
        return bd

    last = chunk[-1]
    last_norm = normalize_chunk_token(last.text)
    n = len(chunk)
    duration = last.end - chunk[0].start
    pause = pause_after(last, next_word)
    ends_at_hard_boundary = (
        bool(STRONG_END_RE.search(last.text))
        or pause >= pause_break_seconds
    )
    is_single_word_punch = n == 1 and last_norm in EMPHASIS_WORDS

    # -----------------------------------------------------------------------
    # 1. Temporal / pause score
    # -----------------------------------------------------------------------
    if STRONG_END_RE.search(last.text):
        bd.pause_score += 3.0
    elif COMMA_END_RE.search(last.text) and n >= preferred_min_words and duration >= preferred_min_duration:
        bd.pause_score += 1.5

    if pause >= pause_break_seconds:
        bd.pause_score += 2.5
    elif pause >= pause_reward_threshold:
        frac = (pause - pause_reward_threshold) / max(1e-9, pause_break_seconds - pause_reward_threshold)
        bd.pause_score += 2.5 * frac

    # -----------------------------------------------------------------------
    # 2. Base chunk creation overhead
    # -----------------------------------------------------------------------
    bd.linguistic_score -= 1.0

    # -----------------------------------------------------------------------
    # 3. Word count rhythm (preferred: 3-5 words)
    # -----------------------------------------------------------------------
    if 3 <= n <= 5:
        if n == 4:
            bd.linguistic_score += 1.2
        else:
            bd.linguistic_score += 1.0
    elif n == 6:
        bd.linguistic_score += 0.2
    elif n == 7:
        bd.linguistic_score -= 1.2
        bd.penalties.append("len_7w")
    elif n >= 8:
        bd.linguistic_score -= 3.0
        bd.penalties.append(f"len_{n}w")
    elif n == 2:
        if not ends_at_hard_boundary and duration < 1.2:
            bd.linguistic_score -= 1.5
            bd.penalties.append("len_2w")
            has_strong_content = any(
                token in EMPHASIS_WORDS
                or (_is_content_word(word.text) and len(token) >= 4)
                for word in chunk
                if (token := normalize_chunk_token(word.text))
            )
            if last_norm in _WEAK_END_WORDS or not has_strong_content:
                bd.linguistic_score -= 1.5
                bd.penalties.append("weak_2w_fragment")
    elif n == 1:
        if not ends_at_hard_boundary and not is_single_word_punch:
            bd.linguistic_score -= 3.0
            bd.penalties.append("len_1w")

    # -----------------------------------------------------------------------
    # 4. Duration score
    # -----------------------------------------------------------------------
    dur_target = 1.4
    dur_dev = abs(duration - dur_target) / 2.0
    bd.linguistic_score += max(0.0, 0.6 * (1.0 - dur_dev))

    duration_penalty = 0.0
    if duration < min_duration:
        severity = (min_duration - duration) / max(1e-9, min_duration)
        duration_penalty = 2.5 + 2.0 * severity
        bd.penalties.append(f"very_short({duration:.2f}s)")
    elif duration < preferred_min_duration:
        span = max(1e-9, preferred_min_duration - min_duration)
        severity = (preferred_min_duration - duration) / span
        duration_penalty = 0.35 + 0.90 * severity
        bd.penalties.append(f"short({duration:.2f}s)")

    if is_single_word_punch:
        duration_penalty *= 0.35
    bd.linguistic_score -= duration_penalty

    if duration > preferred_max_duration:
        excess = duration - preferred_max_duration
        long_penalty = min(2.0, excess * 0.75)
        bd.linguistic_score -= long_penalty
        bd.penalties.append(f"long({duration:.2f}s)")

    # -----------------------------------------------------------------------
    # 5. Semantic landing score
    # -----------------------------------------------------------------------
    # Reward landing on a genuinely strong semantic / emotional / hero word
    if last_norm not in _WEAK_END_WORDS and not re.match(r"^[iI]$", last.text.strip()):
        is_emphasis = last_norm in EMPHASIS_WORDS
        is_adj_before_noun = (
            next_word is not None
            and _looks_like_adjective(last.text)
            and _looks_like_noun(next_word.text)
        )
        is_strong_content = (
            _is_content_word(last.text)
            and len(last_norm) >= 5
            and not is_adj_before_noun
        )

        if is_emphasis:
            bonus = 1.8 if (3 <= n <= 5) else 1.0
            bd.linguistic_score += bonus
            bd.penalties.append(f"semantic_landing_emphasis({last_norm!r},+{bonus:.1f})")
        elif is_strong_content:
            bonus = 1.0 if (3 <= n <= 5) else 0.5
            bd.linguistic_score += bonus
            bd.penalties.append(f"semantic_landing_content({last_norm!r},+{bonus:.1f})")
        elif not is_adj_before_noun:
            bd.linguistic_score += 0.4

    # -----------------------------------------------------------------------
    # 6. Penalties for weak, dangling, or incomplete endings
    # -----------------------------------------------------------------------
    is_hedge_of = (
        last_norm == "of"
        and len(chunk) >= 2
        and normalize_chunk_token(chunk[-2].text) in {"sort", "kind"}
    )

    if last_norm in _DETERMINERS:
        bd.linguistic_score -= 3.0
        bd.penalties.append(f"determiner_end({last_norm!r})")
    elif last_norm in _CONJUNCTIONS:
        bd.linguistic_score -= 2.5
        bd.penalties.append(f"conjunction_end({last_norm!r})")
    elif last_norm in _WEAK_PREPS and not is_hedge_of:
        bd.linguistic_score -= 1.8
        bd.penalties.append(f"weak_prep_end({last_norm!r})")
    elif last_norm in _SUBJECT_PRONOUNS:
        bd.linguistic_score -= 2.5
        bd.penalties.append(f"pronoun_end({last_norm!r})")
    elif last_norm in _CONNECTORS:
        bd.linguistic_score -= 1.8
        bd.penalties.append(f"connector_end({last_norm!r})")
    elif last_norm in _WEAK_ADVERBS:
        bd.linguistic_score -= 2.2
        bd.penalties.append(f"weak_adverb_end({last_norm!r})")
    elif last_norm in _AUXILIARIES:
        bd.linguistic_score -= 2.0
        bd.penalties.append(f"aux_end({last_norm!r})")

    if (
        duration < preferred_min_duration
        and not ends_at_hard_boundary
        and last_norm in _WEAK_END_WORDS
    ):
        bd.linguistic_score -= 3.0
        bd.penalties.append(f"short_weak_landing({last_norm!r})")

    # Possessive noun ending (e.g. dad's, mom's)
    if last_norm.endswith("'s") and last_norm not in {"it's", "that's", "there's", "here's", "what's", "let's"}:
        bd.linguistic_score -= 2.5
        bd.penalties.append(f"possessive_end({last_norm!r})")

    # -----------------------------------------------------------------------
    # 7. Bound pair splits & syntactic coherence
    # -----------------------------------------------------------------------
    if next_word is not None:
        next_norm = normalize_chunk_token(next_word.text)

        # Bound idioms: kind of, sort of, no matter, etc.
        if (last_norm, next_norm) in BOUND_PAIRS:
            bd.linguistic_score -= 2.5
            bd.penalties.append(f"bound_pair_split({last_norm!r}|{next_norm!r})")

        # Preposition + following noun/determiner/pronoun split
        if last_norm in _WEAK_PREPS and not is_hedge_of and (
            _looks_like_noun(next_word.text)
            or next_norm in _DETERMINERS
            or next_norm in _SUBJECT_PRONOUNS
        ):
            bd.linguistic_score -= 2.0
            bd.penalties.append(f"prep_noun_split({last_norm!r}|{next_norm!r})")

        # Determiner + noun: strong penalty
        if last_norm in _DETERMINERS and _looks_like_noun(next_word.text):
            bd.linguistic_score -= 2.0
            bd.penalties.append(f"det_noun_split({last_norm!r}|{next_norm!r})")

        # Auxiliary / modal + main verb: strong penalty
        if last_norm in _AUXILIARIES and next_norm not in _AUXILIARIES and bool(normalize_chunk_token(next_word.text)):
            bd.linguistic_score -= 2.0
            bd.penalties.append(f"aux_verb_split({last_norm!r}|{next_norm!r})")

        # Adjective + noun: SOFT signal (reduced to -0.4 as requested)
        if _looks_like_adjective(last.text) and _looks_like_noun(next_word.text):
            bd.linguistic_score -= 0.4
            bd.penalties.append(f"adj_noun_split({last_norm!r}|{next_norm!r})")

    # -----------------------------------------------------------------------
    # 8. Width / visual score
    # -----------------------------------------------------------------------
    if measure_width is not None and safe_width is not None and safe_width > 0:
        w = measure_width(chunk)
        ratio = w / safe_width
        if ratio <= 1.0:
            bd.width_score += max(0.0, 1.0 - abs(ratio - 0.85) * 3.0)
        else:
            bd.width_score -= 2.0 * (ratio - 1.0)
            bd.penalties.append(f"width_overflow({ratio:.2f}x)")

    return bd


# ---------------------------------------------------------------------------
# Utterance splitting
# ---------------------------------------------------------------------------

def _split_utterances(
    words: list[Word],
    pause_break_seconds: float,
) -> list[list[Word]]:
    """Split words into utterances at hard boundaries only.

    Hard boundaries:
    - Strong punctuation at end of word (.!?;)
    - Pause >= pause_break_seconds between consecutive words
    """
    if not words:
        return []
    from .chunking_rules import is_utterance_boundary
    utterances: list[list[Word]] = []
    current: list[Word] = []
    for index, word in enumerate(words):
        current.append(word)
        next_word = words[index + 1] if index + 1 < len(words) else None
        pause = pause_after(word, next_word)
        if STRONG_END_RE.search(word.text) or (next_word is not None and (pause >= pause_break_seconds or is_utterance_boundary(word, next_word))):
            utterances.append(current)
            current = []
    if current:
        utterances.append(current)
    return utterances


# ---------------------------------------------------------------------------
# DP over one utterance
# ---------------------------------------------------------------------------

def _dp_chunk_utterance(
    words: list[Word],
    *,
    trailing_next_word: Word | None = None,
    preferred_min_words: int,
    preferred_max_words: int,
    hard_max_words: int,
    preferred_min_duration: float,
    preferred_max_duration: float,
    min_duration: float,
    pause_break_seconds: float,
    pause_reward_threshold: float,
    measure_width: Callable[[list[Word]], float] | None,
    safe_width: float | None,
    line_count: Callable[[Caption], int] | None,
    max_lines: int,
    collect_diagnostics: bool,
) -> tuple[list[Caption], list[ChunkDiagnostics]]:
    """Optimal chunking of one utterance via dynamic programming.

    dp[i] = best total score achievable by chunking words[0:i].
    prev[i] = j such that words[j:i] is the last chunk in the best path to i.
    """
    n = len(words)
    if n == 0:
        return [], []

    display = format_display_tokens([w.text for w in words])

    # valid_split[i] = True iff position i can start a new chunk
    valid_split = [True] * (n + 1)
    for i in range(1, n):
        valid_split[i] = display[i].space_before

    NEG_INF = float("-inf")
    dp: list[float] = [NEG_INF] * (n + 1)
    dp[0] = 0.0
    prev: list[int] = [-1] * (n + 1)
    breakdowns: list[_ScoreBreakdown | None] = [None] * (n + 1)

    for end in range(1, n + 1):
        if not valid_split[end] and end < n:
            continue
        for start in range(max(0, end - hard_max_words), end):
            if not valid_split[start] and start > 0:
                continue
            if dp[start] == NEG_INF:
                continue

            chunk = words[start:end]
            if (
                line_count is not None
                and line_count(Caption(words=list(chunk))) > max_lines
            ):
                continue
            next_word = words[end] if end < n else trailing_next_word
            curr_len = end - start

            bd = _score_chunk(
                chunk,
                next_word,
                preferred_min_words=preferred_min_words,
                preferred_max_words=preferred_max_words,
                hard_max_words=hard_max_words,
                preferred_min_duration=preferred_min_duration,
                preferred_max_duration=preferred_max_duration,
                min_duration=min_duration,
                pause_break_seconds=pause_break_seconds,
                pause_reward_threshold=pause_reward_threshold,
                measure_width=measure_width,
                safe_width=safe_width,
            )
            score = bd.total

            # Cadence & balance between adjacent chunks
            if start > 0:
                prev_start = prev[start]
                if prev_start >= 0:
                    prev_len = start - prev_start
                    imbalance = abs(curr_len - prev_len)
                    if (prev_len >= 7 and curr_len <= 2) or (prev_len <= 2 and curr_len >= 7):
                        score -= 2.0
                    elif imbalance >= 5:
                        score -= 1.0
                    elif 3 <= curr_len <= 5 and 3 <= prev_len <= 5:
                        score += 0.5
                    elif curr_len <= 6 and prev_len <= 6 and imbalance <= 2:
                        score += 0.25

            # Transition bonus
            if next_word is not None and _is_content_word(next_word.text):
                score += 0.20

            candidate_total = dp[start] + score
            if candidate_total > dp[end]:
                dp[end] = candidate_total
                prev[end] = start
                breakdowns[end] = bd

    if dp[n] == NEG_INF:
        chunks = []
        for i in range(0, n, hard_max_words):
            chunks.append(Caption(words=list(words[i:i + hard_max_words])))
        return chunks, []

    # Reconstruct path
    path_ends: list[int] = []
    pos = n
    while pos > 0:
        path_ends.append(pos)
        pos = prev[pos]
    path_ends.reverse()

    captions: list[Caption] = []
    diag_list: list[ChunkDiagnostics] = []
    chunk_start = 0
    for end in path_ends:
        chunk_words_slice = words[chunk_start:end]
        captions.append(Caption(words=list(chunk_words_slice)))

        if collect_diagnostics and breakdowns[end] is not None:
            bd = breakdowns[end]
            diag_list.append(ChunkDiagnostics(
                text=" ".join(w.text for w in chunk_words_slice),
                start=chunk_words_slice[0].start,
                end=chunk_words_slice[-1].end,
                word_count=len(chunk_words_slice),
                duration=chunk_words_slice[-1].end - chunk_words_slice[0].start,
                total_score=bd.total,
                pause_score=bd.pause_score,
                linguistic_score=bd.linguistic_score,
                width_score=bd.width_score,
                penalties=list(bd.penalties),
                alternatives=[],
            ))
        chunk_start = end

    # Diagnostics alternatives
    if collect_diagnostics and diag_list:
        alt_start = 0
        for di, diag in enumerate(diag_list):
            chunk_end = alt_start + diag.word_count
            alts = []
            for alt_end in range(alt_start + 1, min(alt_start + hard_max_words + 1, n + 1)):
                if alt_end == chunk_end:
                    continue
                if not valid_split[alt_end] and alt_end < n:
                    continue
                alt_chunk = words[alt_start:alt_end]
                if (
                    line_count is not None
                    and line_count(Caption(words=list(alt_chunk))) > max_lines
                ):
                    continue
                alt_next = words[alt_end] if alt_end < n else trailing_next_word
                alt_bd = _score_chunk(
                    alt_chunk, alt_next,
                    preferred_min_words=preferred_min_words,
                    preferred_max_words=preferred_max_words,
                    hard_max_words=hard_max_words,
                    preferred_min_duration=preferred_min_duration,
                    preferred_max_duration=preferred_max_duration,
                    min_duration=min_duration,
                    pause_break_seconds=pause_break_seconds,
                    pause_reward_threshold=pause_reward_threshold,
                    measure_width=measure_width,
                    safe_width=safe_width,
                )
                alts.append((" ".join(w.text for w in alt_chunk), round(alt_bd.total, 3)))
            diag.alternatives = sorted(alts, key=lambda x: -x[1])[:3]
            alt_start = chunk_end

    return captions, diag_list


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def phrase_chunk_words(
    words: list[Word],
    *,
    portrait: bool = False,
    measure_width: Callable[[list[Word]], float] | None = None,
    safe_width: float | None = None,
    diagnostics: bool = False,
    preferred_min_words: int | None = None,
    preferred_max_words: int | None = None,
    hard_max_words: int | None = None,
    preferred_min_duration: float = _PREFERRED_MIN_DURATION,
    preferred_max_duration: float | None = None,
    min_duration: float = _MIN_DURATION,
    pause_break_seconds: float = PAUSE_BREAK_SECONDS,
    pause_reward_threshold: float = _PAUSE_REWARD_THRESHOLD,
    line_count: Callable | None = None,
    max_lines: int = 2,
) -> list[Caption] | tuple[list[Caption], list[ChunkDiagnostics]]:
    """Chunk words into captions using global DP phrase-boundary optimisation."""
    if not words:
        return ([], []) if diagnostics else []

    pmn = preferred_min_words if preferred_min_words is not None else _PREFERRED_MIN_WORDS
    pmx = preferred_max_words if preferred_max_words is not None else (
        _PORTRAIT_PREFERRED_MAX_WORDS if portrait else _PREFERRED_MAX_WORDS
    )
    hmx = hard_max_words if hard_max_words is not None else (
        _PORTRAIT_HARD_MAX_WORDS if portrait else _HARD_MAX_WORDS
    )
    pmd = preferred_max_duration if preferred_max_duration is not None else (
        _PORTRAIT_PREFERRED_MAX_DURATION if portrait else _PREFERRED_MAX_DURATION
    )

    # Phase 1: Utterance segmentation
    utterances = _split_utterances(words, pause_break_seconds)

    # Phases 2-4: Per-utterance candidate generation + DP
    all_captions: list[Caption] = []
    all_diag: list[ChunkDiagnostics] = []

    for idx, utterance in enumerate(utterances):
        trailing_word = utterances[idx + 1][0] if idx + 1 < len(utterances) else None
        caps, diag = _dp_chunk_utterance(
            utterance,
            trailing_next_word=trailing_word,
            preferred_min_words=pmn,
            preferred_max_words=pmx,
            hard_max_words=hmx,
            preferred_min_duration=preferred_min_duration,
            preferred_max_duration=pmd,
            min_duration=min_duration,
            pause_break_seconds=pause_break_seconds,
            pause_reward_threshold=pause_reward_threshold,
            measure_width=measure_width,
            safe_width=safe_width,
            line_count=line_count,
            max_lines=max_lines,
            collect_diagnostics=diagnostics,
        )
        all_captions.extend(caps)
        all_diag.extend(diag)

    # Phase 5: Micro-merge residual short captions
    _line_count = line_count if line_count is not None else (lambda c: 1)
    all_captions = merge_micro_captions(
        all_captions,
        line_count=_line_count,
        max_lines=max_lines,
        max_words=hmx,
    )

    return (all_captions, all_diag) if diagnostics else all_captions
