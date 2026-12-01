"""Deterministic natural caption chunking over word-level timestamps."""

from __future__ import annotations

import re

from collections.abc import Callable

from .chunking_rules import (
    AVOID_END_WORDS,
    AVOID_START_WORDS,
    COMMA_END_RE,
    PAUSE_BREAK_SECONDS,
    PREFERRED_MIN_CAPTION_DURATION,
    STRONG_END_RE,
    is_bound_pair,
    is_strong_sentence_end,
    is_utterance_boundary,
    has_speaker_change,
    split_utterances,
    normalize_chunk_token,
)
from magic_hour_subtitles.core.models import Caption, Word
from magic_hour_subtitles._3_creative.typography.display_text import format_display_tokens


TARGET_MIN_WORDS = 3
TARGET_MAX_WORDS = 6
MAX_WORDS = 8
TARGET_MIN_DURATION = 0.8
TARGET_MAX_DURATION = 2.4

PORTRAIT_TARGET_MIN_WORDS = 2
PORTRAIT_TARGET_MAX_WORDS = 5
PORTRAIT_MAX_WORDS = 6
PORTRAIT_TARGET_MAX_DURATION = 2.1
MERGED_MAX_DURATION = 2.4


def chunk_words(
    words: list[Word], *, portrait: bool = False, phrase_polish: bool = False,
) -> list[Caption]:
    """Group words naturally while preserving the original Word objects."""
    if not words:
        return []
    groups = split_utterances(words)
    if len(groups) > 1:
        return [caption for group in groups for caption in chunk_words(
            group, portrait=portrait, phrase_polish=phrase_polish)]

    target_min_words = (
        PORTRAIT_TARGET_MIN_WORDS if portrait else TARGET_MIN_WORDS
    )
    target_max_words = (
        PORTRAIT_TARGET_MAX_WORDS if portrait else TARGET_MAX_WORDS
    )
    max_words = PORTRAIT_MAX_WORDS if portrait else MAX_WORDS
    target_max_duration = (
        PORTRAIT_TARGET_MAX_DURATION if portrait else TARGET_MAX_DURATION
    )
    if phrase_polish:
        target_max_words = 4
        max_words = 6

    captions: list[Caption] = []
    pending: list[Word] = []
    display = format_display_tokens([w.text for w in words]) if phrase_polish else []

    for index, word in enumerate(words):
        pending.append(word)
        next_word = words[index + 1] if index + 1 < len(words) else None
        if phrase_polish and next_word is not None and not display[index + 1].space_before:
            continue  # A split numeric/punctuation token belongs to this word.
        duration = pending[-1].end - pending[0].start
        pause = (
            max(0.0, next_word.start - word.end)
            if next_word is not None
            else 0.0
        )

        is_strong = is_strong_sentence_end(word.text)
        next_is_dialogue = (
            next_word is not None
            and (
                next_word.text.startswith(("-", "–", "—", '"', "“"))
                or (pause >= 0.28 and next_word.text[:1].isupper() and not is_bound_pair(word.text, next_word.text))
            )
        )
        # Acoustic boundaries and speaker turns take precedence over avoiding short captions.
        pause_split = pause > PAUSE_BREAK_SECONDS or next_is_dialogue

        if is_strong or pause_split:
            _emit_all(captions, pending)
        elif (
            COMMA_END_RE.search(word.text)
            and len(pending) >= target_min_words
            and duration >= TARGET_MIN_DURATION
        ):
            _emit_all(captions, pending)
        elif len(pending) >= max_words or duration >= target_max_duration:
            split_at = _best_hard_split(
                pending,
                target_min_words,
                target_max_words,
                max_words,
            )
            if phrase_polish:
                pending_start = index + 1 - len(pending)
                legal = [i for i in range(1, min(len(pending), max_words) + 1)
                         if i == len(pending) or display[pending_start + i].space_before]
                split_at = min(legal, key=lambda i: (abs(i - split_at), i)) if legal else len(pending)
            captions.append(Caption(words=list(pending[:split_at])))
            pending = pending[split_at:]
        elif (
            len(pending) >= target_max_words
            and duration >= TARGET_MIN_DURATION
            and not _avoid_end(word.text)
            and (
                next_word is None
                or (
                    normalize_chunk_token(next_word.text) not in AVOID_START_WORDS
                    and not is_bound_pair(word.text, next_word.text)
                )
            )
        ):
            _emit_all(captions, pending)

    if pending:
        captions.append(Caption(words=list(pending)))

    _rebalance_trailing_single(
        captions,
        max_words=max_words,
        max_duration=target_max_duration,
    )
    return captions


def fit_captions_to_line_limit(
    captions: list[Caption],
    *,
    max_lines: int,
    line_count: Callable[[Caption], int],
) -> list[Caption]:
    """Split only visually overflowing captions, preserving every Word object."""
    fitted: list[Caption] = []
    pending = list(captions)
    while pending:
        caption = pending.pop(0)
        if len(caption.words) <= 1 or line_count(caption) <= max_lines:
            fitted.append(caption)
            continue

        split_at = _best_visual_split(caption, line_count)
        left = Caption(words=list(caption.words[:split_at]))
        right = Caption(words=list(caption.words[split_at:]))
        pending[0:0] = [left, right]
    return fitted


def refine_phrase_boundaries(
    captions: list[Caption], *, portrait: bool, extra_weak_end: tuple[str, ...] | frozenset[str] = (),
) -> list[Caption]:
    """Locally repair hanging connectors without retiming or crossing a pause.

    ``extra_weak_end`` lets a template treat more function words (modals,
    clause-opening pronouns) as poor block endings; words keep their timing.
    """
    result = [Caption(list(c.words)) for c in captions]
    weak_end = AVOID_END_WORDS | {
        "than", "that", "because", "which", "our", "my", "your", "their",
        "is", "was", "were", "had", "have", "would", "could", "so",
        "this", "no", "a", "an", "on", "at", "by", "from",
    } | frozenset(extra_weak_end)
    limit = (PORTRAIT_MAX_WORDS + 1) if portrait else 7
    for index in range(len(result) - 1):
        left, right = result[index:index + 2]
        if not left.words or not right.words:
            continue
        if STRONG_END_RE.search(left.words[-1].text) or right.start - left.end > PAUSE_BREAK_SECONDS:
            continue
        combined = left.words + right.words
        if has_speaker_change(combined):
            continue
        display = format_display_tokens([w.text for w in combined])
        original = len(left.words)
        choices = []
        for split in range(max(2, original - 2), min(len(combined) - 1, original + 2) + 1):
            if not display[split].space_before:
                continue
            a, b = combined[:split], combined[split:]
            if not b or max(len(a), len(b)) > limit:
                continue
            if max(a[-1].end - a[0].start, b[-1].end - b[0].start) > MERGED_MAX_DURATION:
                continue
            if STRONG_END_RE.search(a[-1].text):
                continue  # Existing sentence boundaries are handled by chunk_words.
            before = normalize_chunk_token(a[-1].text)
            after = normalize_chunk_token(b[0].text)
            score = 5 * (before in weak_end) + 8 * is_bound_pair(before, after)
            score += 5 * (after in AVOID_START_WORDS)
            score += 4 * (min(len(a), len(b)) == 1)
            score += 0.3 * abs(len(a) - len(b)) + 0.4 * abs(split - original)
            choices.append((score, split))
        if choices:
            split = min(choices)[1]
            result[index:index + 2] = [Caption(combined[:split]), Caption(combined[split:])]
    return result


# A split part must stay on screen at least this long.
MIN_SPLIT_DISPLAY_SECONDS = .45


def split_long_captions(captions: list[Caption], *, max_words: int, min_part_words: int = 2,
                        min_part_seconds: float | None = None) -> list[Caption]:
    """Split blocks longer than ``max_words`` at their most natural break.

    A break scores higher after punctuation and before a longer pause, and
    lower after a phrase-opening word or inside a bound pair ("kind of").
    Balanced halves are a tie-break. Each part keeps at least
    ``min_part_words`` words and shows for at least ``min_part_seconds``
    (default ``MIN_SPLIT_DISPLAY_SECONDS``). Word objects and timestamps are kept.
    """
    from .chunking_rules import PHRASE_OPENING_WORDS
    shortest = MIN_SPLIT_DISPLAY_SECONDS if min_part_seconds is None else min_part_seconds

    def score(words, split):
        before, after = words[split - 1], words[split]
        pause = max(0.0, after.start - before.end)
        token = normalize_chunk_token(before.text)
        value = 4 * min(pause, .5)
        value += 2 if STRONG_END_RE.search(before.text) else 1 if COMMA_END_RE.search(before.text) else 0
        value -= 3 if token in PHRASE_OPENING_WORDS else 0
        value -= 3 if is_bound_pair(before.text, after.text) else 0
        return value - .05 * abs(len(words) - 2 * split)

    result: list[Caption] = []
    pending = [Caption(list(c.words)) for c in captions]
    while pending:
        caption = pending.pop(0)
        if len(caption.words) <= max_words:
            result.append(caption)
            continue
        words = caption.words
        following = pending[0].start if pending else words[-1].end
        valid = [s for s in range(min_part_words, len(words) - min_part_words + 1)
                 if normalize_chunk_token(words[s - 1].text) not in PHRASE_OPENING_WORDS
                 and not is_bound_pair(words[s - 1].text, words[s].text)
                 and words[s].start - words[0].start >= shortest
                 and following - words[s].start >= shortest]
        if not valid:
            # No clean, readable break: a slightly longer block beats a flash.
            result.append(caption)
            continue
        split = max(valid, key=lambda s: (score(words, s), -s))
        pending[0:0] = [Caption(list(words[:split])), Caption(list(words[split:]))]
    return result


_CLOSING_QUOTES = ('"', "”", "’", "»")
_SENTENCE_BASES = (".", "?", "!", "...", "…", "؟", "۔", "。", "？", "！")
_CLAUSE_ENDS = tuple(base + quote for base in (
    *_SENTENCE_BASES, ",", ";", ":", "،", "؛", "、", "，", "；", "：")
    for quote in ("", *_CLOSING_QUOTES))
_SENTENCE_ENDS = tuple(base + quote for base in _SENTENCE_BASES for quote in ("", *_CLOSING_QUOTES))


def spoken_phrase_ranges(words: list[Word], *, pause_seconds: float = .6) -> list[range]:
    """Sentence/breath groups across visual blocks, preserving word indices."""
    result, start = [], 0
    for index, word in enumerate(words):
        if (is_strong_sentence_end(word.text) or index + 1 == len(words)
                or words[index + 1].start - word.end >= pause_seconds):
            result.append(range(start, index + 1))
            start = index + 1
    return result


# Dotted initialisms ("U.S.A.", "e.g.") end a sentence only before a capital;
# honorifics never do.
_INITIALISM_RE = re.compile(r"^(?:[^\W\d_]\.){2,}$")
_HONORIFICS = frozenset({"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "vs."})
# A clause block shown for less than this (until the next block replaces it
# under the gap-free hold) flashes unreadably; it joins a neighbour instead.
MIN_CLAUSE_DISPLAY_SECONDS = .35
CLAUSE_HOLD_SECONDS = 1.


def _ends_clause(words: list[Word], index: int, ends: tuple[str, ...]) -> bool:
    text = words[index].text.strip()
    if not text.endswith(ends):
        return False
    if text.casefold() in _HONORIFICS:
        return False
    if _INITIALISM_RE.match(text):
        following = words[index + 1].text.strip() if index + 1 < len(words) else ""
        return not following or following[:1].isupper()
    return True


def chunk_clause_char_blocks(words: list[Word], *, min_chars: int, max_chars: int,
                             sentence_only: bool = False) -> list[Caption]:
    """Clause-bounded character-budget blocks (tscaps boundary + limit-by-chars).

    Blocks end after sentence or clause punctuation (tscaps boundary mode
    "clause"; ``sentence_only`` is mode "sentence"). Each clause is then cut
    greedily: grow to ``max_chars`` (characters including single spaces), then
    retreat only as far as needed for the remaining tail to reach ``min_chars``.
    A tail too short on its own joins the current block. Engineering guards
    beyond the reference: dotted abbreviations do not end clauses mid-sentence,
    a cut avoids leaving a phrase-opening word ("the", "and") at a block end
    when another valid cut exists, a clause never ends on a one-word block
    when another cut exists, and a block that would flash for less than
    ``MIN_CLAUSE_DISPLAY_SECONDS`` joins a neighbour within ``max_chars``.
    Word objects and timestamps are unchanged.
    """
    from .chunking_rules import PHRASE_OPENING_WORDS
    groups = split_utterances(words)
    if len(groups) > 1:
        return [caption for group in groups for caption in chunk_clause_char_blocks(
            group, min_chars=min_chars, max_chars=max_chars, sentence_only=sentence_only)]
    ends = _SENTENCE_ENDS if sentence_only else _CLAUSE_ENDS
    clauses, current = [], []
    for index, word in enumerate(words):
        current.append(word)
        next_w = words[index + 1] if index + 1 < len(words) else None
        pause = (next_w.start - word.end) if next_w is not None else 0.0
        dialogue_speaker_turn = next_w is not None and next_w.text.startswith(("-", "–", "—", '"', "“"))
        if (_ends_clause(words, index, ends) or dialogue_speaker_turn or pause >= 1.0
                or (next_w is not None and is_utterance_boundary(word, next_w))):
            clauses.append(current)
            current = []
    if current:
        clauses.append(current)

    def weight(clause, start, end):
        return 0 if end <= start else (end - start - 1) + sum(len(w.text.strip()) for w in clause[start:end])

    captions = []
    for clause in clauses:
        n, start = len(clause), 0
        while start < n:
            high = start + 1
            while high < n and weight(clause, start, high + 1) <= max_chars:
                high += 1
            if high == n:
                end = n
            else:
                low = start + 1
                while low <= high and weight(clause, start, low) < min_chars:
                    low += 1
                if low > high:
                    end = high
                else:
                    # Without boundary scores the last valid cut wins.
                    valid = [k for k in range(low, high + 1) if weight(clause, k, n) >= min_chars]
                    # Never strand a clause's last word ("…to say | goodbye.").
                    valid = [k for k in valid if n - k != 1] or valid
                    strong = [k for k in valid
                              if normalize_chunk_token(clause[k - 1].text) not in PHRASE_OPENING_WORDS]
                    end = (strong or valid)[-1] if valid else n
            captions.append(Caption(list(clause[start:end])))
            start = end
    return _merge_flashing_clause_blocks(captions, max_chars)


def _merge_flashing_clause_blocks(captions: list[Caption], max_chars: int, *,
                                  min_seconds: float = MIN_CLAUSE_DISPLAY_SECONDS,
                                  keep_sentences: bool = False) -> list[Caption]:
    """Join blocks that the next block would replace almost immediately.

    ``min_seconds`` is the shortest display a block keeps on its own.
    ``keep_sentences`` never joins across a sentence end.
    """
    def chars(block_words):
        return len(block_words) - 1 + sum(len(w.text.strip()) for w in block_words)

    def joinable(left):
        return not (keep_sentences and is_strong_sentence_end(left[-1].text))

    blocks = [list(c.words) for c in captions if c.words]
    index = 0
    while index < len(blocks):
        block = blocks[index]
        nxt = blocks[index + 1] if index + 1 < len(blocks) else None
        held = nxt is not None and nxt[0].start - block[-1].end <= CLAUSE_HOLD_SECONDS
        if not held or nxt[0].start - block[0].start >= min_seconds:
            index += 1
            continue
        pause_to_next = nxt[0].start - block[-1].end
        if (pause_to_next >= 0.25 or is_utterance_boundary(block[-1], nxt[0])
                or has_speaker_change(block + nxt)):
            index += 1
            continue
        if joinable(block) and chars(block + nxt) <= max_chars:
            blocks[index:index + 2] = [block + nxt]
            continue
        previous = blocks[index - 1] if index else None
        if (previous is not None and joinable(previous)
                and block[0].start - previous[-1].end <= CLAUSE_HOLD_SECONDS
                and not is_utterance_boundary(previous[-1], block[0])
                and not has_speaker_change(previous + block)
                and chars(previous + block) <= max_chars):
            blocks[index - 1:index + 1] = [previous + block]
            index -= 1
            continue
        # Neither complete phrase fits. Carry a prefix of the next phrase
        # into this block, preserving word clocks and the hard character cap.
        # Its remaining words must start late enough to give a readable hold.
        prefix = next((k for k in range(1, len(nxt))
                       if nxt[k].start - block[0].start >= min_seconds
                       and chars(block + nxt[:k]) <= max_chars), None) if joinable(block) else None
        if prefix is not None:
            blocks[index:index + 2] = [block + nxt[:prefix], nxt[prefix:]]
        index += 1
    return [Caption(b) for b in blocks]


def release_hanging_words(
    captions: list[Caption],
    *,
    line_count: Callable[[Caption], int],
    max_lines: int,
    max_words: int,
) -> list[Caption]:
    """Move phrase-opening words that dangle at a block end into the next block.

    Runs after visual line fitting, so it sees the final segmentation. A block
    ending in e.g. "because" or "for" (without punctuation) hands that word
    to the following block when the result still fits its rows and word
    budget and the source block keeps at least one word. Word objects and
    timestamps are unchanged; each word still reveals at its own onset.
    """
    from .chunking_rules import PHRASE_OPENING_WORDS

    result = [Caption(list(c.words)) for c in captions]
    for index in range(len(result) - 1):
        left, right = result[index], result[index + 1]
        moved = 0
        while (len(left.words) - moved > 1 and moved < 2
               and normalize_chunk_token(left.words[-1 - moved].text) in PHRASE_OPENING_WORDS
               and not STRONG_END_RE.search(left.words[-1 - moved].text)
               and not COMMA_END_RE.search(left.words[-1 - moved].text)):
            moved += 1
        if not moved:
            continue
        receiving = Caption(left.words[-moved:] + right.words)
        if (has_speaker_change(receiving.words) or len(receiving.words) > max_words
                or line_count(receiving) > max_lines):
            continue
        result[index:index + 2] = [Caption(left.words[:-moved]), receiving]
    return result


def merge_micro_captions(
    captions: list[Caption],
    *,
    line_count: Callable[[Caption], int],
    max_lines: int = 2,
    max_words: int = PORTRAIT_MAX_WORDS,
    max_duration: float = MERGED_MAX_DURATION,
) -> list[Caption]:
    """Merge flashing captions only when an adjacent visual phrase stays safe."""
    merged = [Caption(words=list(caption.words)) for caption in captions]
    while True:
        changed = False
        for index, caption in enumerate(merged):
            if caption.end - caption.start >= PREFERRED_MIN_CAPTION_DURATION:
                continue

            candidates: list[tuple[tuple[float, ...], int, Caption]] = []
            if index > 0:
                previous = merged[index - 1]
                combined = Caption(words=[*previous.words, *caption.words])
                if _safe_micro_merge(
                    previous,
                    caption,
                    combined,
                    line_count=line_count,
                    max_lines=max_lines,
                    max_words=max_words,
                    max_duration=max_duration,
                ):
                    pause = max(0.0, caption.start - previous.end)
                    balance = abs(len(previous.words) - len(caption.words))
                    candidates.append(((pause, balance, 1.0), -1, combined))
            if index + 1 < len(merged):
                following = merged[index + 1]
                combined = Caption(words=[*caption.words, *following.words])
                if _safe_micro_merge(
                    caption,
                    following,
                    combined,
                    line_count=line_count,
                    max_lines=max_lines,
                    max_words=max_words,
                    max_duration=max_duration,
                ):
                    pause = max(0.0, following.start - caption.end)
                    balance = abs(len(following.words) - len(caption.words))
                    candidates.append(((pause, balance, 0.0), 1, combined))

            if not candidates:
                continue
            _score, direction, combined = min(candidates)
            if direction < 0:
                merged[index - 1:index + 1] = [combined]
            else:
                merged[index:index + 2] = [combined]
            changed = True
            break
        if not changed:
            return merged


def _safe_micro_merge(
    left: Caption,
    right: Caption,
    combined: Caption,
    *,
    line_count: Callable[[Caption], int],
    max_lines: int,
    max_words: int,
    max_duration: float,
) -> bool:
    if not left.words or not right.words:
        return False
    if STRONG_END_RE.search(left.words[-1].text):
        return False
    pause = right.start - left.end
    if is_utterance_boundary(left.words[-1], right.words[0]) or has_speaker_change(combined.words):
        return False
    if pause > PAUSE_BREAK_SECONDS:
        return False
    if right.words[0].text.startswith(("-", "–", "—", '"', "“")):
        return False
    if pause >= 0.25 and right.words[0].text[:1].isupper() and not is_bound_pair(left.words[-1].text, right.words[0].text):
        return False
    if len(combined.words) > max_words:
        return False
    if combined.end - combined.start > max_duration:
        return False
    return line_count(combined) <= max_lines


def _best_visual_split(
    caption: Caption,
    line_count: Callable[[Caption], int],
) -> int:
    candidates: list[tuple[tuple[float, ...], int]] = []
    midpoint = len(caption.words) / 2
    for split_at in range(1, len(caption.words)):
        left = Caption(words=list(caption.words[:split_at]))
        right = Caption(words=list(caption.words[split_at:]))
        left_lines = line_count(left)
        right_lines = line_count(right)
        awkward_end = 1.0 if _avoid_end(left.words[-1].text) else 0.0
        candidates.append((
            (
                float(max(left_lines, right_lines)),
                awkward_end,
                float(left_lines + right_lines),
                abs(split_at - midpoint),
            ),
            split_at,
        ))
    return min(candidates)[1]


def _emit_all(captions: list[Caption], pending: list[Word]) -> None:
    if pending:
        captions.append(Caption(words=list(pending)))
        pending.clear()


def _best_hard_split(
    words: list[Word],
    target_min_words: int,
    target_max_words: int,
    max_words: int,
) -> int:
    upper = min(target_max_words, len(words))
    for split_at in range(upper, target_min_words - 1, -1):
        if not _avoid_end(words[split_at - 1].text):
            return split_at
    return min(max_words, len(words))


def _rebalance_trailing_single(
    captions: list[Caption],
    *,
    max_words: int,
    max_duration: float,
) -> None:
    i = len(captions) - 1
    while i > 0:
        trailing = captions[i]
        if len(trailing.words) == 1:
            previous = captions[i - 1]
            boundary_pause = trailing.start - previous.end
            if (
                not is_strong_sentence_end(previous.words[-1].text)
                and boundary_pause <= PAUSE_BREAK_SECONDS
            ):
                combined_count = len(previous.words) + 1
                combined_duration = trailing.end - previous.start
                if combined_count <= max_words and combined_duration <= max_duration + 0.4:
                    previous.words.append(trailing.words[0])
                    captions.pop(i)
        i -= 1


def _avoid_end(text: str) -> bool:
    normalized = normalize_chunk_token(text)
    return normalized in AVOID_END_WORDS
