"""Typing reveal: a caption types on letter by letter.

A template opts in with ``CaptionTemplateSpec.typing_reveal``. Placement, line
breaks and block timing stay the layout's; this pass rebuilds each block's
states so that its letters appear in speech order. Each word's letters are
spread over its spoken time and the newest letter fades in over one frame.
A word that would leave the finished caption less than
``finished_hold_seconds`` on screen types faster, never before it is spoken.
Words alternate between the preset's font and ``bold_font_key``. VEED's grey
bar behind the newest letter was removed after founder review (2026-11-11:
too distracting); saved plans that sealed it still replay it.

Measured frame by frame on a VEED export of
``assets/inputs/extreme_sports_adrenaline_montage.mp4`` (720x1280, 47 px type).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import floor

from magic_hour_subtitles.core.models import StyleConfig, SubtitleState


@dataclass(frozen=True)
class TypingReveal:
    bold_font_key: str
    fade_opacity: float = .5  # the newest letter's opacity on its first frame
    # How long the finished caption should stay before it leaves, and the most
    # letters a frame that faster typing may land to get there.
    finished_hold_seconds: float = .25
    max_letters_per_frame: int = 3


@dataclass(frozen=True)
class _Letter:
    time: float
    word: int
    count: int  # letters of the word visible once this one has landed


def apply_typing_reveal(states: list[SubtitleState], style: StyleConfig, typing: TypingReveal,
                        fps: float) -> list[SubtitleState]:
    """Every block rebuilt as typing states; empty states are kept as they are."""
    frame = 1 / max(1., min(30., fps))
    blocks: dict[tuple, list[SubtitleState]] = {}
    result = []
    for state in sorted(states, key=lambda s: s.start):
        if state.rendered_words:
            blocks.setdefault(min(map(_word_key, state.rendered_words)), []).append(state)
        else:
            result.append(state)
    for shown in blocks.values():
        result.extend(_typed_block(shown, style, typing, frame))
    return sorted(result, key=lambda s: s.start)


def _word_key(word) -> tuple[float, str]:
    return round(word.aligned_start, 3), word.text


def _weighted_words(words, style, typing):
    """The block's words in speech order, alternating weights, each line re-centred on its new widths."""
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, measure_word
    bold = str(FONT_REGISTRY[typing.bold_font_key].path)

    def width(word, path):
        run = measure_word(style, word.text, word.font_role, word.scale, path)
        return min(0, run.bbox[0]) + max(run.advance, run.bbox[2])

    spoken = sorted(words, key=_word_key)
    paths = {_word_key(w): (bold if i % 2 else style.font_path) for i, w in enumerate(spoken)}
    placed = {}
    for y in {w.y for w in words}:
        line = sorted((w for w in words if w.y == y), key=lambda w: w.x)
        gaps = [(b.x - width(b, style.font_path) / 2) - (a.x + width(a, style.font_path) / 2)
                for a, b in zip(line, line[1:])]
        widths = [width(w, paths[_word_key(w)]) for w in line]
        centre = ((line[0].x - width(line[0], style.font_path) / 2)
                  + (line[-1].x + width(line[-1], style.font_path) / 2)) / 2
        x = centre - (sum(widths) + sum(gaps)) / 2
        for i, (word, wide) in enumerate(zip(line, widths)):
            placed[_word_key(word)] = round(x + wide / 2)
            x += wide + (gaps[i] if i < len(gaps) else 0)
    return [replace(w, x=placed[_word_key(w)], resolved_font_path=paths[_word_key(w)], opacity=1., y_offset=0,
                    visible_characters=None) for w in spoken]


def _letters(words, block_start, block_end, typing, frame):
    """Each letter's landing time: a word's letters spread over its spoken time, on the frame grid.

    Letters that would land too late for the finished hold land sooner, at most
    ``max_letters_per_frame`` a frame and never before their word starts; none
    lands after the block's last frame.
    """
    # The last letter fades for one frame before the caption is whole.
    latest_landing = block_end - typing.finished_hold_seconds - frame
    last_frame = floor((block_end - frame) / frame + 1e-6) * frame
    letters = []
    for i, word in enumerate(words):
        start = max(block_start, word.aligned_start)
        end = max(word.aligned_end, start + frame)
        if i + 1 < len(words):
            end = min(end, max(start + frame, words[i + 1].aligned_start))
        step = (end - start) / len(word.text)
        gaps = len(word.text) - 1
        if gaps and start + gaps * step > latest_landing:
            step = min(step, max(frame / typing.max_letters_per_frame, (latest_landing - start) / gaps))
        letters += [_Letter(min(round((start + k * step) / frame) * frame, last_frame), i, k + 1)
                    for k in range(len(word.text))]
    latest = {}
    for letter in letters:  # letters landing on one frame show together
        latest[(letter.word, letter.time)] = letter
    return sorted(latest.values(), key=lambda letter: (letter.time, letter.word))


def _typed_block(shown, style, typing, frame):
    base = max(shown, key=lambda s: len(s.rendered_words))
    start, end = min(s.start for s in shown), max(s.end for s in shown)
    words = _weighted_words(base.rendered_words, style, typing)
    letters = _letters(words, start, end, typing, frame)
    cuts = {start, end}
    for letter in letters:
        cuts |= {letter.time, letter.time + frame}
    cuts = sorted(t for t in cuts if start <= t <= end)
    states = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-6:
            continue
        landed = [letter for letter in letters if letter.time <= a + 1e-6]
        if not landed:
            continue
        newest = landed[-1]
        # No fade when the caption would leave with it: its last frame is solid.
        fading = a < newest.time + frame - 1e-6 and newest.time + frame < end - 1e-6
        rendered = []
        counts = {}
        for letter in landed:
            counts[letter.word] = letter.count
        for i, count in counts.items():
            word = words[i]
            visible = None if count >= len(word.text) else count
            if i == newest.word and fading:
                rendered.append(replace(word, visible_characters=count, opacity=typing.fade_opacity))
                if count > 1:
                    rendered.append(replace(word, visible_characters=count - 1))
            else:
                rendered.append(replace(word, visible_characters=visible))
        states.append(replace(base, rendered_words=rendered, decoration_lines=(), start=a, end=b,
                              is_caption_entrance=False, caption_enter_progress=1.))
    return states

