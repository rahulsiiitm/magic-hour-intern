"""Typing reveal: a caption types on letter by letter behind a moving grey bar.

A template opts in with ``CaptionTemplateSpec.typing_reveal``. Placement, line
breaks and block timing stay the layout's; this pass rebuilds each block's
states so that its letters appear in speech order. Each word's letters are
spread over its spoken time, the newest letter fades in over one frame, and a
rounded bar sits behind that letter for a few frames after it lands. Words
alternate between the preset's font and ``bold_font_key``.

Measured frame by frame on a VEED export of
``assets/inputs/extreme_sports_adrenaline_montage.mp4`` (720x1280, 47 px type).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from magic_hour_subtitles.core.models import ResolvedDecorationLine, StyleConfig, SubtitleState

_CAP_CENTRE_EM = .33  # Bricolage's capitals are .66 em tall


@dataclass(frozen=True)
class TypingReveal:
    bold_font_key: str
    bar_color: str = "#5E5E5E"
    # Shares of the font size: 131 px tall on 47 px type, 14 px corners.
    bar_height_em: float = 2.79
    bar_radius_em: float = .3
    bar_pad_left_em: float = .22
    bar_pad_right_em: float = .14
    fade_opacity: float = .5  # the newest letter's opacity on its first frame
    bar_hold_frames: int = 4  # frames the bar stays on a letter with no new letter after it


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


def _letters(words, block_start, frame):
    """Each letter's landing time: a word's letters spread over its spoken time, on the frame grid."""
    letters = []
    for i, word in enumerate(words):
        start = max(block_start, word.aligned_start)
        end = max(word.aligned_end, start + frame)
        if i + 1 < len(words):
            end = min(end, max(start + frame, words[i + 1].aligned_start))
        step = (end - start) / len(word.text)
        letters += [_Letter(round((start + k * step) / frame) * frame, i, k + 1) for k in range(len(word.text))]
    latest = {}
    for letter in letters:  # letters landing on one frame show together
        latest[(letter.word, letter.time)] = letter
    return sorted(latest.values(), key=lambda letter: (letter.time, letter.word))


def _typed_block(shown, style, typing, frame):
    base = max(shown, key=lambda s: len(s.rendered_words))
    start, end = min(s.start for s in shown), max(s.end for s in shown)
    words = _weighted_words(base.rendered_words, style, typing)
    letters = _letters(words, start, frame)
    cuts = {start, end}
    for i, letter in enumerate(letters):
        following = letters[i + 1].time if i + 1 < len(letters) else float("inf")
        cuts |= {letter.time, letter.time + frame, min(following, letter.time + (1 + typing.bar_hold_frames) * frame)}
    cuts = sorted(t for t in cuts if start <= t <= end)
    states = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-6:
            continue
        landed = [letter for letter in letters if letter.time <= a + 1e-6]
        if not landed:
            continue
        newest = landed[-1]
        fading = a < newest.time + frame - 1e-6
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
        following = letters[letters.index(newest) + 1].time if newest is not letters[-1] else float("inf")
        bar = not fading and a < min(following, newest.time + (1 + typing.bar_hold_frames) * frame) - 1e-6
        lines = (_bar(words[newest.word], newest.count, style, typing),) if bar else ()
        states.append(replace(base, rendered_words=rendered, decoration_lines=lines, start=a, end=b,
                              is_caption_entrance=False, caption_enter_progress=1.))
    return states


def _bar(word, count, style, typing):
    """The rounded bar behind the word's newest letter."""
    from math import ceil, floor
    from magic_hour_subtitles._3_creative.typography.typography import measure_word
    px = style.font_size * word.scale

    def run(text):
        return measure_word(style, text, word.font_role, word.scale, word.resolved_font_path)

    whole = run(word.text)
    left = word.x - (min(0, whole.bbox[0]) + max(whole.advance, whole.bbox[2])) / 2
    before = run(word.text[:count - 1]).advance if count > 1 else 0.
    typed = run(word.text[:count])
    return ResolvedDecorationLine(
        x1=floor(left + before - typing.bar_pad_left_em * px), x2=ceil(left + typed.bbox[2] + typing.bar_pad_right_em * px),
        y=round(word.y - _CAP_CENTRE_EM * px), thickness=max(1, round(typing.bar_height_em * px)),
        color=typing.bar_color, radius=round(typing.bar_radius_em * px))
