"""Karaoke pill: the whole block on screen, a rounded pill behind the spoken word.

A template opts in with ``CaptionTemplateSpec.karaoke_pill``. Placement, line
breaks and block timing stay the layout's; this pass rebuilds each block's
states so every word shows from the block's start and the pill moves from
word to word at each word's aligned start. The pill is a rounded decoration
line (drawn under the glyphs) sized to the word's ink width and the font's
cap height, so its height does not jump between words.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, floor

from magic_hour_subtitles.core.models import ResolvedDecorationLine, StyleConfig, SubtitleState


@dataclass(frozen=True)
class KaraokePill:
    color: str
    text_color: str = "#FFFFFF"  # the spoken word's colour on the pill
    # Shares of the word's font size.
    pad_x_em: float = .16
    pad_y_em: float = .16
    radius_em: float = .18


def apply_karaoke_pill(states: list[SubtitleState], style: StyleConfig, pill: KaraokePill) -> list[SubtitleState]:
    """Every block rebuilt as karaoke states; empty states are kept as they are."""
    blocks: dict[tuple, list[SubtitleState]] = {}
    result = []
    for state in sorted(states, key=lambda s: s.start):
        if state.rendered_words:
            blocks.setdefault(min(map(_word_key, state.rendered_words)), []).append(state)
        else:
            result.append(state)
    for shown in blocks.values():
        result.extend(_karaoke_block(shown, style, pill))
    return sorted(result, key=lambda s: s.start)


def _word_key(word) -> tuple[float, str]:
    return round(word.aligned_start, 3), word.text


def _karaoke_block(shown, style, pill):
    base = max(shown, key=lambda s: len(s.rendered_words))
    start, end = min(s.start for s in shown), max(s.end for s in shown)
    words = [replace(w, opacity=1., y_offset=0, visible_characters=None, is_current=False)
             for w in sorted(base.rendered_words, key=_word_key)]
    onsets = [min(max(start, w.aligned_start), end) for w in words]
    cuts = sorted({start, end, *onsets})
    states = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-6:
            continue
        spoken = [i for i, t in enumerate(onsets) if t <= a + 1e-6]
        active = spoken[-1] if spoken else None
        rendered = [replace(w, is_current=True, resolved_color=pill.text_color) if i == active else w
                    for i, w in enumerate(words)]
        lines = (_pill(words[active], style, pill),) if active is not None else ()
        states.append(replace(base, rendered_words=rendered, decoration_lines=lines, start=a, end=b,
                              is_caption_entrance=False, caption_enter_progress=1.))
    return states


def _pill(word, style, pill) -> ResolvedDecorationLine:
    """The rounded pill behind ``word``: its ink width, the font's cap height."""
    from magic_hour_subtitles._3_creative.typography.typography import measure_word
    px = style.font_size * word.scale
    run = measure_word(style, word.text, word.font_role, word.scale, word.resolved_font_path)
    cap = measure_word(style, "H", word.font_role, word.scale, word.resolved_font_path).bbox
    # Same slot centring as the renderer's measured dynamic path.
    left = word.x - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    y = word.y + (word.y_offset or 0)
    return ResolvedDecorationLine(
        x1=floor(left + run.bbox[0] - pill.pad_x_em * px), x2=ceil(left + run.bbox[2] + pill.pad_x_em * px),
        y=round(y + (cap[1] + cap[3]) / 2), thickness=max(1, round(cap[3] - cap[1] + 2 * pill.pad_y_em * px)),
        color=pill.color, radius=round(pill.radius_em * px))
