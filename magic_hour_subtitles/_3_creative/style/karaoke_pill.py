"""Karaoke pill: the whole block on screen, a rounded pill behind the spoken word.

A template opts in with ``CaptionTemplateSpec.karaoke_pill``. Placement, line
breaks and block timing stay the layout's; this pass rebuilds each block's
states so every word shows from the block's start and the pill moves from
word to word at each word's aligned start. The pill is a rounded decoration
line (drawn under the glyphs) sized to the word's ink width and the font's
cap height, so its height does not jump between words.

A block may bring its own pill colour (``block_colors``, from
``palette.scene_accent`` through ``shot_pill_colors``, which holds one colour
per shot); a light colour is deepened in its own hue so the white word reads.
"""

from __future__ import annotations

import colorsys
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from math import ceil, floor

import numpy as np

from magic_hour_subtitles.core.models import ResolvedDecorationLine, StyleConfig, SubtitleState

from .readability import color_luma

# A block's own pill colour is deepened until ``text_color`` reads this well on
# it (above WCAG's 3:1 for large text). Dark words on a light pill were tried
# first and smeared into their black shadow.
MIN_PILL_TEXT_CONTRAST = 3.5
# A pill nearer than this (CIE76) to the picture behind the captions vanishes
# into it. Measured 2026-11-26: a pink pill on a red screen 20; every other shot
# of that clip at least 45.
MIN_PILL_BACKDROP_DISTANCE = 35.


@dataclass(frozen=True)
class KaraokePill:
    color: str
    text_color: str = "#FFFFFF"  # the spoken word's colour on the pill
    # Shares of the word's font size.
    pad_x_em: float = .16
    pad_y_em: float = .16
    radius_em: float = .18


def backdrop_color(frames, band) -> str | None:
    """The median colour of the caption ``band`` (left, top, right, bottom shares) of RGB frames."""
    left, top, right, bottom = band
    pixels = [rgb[int(top * rgb.shape[0]):max(int(top * rgb.shape[0]) + 1, int(bottom * rgb.shape[0])),
                  int(left * rgb.shape[1]):max(int(left * rgb.shape[1]) + 1, int(right * rgb.shape[1]))
                  ].reshape(-1, 3) for rgb in frames]
    if not pixels:
        return None
    return "#" + "".join(f"{round(float(v)):02X}" for v in np.median(np.concatenate(pixels), axis=0))


def _distance(first: str, second: str) -> float:
    """CIE76 colour difference between two #RRGGBB colours."""
    import cv2
    rgb = np.float32([[[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in (first, second)]])
    a, b = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0]
    return float(np.linalg.norm(a - b))


def shot_pill_colors(records, default: str | None = None) -> list[tuple[float, str | None]]:
    """(block start, pill colour or None) per ``scene_accent`` record, one colour per shot.

    Each block's record follows the shared rule (speaker, then background or
    shot, then the template colour: None). On a pill every block is coloured,
    so a shot takes the choice most of its blocks made (the earliest on a tie)
    instead of changing colour between them. A choice that would vanish into
    the shot's ``backdrop_color`` gives way to ``default``, the template's pill
    colour, when that stands out more.
    """
    chosen = [None if r["source"] == "fallback" else r["accent"] for r in records]
    shots: dict = {}
    for record, color in zip(records, chosen):
        shots.setdefault(record["shot"], Counter())[color] += 1
    colors = {shot: counts.most_common(1)[0][0] for shot, counts in shots.items()}
    for record in records:
        color, backdrop = colors[record["shot"]], record.get("backdrop_color")
        if color and backdrop and default:
            seen = _distance(_deepened(color, KaraokePill.text_color), backdrop)
            if seen < MIN_PILL_BACKDROP_DISTANCE and _distance(default, backdrop) > seen:
                colors[record["shot"]] = None
    return [(r["start"], colors[r["shot"]]) for r in records]


def apply_karaoke_pill(states: list[SubtitleState], style: StyleConfig, pill: KaraokePill,
                       block_colors=()) -> list[SubtitleState]:
    """Every block rebuilt as karaoke states; empty states are kept as they are.

    ``block_colors``: (block start, colour or None) per caption, in time order;
    None keeps the template's pill colour.
    """
    blocks: dict[tuple, list[SubtitleState]] = {}
    result = []
    for state in sorted(states, key=lambda s: s.start):
        if state.rendered_words:
            blocks.setdefault(min(map(_word_key, state.rendered_words)), []).append(state)
        else:
            result.append(state)
    starts = [start for start, _ in block_colors]
    for shown in blocks.values():
        # Block starts are recorded to the millisecond.
        index = bisect_right(starts, min(s.start for s in shown) + 1e-3) - 1
        color = block_colors[index][1] if index >= 0 else None
        colored = replace(pill, color=_deepened(color, pill.text_color)) if color else pill
        result.extend(_karaoke_block(shown, style, colored))
    return sorted(result, key=lambda s: s.start)


def _deepened(color: str, text_color: str) -> str:
    """``color``, darkened in its own hue until a ``text_color`` word reads on it."""
    hue, lightness, saturation = colorsys.rgb_to_hls(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    text = color_luma(text_color)
    while (text + .05) / (color_luma(color) + .05) < MIN_PILL_TEXT_CONTRAST and lightness > 0:
        lightness = max(0., lightness - .02)
        color = "#" + "".join(f"{round(v * 255):02X}" for v in colorsys.hls_to_rgb(hue, lightness, saturation))
    return color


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
