"""Word tags: every caption word on its own coloured paper tag.

A template opts in with ``CaptionTemplateSpec.word_tags``. Placement, line
breaks and reveal stay the layout's; this pass only resolves, for each placed
word, a tag rectangle (a ``ResolvedDecorationLine`` drawn beneath the text)
and the word's text colour, both from one palette entry.

Blocks alternate between the style's palettes, and within a block entries
follow speech order from the first, so neighbouring tags never share a colour
and a word keeps its colour in every state it appears in. A tag hugs its word:
from the font's cap height (so tags on a row start level) down to the lower of
baseline and ink (a descender makes it taller), padded on every side.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from magic_hour_subtitles.core.models import ResolvedDecorationLine, StyleConfig, SubtitleState

Palette = tuple[tuple[str, str], ...]  # (tag colour, text colour) pairs


@dataclass(frozen=True)
class WordTagStyle:
    # One palette per block, alternating in block order.
    palettes: tuple[Palette, ...]
    # Padding beyond the ink and cap band, in em of the word's font size.
    pad_x_em: float = .14
    pad_top_em: float = .17
    pad_bottom_em: float = .14

    def __post_init__(self):
        if not self.palettes or not all(self.palettes):
            raise ValueError("WordTagStyle needs at least one non-empty palette")


# Swatch's palettes, sampled on the founder's reference
# (smile_tags_reference.mp4). Blocks alternate: pink/brick, bottle
# green/cream, cream/green, brick/pink; then slate/cream, cream/rose,
# rose/cream.
SWATCH_TAGS = WordTagStyle(palettes=(
    (("#DCA2A3", "#84442D"), ("#2C5B34", "#E4DB9C"), ("#D8D192", "#2B562F"), ("#8C4833", "#E8ABAC")),
    (("#53564D", "#E4DB9C"), ("#D8D192", "#C0656B"), ("#BE6E6E", "#E4DB9C")),
))


def apply_word_tags(states: list[SubtitleState], style: StyleConfig, tags: WordTagStyle) -> list[SubtitleState]:
    """Each state with a tag beneath every word and the word in its tag's text colour."""
    from magic_hour_subtitles._3_creative.typography.typography import measure_word
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds

    # A state shows one block; its first spoken word names the block.
    blocks: dict[tuple, set] = {}
    for state in states:
        if state.rendered_words:
            blocks.setdefault(min(map(_word_key, state.rendered_words)), set()).update(
                map(_word_key, state.rendered_words))
    colour = {}
    for b, first in enumerate(sorted(blocks)):
        palette = tags.palettes[b % len(tags.palettes)]
        colour.update({key: palette[i % len(palette)] for i, key in enumerate(sorted(blocks[first]))})
    result = []
    for state in states:
        effective = state.visual_style or style
        lines, words = list(state.decoration_lines), []
        for word in state.rendered_words:
            tag, text = colour[_word_key(word)]
            px = effective.font_size * word.scale
            x1, _, x2, ink_bottom = measure_rendered_word_bounds(effective, word)
            cap = measure_word(effective, "H", word.font_role, word.scale, word.resolved_font_path).bbox
            y = word.y + word.y_offset
            top = y + cap[1] - tags.pad_top_em * px
            bottom = max(y + cap[3], ink_bottom) + tags.pad_bottom_em * px
            pad = round(tags.pad_x_em * px)
            lines.append(ResolvedDecorationLine(
                x1=x1 - pad, x2=x2 + pad, y=round((top + bottom) / 2), thickness=max(1, round(bottom - top)),
                color=tag, opacity=max(0., min(1., word.opacity))))
            words.append(replace(word, resolved_color=text))
        result.append(replace(state, rendered_words=words, decoration_lines=tuple(lines)))
    return result


def _word_key(word) -> tuple[float, str]:
    return round(word.aligned_start, 3), word.text
