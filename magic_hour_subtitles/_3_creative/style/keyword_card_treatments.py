"""Background card captions: every caption on a card behind the speaker.

Experiment (template ``lime_card``), recreated from VEED's lime renders of
``assets/inputs/smriti_mandhana_emotions_interview_clip.mp4`` (landscape) and
``assets/inputs/solo_podcast_short.mp4`` (portrait). Captions appear in ONE
place: each caption block is shown as a sequence of cards of one or two words
(two when the first is a short lead such as "and", "i'm", "of"), lower case
with their punctuation, in type on a coloured rectangle behind the speaker.
There is no subtitle line.

A style is configuration, not code. ``BackgroundCardStyle`` combines four
independent parts that a template selects (``CaptionTemplateSpec.background_card``):

- ``font_key``, ``tracking_em`` and colours: the card's typeface (a
  ``FONT_REGISTRY`` key) and its letter spacing;
- ``CardLayout``: the card geometry, as ratios of the frame. The text spans the
  card up to a width share; the card is ``ink_fill`` times the text's ink
  height (VEED's card hugs the letters), capped at a share of the frame height, and scaled about a point ``anchor_share`` down the card that
  stays at ``anchor_ratio`` of the height. Portrait and landscape take their
  own cap and anchor (VEED's two renders);
- ``CardMotion``: entry ("wipe": dark text first, then the rectangle wipes in
  from its right edge with a quadratic ease-out while sliding into place; or
  "cut": card and text together). Every card cuts out at its end;
- ``matte_backend``: the compositor's person cutout (``_1_understanding.person_matte``).

Execution reuses the compositor's headline blocks: ``states`` lists the card
word clipped behind the person, ``card_states`` draws it flat (no shadow,
outline or backplate). The compositor mattes the speaker on every output
frame at full resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from magic_hour_subtitles._2_speech.chunking_rules import AVOID_END_WORDS
from magic_hour_subtitles.core.models import FontRole, RenderedWord, ResolvedDecorationLine, SubtitleState

# Opening words too weak to stand alone take the next word with them, as VEED's
# "i'm sure", "of course", "a lot", "the video": short words and function words.
LEAD_MAX_LETTERS = 3
LEAD_WORDS = AVOID_END_WORDS | frozenset({
    "have", "has", "had", "were", "was", "are", "will", "would", "could", "should",
    "because", "when", "what", "just", "then", "there", "some"})
_PUNCT = ".,!?;:\"“”‘’…"


@dataclass(frozen=True)
class CardLayout:
    """Card geometry as ratios of the frame; ``portrait_*`` apply to tall frames."""

    max_width_ratio: float
    max_height_ratio: float
    anchor_ratio: float
    portrait_max_height_ratio: float
    portrait_anchor_ratio: float
    anchor_share: float = .2
    ink_fill: float = .97
    pad_x_em: float = .02
    max_words: int = 2


@dataclass(frozen=True)
class CardMotion:
    """Card entry: "wipe" (ghost text, then the rectangle wipes in) or "cut"."""

    kind: str = "wipe"
    delay_seconds: float = .15
    wipe_seconds: float = 4 / 30
    slide_ratio: float = .058


@dataclass(frozen=True)
class BackgroundCardStyle:
    font_key: str
    tracking_em: float
    text_color: str
    card_color: str
    layout: CardLayout
    motion: CardMotion
    matte_backend: str = "sam2"
    lower_case: bool = True


# VEED's lime card, measured frame by frame on its two exports. Landscape
# (1282x720): the largest card spans 11.1%-63.5% of the height; portrait
# (720x1280): 16.5% at most, its point 20% down at 19.4% of the height. Both
# span at most 77.5% of the width, centred.
LIME_CARD = BackgroundCardStyle(
    font_key="library_inter_static_inter_28pt_mediumitalic", tracking_em=-.07, text_color="#161616", card_color="#95FE1A",
    layout=CardLayout(max_width_ratio=.775, max_height_ratio=.524, anchor_ratio=.111 + .2 * .524,
                      portrait_max_height_ratio=.165, portrait_anchor_ratio=.194),
    motion=CardMotion())


@dataclass(frozen=True)
class CardChoice:
    caption_index: int
    text: str
    start: float
    end: float


def card_font_path(card: BackgroundCardStyle) -> str:
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
    return str(FONT_REGISTRY[card.font_key].path)


def card_head(texts: list[str], max_words: int = 2) -> int:
    """How many opening words go on the next card: one, or two after a short lead word."""
    if not texts or not any(c.isalnum() for c in texts[0]):
        return 1 if texts else 0
    first = texts[0].strip()
    bare = first.strip(_PUNCT).lower()
    if (max_words > 1 and len(texts) > 1 and (len(bare) <= LEAD_MAX_LETTERS or bare in LEAD_WORDS)
            and not first.endswith(tuple(_PUNCT))):
        return 2
    return 1


def choose_cards(plans, states, card: BackgroundCardStyle) -> list[CardChoice]:
    """Every word of every block on a card: consecutive cards from each word's onset.

    A block's first card starts when the block is shown, its last ends with it;
    each other card holds until the next card's first word is spoken.
    """
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    choices = []
    for ci, plan in enumerate(plans):
        shown = [s for s in states if starts[ci] - 1e-6 <= s.start < starts[ci + 1] and s.rendered_words]
        words = [w for w in plan.caption.words if w.text.strip()]
        if not shown or not words:
            continue
        block_start, block_end = min(s.start for s in shown), max(s.end for s in shown)
        groups, index = [], 0
        while index < len(words):
            count = card_head([w.text for w in words[index:]], card.layout.max_words)
            groups.append(words[index:index + count])
            index += count
        onsets = [max(block_start, g[0].start) for g in groups]
        onsets[0] = block_start
        ends = onsets[1:] + [block_end]
        for group, start, end in zip(groups, onsets, ends):
            if end - start <= 1e-6:
                continue
            text = " ".join(w.text.strip() for w in group)
            choices.append(CardChoice(ci, text.lower() if card.lower_case else text, start, end))
    return choices


@dataclass(frozen=True)
class CardGeometry:
    font_px: int
    words: tuple[tuple[str, int], ...]  # (word, text slot centre, renderer convention)
    baseline: int
    card: tuple[int, int, int, int]  # x0, y0, x1, y1


def fit_card(text, video, card: BackgroundCardStyle) -> CardGeometry:
    """Text spans the card width; the card height follows the type, capped."""
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    layout = card.layout
    portrait = video.height > video.width
    max_height = layout.portrait_max_height_ratio if portrait else layout.max_height_ratio
    anchor = layout.portrait_anchor_ratio if portrait else layout.anchor_ratio
    path = card_font_path(card)
    _, bbox = _card_line(path, 1000, text, card.tracking_em)
    ink_w, ink_h = (bbox[2] - bbox[0]) / 1000, (bbox[3] - bbox[1]) / 1000
    size = min(video.width * layout.max_width_ratio / (ink_w + 2 * layout.pad_x_em),
               video.height * max_height / (ink_h * layout.ink_fill))
    size = max(8, int(size))
    runs, bbox = _card_line(path, size, text, card.tracking_em)
    pad = ceil(size * layout.pad_x_em)
    width = round(bbox[2] - bbox[0]) + 2 * pad
    height = round((bbox[3] - bbox[1]) * layout.ink_fill)
    x0 = round((video.width - width) / 2)
    y0 = round(video.height * anchor - layout.anchor_share * height)
    # Ink centred vertically in the card.
    baseline = round(y0 + height / 2 - (bbox[1] + bbox[3]) / 2)
    origin = x0 + pad - bbox[0]
    # Renderer: draw origin = slot - (min(0,bbox0) + max(advance,bbox2)) / 2.
    words = tuple((word, round(origin + x + (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2))
                  for word, run, x in runs)
    return CardGeometry(size, words, baseline, (x0, y0, x0 + width, y0 + height))


def _card_line(path, size, text, tracking_em):
    """Words tracked tight, joined by a space tracked once (CSS letter-spacing shrinks it twice).

    Returns (word, run, x offset) per word and the line's ink box.
    """
    from magic_hour_subtitles._3_creative.typography.typography import load_font, measure_text
    space = load_font(path, size).getlength(" ") + size * tracking_em
    runs, x = [], 0.
    for word in text.split():
        run = measure_text(path, size, word, tracking_em)
        runs.append((word, run, x))
        x += run.advance + space
    bbox = (min(x + r.bbox[0] for _, r, x in runs), min(r.bbox[1] for _, r, _ in runs),
            max(x + r.bbox[2] for _, r, x in runs), max(r.bbox[3] for _, r, _ in runs))
    return runs, bbox


def wipe_rectangles(geometry: CardGeometry, video, fps: float, motion: CardMotion):
    """(time offset from the wipe start, x0, x1) per output frame until the card is whole."""
    x0, _, x1, _ = geometry.card
    if motion.kind == "cut" or motion.wipe_seconds <= 0:
        return [(0., x0, x1)]
    width, slide = x1 - x0, video.width * motion.slide_ratio
    frame = 1 / max(1., fps)
    steps, t = [], 0.
    while True:
        # VEED's first visible wipe frame is a quarter through the ease.
        u = min(1., (t + frame) / motion.wipe_seconds)
        p = 1 - (1 - u) ** 2
        right = round(x1 + (1 - p) * slide)
        steps.append((t, max(0, right - round(p * width)), min(video.width, right)))
        if u >= 1:
            return steps
        t += frame


def plan_keyword_cards(states, plans, video, analyses, style, card: BackgroundCardStyle = LIME_CARD):
    """Put every caption on cards behind the speaker; return states, compositor, records."""
    from magic_hour_subtitles._3_creative.placement.occlusion_policy import MAX_DROPOUT_FRAMES
    choices = choose_cards(plans, states, card)
    # One place only: the layout's caption words are replaced by the cards.
    emptied = [replace(state, rendered_words=[], visual_style=None) for state in states]
    fps = min(30., max(1., video.fps))
    # With video analysis the card goes behind the speaker, matted per frame.
    behind = bool(analyses)
    cards, records = [], []
    for choice in choices:
        geometry = fit_card(choice.text, video, card)
        cards.append((choice, geometry, behind))
        records.append(dict(text=choice.text, caption_index=choice.caption_index,
            start=round(choice.start, 3), end=round(choice.end, 3), font_px=geometry.font_px,
            card=list(geometry.card), mode="BEHIND_SUBJECT" if behind else "FOREGROUND"))
    result, blocks = _splice_cards(emptied, cards, card, style, video, fps)
    compositor = dict(behind_subject=any(b["mode"] == "BEHIND_SUBJECT" for b in blocks),
        headline_blocks=tuple(blocks),
        frame_analyses=[replace(f, foreground_map=f.person_map, clutter_map=None, motion_map=None,
            gray_map=None, text_gray_map=None, chroma=None, face_map=None, face_boxes=(),
            face_directions=(), product_map=None, product_boxes=()) for f in analyses],
        headline_mask_max_dropout_frames=MAX_DROPOUT_FRAMES, dense_person_matte=True,
        person_matte_backend=card.matte_backend)
    return result, compositor, records


def _card_words(choice: CardChoice, geometry: CardGeometry, card: BackgroundCardStyle,
                font_size: int) -> list[RenderedWord]:
    return [RenderedWord(text=text, x=x, y=geometry.baseline, scale=geometry.font_px / font_size,
        font_role=FontRole.HIGHLIGHT, asr_start=choice.start, asr_end=choice.end,
        raw_start=choice.start, raw_end=choice.end, aligned_start=choice.start,
        aligned_end=choice.end, visual_reveal_time=choice.start,
        resolved_font_path=card_font_path(card), resolved_color=card.text_color)
        for text, x in geometry.words]


def _card_frames(choice, geometry, video, fps, motion: CardMotion):
    """(start, end, card x-range or None) segments: ghost, wipe frames, whole card."""
    delay = motion.delay_seconds if motion.kind == "wipe" else 0.
    wipe_start = min(choice.end, choice.start + delay)
    segments = [(choice.start, wipe_start, None)]
    for offset, x0, x1 in wipe_rectangles(geometry, video, fps, motion):
        t = wipe_start + offset
        if t >= choice.end:
            break
        segments.append((t, None, (x0, x1)))
    bounds = [s[0] for s in segments[1:]] + [choice.end]
    return [(a, b, rect) for (a, _, rect), b in zip(segments, bounds) if b - a > 1e-6]


def _splice_cards(states, cards, card, style, video, fps):
    """Split states at card frame boundaries and add each card's word and rectangle.

    Gaps inside a card interval get card-only states. Returns the new states
    and one compositor headline block per card.
    """
    if not cards:
        return list(states), []
    frames = {id(choice): _card_frames(choice, geometry, video, fps, card.motion)
              for choice, geometry, _ in cards}
    cuts_all = sorted({t for segs in frames.values() for a, b, _ in segs for t in (a, b)})
    result = []
    for state in sorted(states, key=lambda s: s.start):
        cuts = sorted({state.start, state.end, *(t for t in cuts_all if state.start < t < state.end)})
        result.extend(replace(state, start=a, end=b) for a, b in zip(cuts, cuts[1:]))
    for choice, _, _ in cards:
        covered = sorted((s.start, s.end) for s in result if s.end > choice.start and s.start < choice.end)
        cursor, gaps = choice.start, []
        for a, b in covered:
            if a > cursor + 1e-6:
                gaps.append((cursor, a))
            cursor = max(cursor, b)
        if cursor < choice.end - 1e-6:
            gaps.append((cursor, choice.end))
        result.extend(SubtitleState(rendered_words=[], start=a, end=b) for a, b in gaps)
    result.sort(key=lambda s: s.start)
    # Card words carry a resolved font path; this style applies the card's tracking to it.
    card_style = replace(style, primary_tracking_em=card.tracking_em, resolved_font_tracking=True)
    blocks = []
    for choice, geometry, behind in cards:
        rows, card_rows = [], []
        _, y0, _, y1 = geometry.card
        for i, state in enumerate(result):
            if not (choice.start - 1e-6 <= state.start and state.end <= choice.end + 1e-6):
                continue
            rect = next((r for a, b, r in frames[id(choice)] if a - 1e-6 <= state.start < b - 1e-6), None)
            words = _card_words(choice, geometry, card, card_style.font_size)
            lines = state.decoration_lines
            if rect is not None:
                # The card rectangle is a horizontal line of thickness h; a wide
                # line covers y - (h - 1) // 2 onwards, so this fills y0..y1 - 1.
                lines = (*lines, ResolvedDecorationLine(x1=rect[0], x2=rect[1], y=y0 + (y1 - y0 - 1) // 2,
                                                        thickness=y1 - y0, color=card.card_color))
            indices = tuple(range(len(state.rendered_words), len(state.rendered_words) + len(words)))
            result[i] = replace(state, rendered_words=[*state.rendered_words, *words], decoration_lines=lines,
                                visual_style=card_style)
            card_rows.append((state.start, indices))
            rows.append((state.start, indices if behind else ()))
        if rows:
            blocks.append(dict(start=choice.start, end=choice.end,
                               mode="BEHIND_SUBJECT" if behind else "FOREGROUND",
                               states=tuple(rows), card_states=tuple(card_rows)))
    return result, blocks
