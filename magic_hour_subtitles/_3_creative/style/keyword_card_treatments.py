"""Lime card: VEED's split caption, the phrase's opening words on a huge lime card.

Experiment (template ``lime_card``), recreated from VEED's export of
``assets/inputs/smriti_mandhana_emotions_interview_clip.mp4``. Each caption
block is split in two simultaneous layers:

- the card: the block's opening word (two words when the first is a short
  lead such as "and", "i'm", "of"), lower case with its punctuation, in
  near-black italic type on a lime rectangle behind the speaker;
- the subtitle line: the rest of the block, plain white, bottom-centred,
  shown whole for the phrase (no word-by-word reveal).

Motion, measured frame by frame on the export: the card text appears dark
("ghost") with the subtitle line; about 0.15 s later the lime rectangle wipes
in from its right edge (quadratic ease-out over 0.136 s while sliding 5.8% of
the frame width into place); everything cuts out with the phrase. The card is
always drawn behind the person mask; letters it covers are simply hidden.

Execution reuses the compositor's headline blocks: ``states`` lists the card
word clipped behind the person, ``card_states`` draws it flat (no shadow,
outline or backplate). The compositor mattes the speaker on every output
frame at full resolution (``_1_understanding.person_matte``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from magic_hour_subtitles._2_speech.chunking_rules import AVOID_END_WORDS
from magic_hour_subtitles.core.models import FontRole, RenderedWord, ResolvedDecorationLine, SubtitleState

CARD_COLOR = "#95FE1A"
TEXT_COLOR = "#161616"
CARD_FONT_KEY = "library_inter_static_inter_28pt_mediumitalic"
# Geometry as fractions of the frame, measured on the 1282x720 export. The
# largest card spans 11.1%-63.5% of the height and at most 77.5% of the width,
# centred. Smaller cards keep the point 20% down that largest card fixed.
MAX_CARD_WIDTH_RATIO = .775
MAX_CARD_HEIGHT_RATIO = .524
CARD_ANCHOR_RATIO = .111 + .2 * MAX_CARD_HEIGHT_RATIO
CARD_ANCHOR_SHARE = .2
# Card height and horizontal ink padding per font size; baseline position in the card.
CARD_HEIGHT_EM = 1.05
CARD_PAD_X_EM = .044
CARD_BASELINE_SHARE = .70
# Motion: ghost text first, then the wipe.
WIPE_DELAY_SECONDS = .15
WIPE_SECONDS = 4 / 30
WIPE_SLIDE_RATIO = .058
# Opening words too weak to stand alone take the next word with them, as VEED's
# "i'm sure", "of course", "a lot", "the video": short words and function words.
LEAD_MAX_LETTERS = 3
LEAD_WORDS = AVOID_END_WORDS | frozenset({
    "have", "has", "had", "were", "was", "are", "will", "would", "could", "should",
    "because", "when", "what", "just", "then", "there", "some"})
# Subtitle line, measured on the 1282x720 export: baseline 89.9% down the
# frame (Inter x-height 4.7% of the height; the template's font size matches).
SUBTITLE_BASELINE_RATIO = .899
SUBTITLE_MAX_WIDTH_RATIO = .9
_PUNCT = ".,!?;:\"“”‘’…"


@dataclass(frozen=True)
class CardChoice:
    caption_index: int
    word_count: int
    text: str
    start: float
    end: float


def sentence_case_words(words):
    """Display sentence case for the subtitle line: the pronoun I and sentence starts.

    Unpunctuated lower-case ASR otherwise shows "i'm sure". Timing is unchanged.
    """
    result, sentence_start = [], True
    for word in words:
        text = word.text
        bare = text.strip(_PUNCT).lower()
        if bare == "i" or bare.startswith(("i'", "i’")):
            text = text.replace("i", "I", 1)
        elif sentence_start and text[:1].isalpha():
            text = text[0].upper() + text[1:]
        sentence_start = text.rstrip("\"”’").endswith((".", "!", "?"))
        result.append(replace(word, text=text) if text != word.text else word)
    return result


def card_font_path() -> str:
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
    return str(FONT_REGISTRY[CARD_FONT_KEY].path)


def card_head(texts: list[str]) -> int:
    """How many opening words go on the card: one, or two after a short lead word."""
    if not texts or not any(c.isalnum() for c in texts[0]):
        return 0
    first = texts[0].strip()
    bare = first.strip(_PUNCT).lower()
    if (len(texts) > 1 and (len(bare) <= LEAD_MAX_LETTERS or bare in LEAD_WORDS)
            and not first.endswith(tuple(_PUNCT))):
        return 2
    return 1


def choose_cards(plans, states) -> list[CardChoice]:
    """One card per caption block, shown for the block's whole display interval."""
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    choices = []
    for ci, plan in enumerate(plans):
        texts = [w.text for w in plan.caption.words]
        count = card_head(texts)
        if not count:
            continue
        shown = [s for s in states if starts[ci] - 1e-6 <= s.start < starts[ci + 1] and s.rendered_words]
        if not shown:
            continue
        choices.append(CardChoice(ci, count, " ".join(texts[:count]).lower(),
                                  min(s.start for s in shown), max(s.end for s in shown)))
    return choices


@dataclass(frozen=True)
class CardGeometry:
    font_px: int
    x: int  # text slot centre (renderer convention)
    baseline: int
    card: tuple[int, int, int, int]  # x0, y0, x1, y1


def fit_card(text, video) -> CardGeometry:
    """Text spans the card width; the card height follows the type, capped."""
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    path = card_font_path()
    reference = measure_text(path, 1000, text)
    ink_per_em = (reference.bbox[2] - reference.bbox[0]) / 1000
    size = min(video.width * MAX_CARD_WIDTH_RATIO / (ink_per_em + 2 * CARD_PAD_X_EM),
               video.height * MAX_CARD_HEIGHT_RATIO / CARD_HEIGHT_EM)
    size = max(8, int(size))
    run = measure_text(path, size, text)
    pad = ceil(size * CARD_PAD_X_EM)
    width = round(run.bbox[2] - run.bbox[0]) + 2 * pad
    height = round(size * CARD_HEIGHT_EM)
    x0 = round((video.width - width) / 2)
    y0 = round(video.height * CARD_ANCHOR_RATIO - CARD_ANCHOR_SHARE * height)
    baseline = y0 + round(CARD_BASELINE_SHARE * height)
    # Renderer: draw origin = slot - (min(0,bbox0) + max(advance,bbox2)) / 2.
    origin = x0 + pad - run.bbox[0]
    slot = origin + (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    return CardGeometry(size, round(slot), baseline, (x0, y0, x0 + width, y0 + height))


def wipe_rectangles(geometry: CardGeometry, video, fps: float):
    """(time offset from the wipe start, x0, x1) per output frame until the card is whole."""
    x0, _, x1, _ = geometry.card
    width, slide = x1 - x0, video.width * WIPE_SLIDE_RATIO
    frame = 1 / max(1., fps)
    steps, t = [], 0.
    while True:
        # VEED's first visible wipe frame is a quarter through the ease.
        u = min(1., (t + frame) / WIPE_SECONDS) if WIPE_SECONDS > 0 else 1.
        p = 1 - (1 - u) ** 2
        right = round(x1 + (1 - p) * slide)
        steps.append((t, max(0, right - round(p * width)), min(video.width, right)))
        if u >= 1:
            return steps
        t += frame


def _subtitle_line(state, count, style, video):
    """The block's words after the card's ``count``, on VEED's fixed subtitle line.

    VEED never moves or resizes this line: one baseline, one size, centred. It
    keeps the layout's word spacing at full size and drops per-state
    readability support (VEED draws plain white text with no backing).
    """
    from magic_hour_subtitles._3_creative.typography.typography import measure_word
    kept = list(state.rendered_words)[count:]
    if not kept:
        return replace(state, rendered_words=[])
    font_style = state.visual_style or style

    def span(items):
        edges = []
        for w in items:
            half = measure_word(font_style, w.text, w.font_role, w.scale, w.resolved_font_path).width / 2
            edges += [w.x - half, w.x + half]
        return min(edges), max(edges)

    left, right = span(kept)
    # The layout may have shrunk a long block; undo it, then fit the frame.
    natural = max(w.scale for w in kept)
    scale = min(1., SUBTITLE_MAX_WIDTH_RATIO * video.width * natural / max(1., right - left))
    centre, baseline = video.width / 2, round(SUBTITLE_BASELINE_RATIO * video.height)
    return replace(state, visual_style=None, rendered_words=[
        replace(w, x=round(centre + (w.x - (left + right) / 2) * scale / natural), y=baseline,
                scale=scale, y_offset=0) for w in kept])


def plan_keyword_cards(states, plans, video, analyses, style):
    """Split each block onto the card and the subtitle line; return states, compositor, records."""
    from magic_hour_subtitles._3_creative.placement.occlusion_policy import MAX_DROPOUT_FRAMES
    choices = choose_cards(plans, states)
    by_caption = {c.caption_index: c for c in choices}
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    block_of = [next((i for i in range(len(plans)) if starts[i] - 1e-6 <= s.start < starts[i + 1]), None)
                for s in states]
    # VEED shows each subtitle line whole for its phrase: every state of a
    # block takes the block's complete line (its fullest approved state).
    full = {}
    for ci, state in zip(block_of, states):
        if ci is not None and len(state.rendered_words) >= len(full.get(ci, ())):
            full[ci] = state.rendered_words
    trimmed = []
    for ci, state in zip(block_of, states):
        if ci is not None and state.rendered_words:
            state = replace(state, rendered_words=list(full[ci]))
        choice = by_caption.get(ci)
        trimmed.append(_subtitle_line(state, choice.word_count if choice else 0, style, video))
    fps = min(30., max(1., video.fps))
    # With video analysis the card goes behind the speaker, matted per frame.
    behind = bool(analyses)
    cards, records = [], []
    for choice in choices:
        geometry = fit_card(choice.text, video)
        cards.append((choice, geometry, behind))
        records.append(dict(text=choice.text, caption_index=choice.caption_index,
            start=round(choice.start, 3), end=round(choice.end, 3), font_px=geometry.font_px,
            card=list(geometry.card), mode="BEHIND_SUBJECT" if behind else "FOREGROUND"))
    result, blocks = _splice_cards(trimmed, cards, style, video, fps)
    compositor = dict(behind_subject=any(b["mode"] == "BEHIND_SUBJECT" for b in blocks),
        headline_blocks=tuple(blocks),
        frame_analyses=[replace(f, foreground_map=f.person_map, clutter_map=None, motion_map=None,
            gray_map=None, text_gray_map=None, chroma=None, face_map=None, face_boxes=(),
            face_directions=(), product_map=None, product_boxes=()) for f in analyses],
        headline_mask_max_dropout_frames=MAX_DROPOUT_FRAMES, dense_person_matte=True,
        # Tracked and edge-matted: crisp hair, little flicker (docs/TEMPLATES.md).
        person_matte_backend="sam2")
    return result, compositor, records


def _card_word(choice: CardChoice, geometry: CardGeometry, font_size: int) -> RenderedWord:
    return RenderedWord(text=choice.text, x=geometry.x, y=geometry.baseline, scale=geometry.font_px / font_size,
        font_role=FontRole.HIGHLIGHT, asr_start=choice.start, asr_end=choice.end,
        raw_start=choice.start, raw_end=choice.end, aligned_start=choice.start,
        aligned_end=choice.end, visual_reveal_time=choice.start,
        resolved_font_path=card_font_path(), resolved_color=TEXT_COLOR)


def _card_frames(choice, geometry, video, fps):
    """(start, end, card x-range or None) segments: ghost, wipe frames, whole card."""
    wipe_start = min(choice.end, choice.start + WIPE_DELAY_SECONDS)
    segments = [(choice.start, wipe_start, None)]
    for offset, x0, x1 in wipe_rectangles(geometry, video, fps):
        t = wipe_start + offset
        if t >= choice.end:
            break
        segments.append((t, None, (x0, x1)))
    bounds = [s[0] for s in segments[1:]] + [choice.end]
    return [(a, b, rect) for (a, _, rect), b in zip(segments, bounds) if b - a > 1e-6]


def _splice_cards(states, cards, style, video, fps):
    """Split states at card frame boundaries and add each card's word and rectangle.

    Gaps inside a card interval get card-only states. Returns the new states
    and one compositor headline block per card.
    """
    if not cards:
        return list(states), []
    frames = {id(choice): _card_frames(choice, geometry, video, fps) for choice, geometry, _ in cards}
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
    blocks = []
    for choice, geometry, behind in cards:
        rows, card_rows = [], []
        _, y0, _, y1 = geometry.card
        for i, state in enumerate(result):
            if not (choice.start - 1e-6 <= state.start and state.end <= choice.end + 1e-6):
                continue
            rect = next((r for a, b, r in frames[id(choice)] if a - 1e-6 <= state.start < b - 1e-6), None)
            word = _card_word(choice, geometry, (state.visual_style or style).font_size)
            lines = state.decoration_lines
            if rect is not None:
                # A horizontal line of thickness h centred on y is the card rectangle.
                lines = (*lines, ResolvedDecorationLine(x1=rect[0], x2=rect[1], y=round((y0 + y1) / 2),
                                                        thickness=y1 - y0, color=CARD_COLOR))
            index = len(state.rendered_words)
            result[i] = replace(state, rendered_words=[*state.rendered_words, word], decoration_lines=lines)
            card_rows.append((state.start, (index,)))
            rows.append((state.start, (index,) if behind else ()))
        if rows:
            blocks.append(dict(start=choice.start, end=choice.end,
                               mode="BEHIND_SUBJECT" if behind else "FOREGROUND",
                               states=tuple(rows), card_states=tuple(card_rows)))
    return result, blocks
