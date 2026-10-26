"""Lime card: VEED's lime caption card behind the speaker, always readable.

Experiment (template ``lime_card``), styled after VEED's export of
``assets/inputs/smriti_mandhana_emotions_interview_clip.mp4``. Each caption
block is shown in ONE place, never split across both at once: a short phrase
(up to three words) whole on the lime card, in lower case near-black italic
type on a lime rectangle behind the speaker; any longer phrase whole on the
plain white bottom subtitle line, where it stays readable at a normal size.

Readability: the person may hide parts of the card's letters, but every word
must stay identifiable. Planning measures, on the sampled person maps, how much
of each card word's ink and of each letter the person covers. A word fails
when a letter is mostly hidden or too much of its ink is covered. The card
first moves vertically to the position with the fewest failing words; any
word still failing is drawn in front of the person (the lime rectangle stays
behind). Each block's decision is recorded in the plan's ``keyword_cards``.

Motion, measured frame by frame on VEED's export: the card text appears dark
("ghost"); about 0.15 s later the lime rectangle wipes in from its right edge
(quadratic ease-out over 0.136 s while sliding 5.8% of the frame width into
place); everything cuts out with the phrase.

Execution reuses the compositor's headline blocks: ``states`` lists the card
words clipped behind the person, ``card_states`` draws all card words flat
(no shadow, outline or backplate). The compositor mattes the speaker on every
output frame at full resolution (``_1_understanding.person_matte``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

import numpy as np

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
# Readability: a letter is hidden when the person covers more than half its
# ink; a word fails when any letter is hidden or more than a quarter of its
# ink is covered, on more than a fifth of the block's sampled frames.
LETTER_HIDDEN_SHARE = .5
WORD_MAX_COVERED_SHARE = .25
FAILING_FRAME_SHARE = .2
# Vertical card positions tried (fractions of the frame height from VEED's),
# nearest first, within this band of the frame.
CARD_SHIFTS = (0., -.04, .04, -.08, .08, -.12, .12, .16, .2)
CARD_BAND = (.03, .88)
# Coverage is measured on a quarter-resolution canvas (person maps are coarser).
COVERAGE_SCALE = .25
# Subtitle line, measured on the 1282x720 export: baseline 89.9% down the
# frame (Inter x-height 4.7% of the height; the template's font size matches).
SUBTITLE_BASELINE_RATIO = .899
SUBTITLE_MAX_WIDTH_RATIO = .9
# Phrases this short go on the card, where they stay large; longer ones would
# shrink to a thin strip, so they use the subtitle line instead.
CARD_MAX_CHARS = 18
CARD_MAX_WORDS = 3
_PUNCT = ".,!?;:\"“”‘’…"


@dataclass(frozen=True)
class CardChoice:
    caption_index: int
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


def card_text(texts: list[str]) -> str:
    """The phrase as the card shows it: lower case, punctuation kept."""
    return " ".join(t.strip() for t in texts if t.strip()).lower()


def choose_cards(plans, states) -> list[CardChoice]:
    """The short blocks shown on the card, for their whole display interval."""
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    choices = []
    for ci, plan in enumerate(plans):
        text = card_text([w.text for w in plan.caption.words])
        if not any(c.isalnum() for c in text):
            continue
        if len(text) > CARD_MAX_CHARS or len(text.split()) > CARD_MAX_WORDS:
            continue
        shown = [s for s in states if starts[ci] - 1e-6 <= s.start < starts[ci + 1] and s.rendered_words]
        if not shown:
            continue
        choices.append(CardChoice(ci, text, min(s.start for s in shown), max(s.end for s in shown)))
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


def card_word_slots(text, geometry: CardGeometry):
    """(word, renderer slot x) for each word of the card text, as one spaced line."""
    from magic_hour_subtitles._3_creative.typography.typography import load_font, measure_text
    path = card_font_path()
    font = load_font(path, geometry.font_px)
    run = measure_text(path, geometry.font_px, text)
    # Line origin from the whole-text slot (renderer convention, see fit_card).
    origin = geometry.x - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    slots, cursor = [], 0
    for word in text.split(" "):
        start = text.index(word, cursor)
        cursor = start + len(word)
        word_run = measure_text(path, geometry.font_px, word)
        left = origin + font.getlength(text[:start])
        slots.append((word, round(left + (min(0, word_run.bbox[0]) + max(word_run.advance, word_run.bbox[2])) / 2)))
    return slots


def letter_masks(word, slot_x, baseline, font_px, canvas_size, scale=COVERAGE_SCALE):
    """Boolean ink mask of each letter (letters and digits only) on a scaled canvas."""
    from PIL import Image, ImageDraw
    from magic_hour_subtitles._3_creative.typography.typography import load_font, measure_text
    path = card_font_path()
    size = max(4, round(font_px * scale))
    font = load_font(path, size)
    run = measure_text(path, size, word)
    origin = slot_x * scale - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    width, height = canvas_size
    previous = np.zeros((height, width), bool)
    masks = []
    for k in range(1, len(word) + 1):
        image = Image.new("L", (width, height))
        ImageDraw.Draw(image).text((origin, baseline * scale), word[:k], font=font, anchor="ls", fill=255)
        ink = np.asarray(image) >= 128
        letter = ink & ~previous
        previous = ink | previous
        if word[k - 1].isalnum():
            masks.append(letter)
    return masks


def word_coverage(letters, person) -> tuple[float, int]:
    """(share of the word's ink the person covers, letters more than half hidden)."""
    ink = sum(int(m.sum()) for m in letters)
    if not ink:
        return 0., 0
    covered = sum(int((m & person).sum()) for m in letters)
    hidden = sum(1 for m in letters if m.any() and (m & person).sum() > LETTER_HIDDEN_SHARE * m.sum())
    return covered / ink, hidden


def word_readable(covered_share: float, hidden_letters: int) -> bool:
    return hidden_letters == 0 and covered_share <= WORD_MAX_COVERED_SHARE


def _person_masks(analyses, start, end, canvas_size):
    """Sampled person masks shown during [start, end) on the coverage canvas."""
    import cv2
    frames = [f for f in analyses if start - 1e-6 <= f.timestamp < end]
    if not frames and analyses:
        frames = [min(analyses, key=lambda f: abs(f.timestamp - start))]
    masks = []
    for frame in frames:
        person = frame.person_map
        if not isinstance(person, np.ndarray) or person.ndim != 2 or not person.size:
            continue
        masks.append(cv2.resize(person, canvas_size, interpolation=cv2.INTER_LINEAR) >= 128)
    return masks


def _measure_words(words, geometry, persons, canvas_size):
    """Per card word: (worst covered share, most hidden letters, fails on too many frames)."""
    result = []
    for word, slot in words:
        letters = letter_masks(word, slot, geometry.baseline, geometry.font_px, canvas_size)
        measured = [word_coverage(letters, person) for person in persons] or [(0., 0)]
        failing = sum(1 for share, hidden in measured if not word_readable(share, hidden))
        result.append((max(s for s, _ in measured), max(h for _, h in measured),
                       failing > FAILING_FRAME_SHARE * len(measured)))
    return result


def _shifted(geometry: CardGeometry, dy: int) -> CardGeometry:
    x0, y0, x1, y1 = geometry.card
    return replace(geometry, baseline=geometry.baseline + dy, card=(x0, y0 + dy, x1, y1 + dy))


def place_card(choice: CardChoice, geometry: CardGeometry, video, analyses):
    """Card position with the fewest failing words, and the words drawn in front.

    Returns (geometry, words with slots, in-front word indices, record).
    """
    canvas = (max(1, round(video.width * COVERAGE_SCALE)), max(1, round(video.height * COVERAGE_SCALE)))
    persons = _person_masks(analyses, choice.start, choice.end, canvas)
    best = None
    for shift in CARD_SHIFTS:
        candidate = _shifted(geometry, round(shift * video.height))
        if candidate.card[1] < CARD_BAND[0] * video.height or candidate.card[3] > CARD_BAND[1] * video.height:
            continue
        words = card_word_slots(choice.text, candidate)
        measured = _measure_words(words, candidate, persons, canvas)
        failing = sum(1 for *_, fails in measured if fails)
        if best is None or failing < best[0]:
            best = (failing, candidate, words, measured)
        if not failing:
            break
    if best is None:
        words = card_word_slots(choice.text, geometry)
        best = (0, geometry, words, _measure_words(words, geometry, persons, canvas))
    _, placed, words, measured = best
    front = tuple(i for i, (*_, fails) in enumerate(measured) if fails)
    record = dict(shift_px=placed.card[1] - geometry.card[1], words=[dict(
        text=word, covered_share=round(share, 3), hidden_letters=hidden, in_front=i in front)
        for i, ((word, _), (share, hidden, _)) in enumerate(zip(words, measured))])
    return placed, words, front, record


def _subtitle_line(state, style, video):
    """The block's words on VEED's fixed subtitle line.

    VEED never moves or resizes this line: one baseline, one size, centred. It
    keeps the layout's word spacing at full size and drops per-state
    readability support (VEED draws plain white text with no backing).
    """
    from magic_hour_subtitles._3_creative.typography.typography import measure_word
    kept = list(state.rendered_words)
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
    """Show each block in one place, card or subtitle line; return states, compositor, records."""
    from magic_hour_subtitles._3_creative.placement.occlusion_policy import MAX_DROPOUT_FRAMES
    choices = choose_cards(plans, states)
    carded = {c.caption_index for c in choices}
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    block_of = [next((i for i in range(len(plans)) if starts[i] - 1e-6 <= s.start < starts[i + 1]), None)
                for s in states]
    # Each line is shown whole for its phrase: every state of a block takes
    # the block's complete line (its fullest approved state).
    full = {}
    for ci, state in zip(block_of, states):
        if ci is not None and len(state.rendered_words) >= len(full.get(ci, ())):
            full[ci] = state.rendered_words
    lines = []
    for ci, state in zip(block_of, states):
        if ci in carded:
            lines.append(replace(state, rendered_words=[], visual_style=None))
            continue
        if ci is not None and state.rendered_words:
            state = replace(state, rendered_words=list(full[ci]))
        lines.append(_subtitle_line(state, style, video))
    fps = min(30., max(1., video.fps))
    # With video analysis the card goes behind the speaker, matted per frame.
    behind = bool(analyses)
    cards, records = [], []
    for choice in choices:
        geometry = fit_card(choice.text, video)
        if behind:
            geometry, words, front, placement = place_card(choice, geometry, video, analyses)
        else:
            words, front, placement = card_word_slots(choice.text, geometry), None, dict(shift_px=0, words=[])
        cards.append((choice, geometry, words, front))
        records.append(dict(text=choice.text, caption_index=choice.caption_index,
            start=round(choice.start, 3), end=round(choice.end, 3), font_px=geometry.font_px,
            card=list(geometry.card), mode="BEHIND_SUBJECT" if behind else "FOREGROUND", **placement))
    result, blocks = _splice_cards(lines, cards, style, video, fps)
    compositor = dict(behind_subject=any(b["mode"] == "BEHIND_SUBJECT" for b in blocks),
        headline_blocks=tuple(blocks),
        frame_analyses=[replace(f, foreground_map=f.person_map, clutter_map=None, motion_map=None,
            gray_map=None, text_gray_map=None, chroma=None, face_map=None, face_boxes=(),
            face_directions=(), product_map=None, product_boxes=()) for f in analyses],
        headline_mask_max_dropout_frames=MAX_DROPOUT_FRAMES, dense_person_matte=True,
        # Tracked and edge-matted: crisp hair, little flicker (docs/TEMPLATES.md).
        person_matte_backend="sam2")
    return result, compositor, records


def _card_words(choice: CardChoice, geometry: CardGeometry, words, font_size: int) -> list[RenderedWord]:
    return [RenderedWord(text=word, x=slot, y=geometry.baseline, scale=geometry.font_px / font_size,
        font_role=FontRole.HIGHLIGHT, asr_start=choice.start, asr_end=choice.end,
        raw_start=choice.start, raw_end=choice.end, aligned_start=choice.start,
        aligned_end=choice.end, visual_reveal_time=choice.start,
        resolved_font_path=card_font_path(), resolved_color=TEXT_COLOR) for word, slot in words]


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
    """Split states at card frame boundaries and add each card's words and rectangle.

    ``cards`` holds (choice, geometry, words, in-front word indices, or None
    when the whole card is drawn in front). Gaps inside a card interval get
    card-only states. Returns the new states and one compositor headline block
    per card.
    """
    if not cards:
        return list(states), []
    frames = {id(choice): _card_frames(choice, geometry, video, fps) for choice, geometry, *_ in cards}
    cuts_all = sorted({t for segs in frames.values() for a, b, _ in segs for t in (a, b)})
    result = []
    for state in sorted(states, key=lambda s: s.start):
        cuts = sorted({state.start, state.end, *(t for t in cuts_all if state.start < t < state.end)})
        result.extend(replace(state, start=a, end=b) for a, b in zip(cuts, cuts[1:]))
    for choice, *_ in cards:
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
    for choice, geometry, words, front in cards:
        rows, card_rows = [], []
        _, y0, _, y1 = geometry.card
        for i, state in enumerate(result):
            if not (choice.start - 1e-6 <= state.start and state.end <= choice.end + 1e-6):
                continue
            rect = next((r for a, b, r in frames[id(choice)] if a - 1e-6 <= state.start < b - 1e-6), None)
            added = _card_words(choice, geometry, words, (state.visual_style or style).font_size)
            lines = state.decoration_lines
            if rect is not None:
                # The card rectangle is a horizontal line of thickness h; a wide
                # line covers y - (h - 1) // 2 onwards, so this fills y0..y1 - 1.
                lines = (*lines, ResolvedDecorationLine(x1=rect[0], x2=rect[1], y=y0 + (y1 - y0 - 1) // 2,
                                                        thickness=y1 - y0, color=CARD_COLOR))
            first = len(state.rendered_words)
            indices = tuple(range(first, first + len(added)))
            result[i] = replace(state, rendered_words=[*state.rendered_words, *added], decoration_lines=lines)
            card_rows.append((state.start, indices))
            rows.append((state.start, () if front is None else
                         tuple(index for k, index in enumerate(indices) if k not in front)))
        if rows:
            blocks.append(dict(start=choice.start, end=choice.end,
                               mode="FOREGROUND" if front is None else "BEHIND_SUBJECT",
                               states=tuple(rows), card_states=tuple(card_rows)))
    return result, blocks
