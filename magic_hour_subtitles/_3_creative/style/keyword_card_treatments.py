"""Lime keyword card: one or two spoken keywords on a huge card behind the speaker.

Experiment (template ``lime_card``). The subtitle line is planned, placed and
contrast-approved like any reading-line template; this pass then adds a second,
simultaneous layer to the approved states: a lime card (a resolved decoration
line) carrying the block's most prominent word in huge black type. The keyword
is duplicated: it stays in the subtitle line too.

Execution reuses the compositor's headline blocks. Card words are drawn flat
(no shadow, outline or backplate) through ``card_states``; ``states`` lists the
words clipped behind the person mask. Each card is placed where the person
covers at most ``MAX_OCCLUDED_GLYPH_SHARE`` of its glyph area (largest size
first). If no candidate achieves that, the whole card may be drawn in front
of the speaker only where it covers no face or head; otherwise the phrase gets
no card.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, floor

import numpy as np
from PIL import Image, ImageDraw

from magic_hour_subtitles._2_speech.prominence import _STRESS_MARGIN_WORDS
from magic_hour_subtitles.core.models import FontRole, RenderedWord, ResolvedDecorationLine, SubtitleState

CARD_COLOR = "#B6FF3A"
KEYWORD_COLOR = "#000000"
KEYWORD_FONT_KEY = "library_inter_static_inter_28pt_blackitalic"
# Legibility threshold, per letter: behind the speaker, no letter may lose more
# than this share of its ink to the person mask (90th percentile over the
# card's life). A whole-word share hides which letter is lost: on the template
# windows 14% of the word was enough to erase an initial ("_mbition"), and
# VEED's cards lose whole letters ("sp_cific"). A quarter of one letter keeps
# every letter shape recognisable.
MAX_OCCLUDED_GLYPH_SHARE = .25
# Nominal keyword size and padding, as fractions of frame height / font size.
KEYWORD_HEIGHT_RATIO = .34
MIN_KEYWORD_HEIGHT_RATIO = .12
CARD_PAD_X_EM = .14
CARD_PAD_Y_EM = .07
# Fraction of frame height above the card (VEED's card starts at about 13%).
CARD_TOP_RATIO = .12
MIN_CARD_SECONDS = .6
# Without a legible behind-speaker fit, a card may be drawn in front only where
# it covers no detected face/head (at most this share of the card, any sample);
# otherwise the phrase has no card.
MAX_FRONT_CARD_HEAD_SHARE = .01
MASK_MIN_CONFIDENCE = .75
MASK_DILATE, MASK_BLUR = 2, 5
SAMPLE_FPS = 6.
# Short words that read as one unit with the keyword after them ("i believe").
LEAD_WORDS = frozenset({"i", "i'm", "of", "at", "so", "too", "not"})
# Fillers, contractions and light verbs that carry no meaning on their own.
NON_CARD_WORDS = frozenset({"yeah", "okay", "ok", "like", "kind", "lot", "thing", "things", "one",
                            "say", "said", "get", "got", "took", "saw", "know", "mean", "actually",
                            "can't", "don't", "didn't", "won't", "isn't", "wasn't", "it's", "that's",
                            "you're", "i'm", "i've", "we're", "they're"})
_STRIP = ".,!?;:\"“”‘…"


@dataclass(frozen=True)
class CardChoice:
    caption_index: int
    word_indices: tuple[int, ...]
    text: str
    start: float
    end: float
    word_onset: float
    score: float


def sentence_case_words(words):
    """Display sentence case for the subtitle line: the pronoun I and sentence starts.

    Unpunctuated lower-case ASR otherwise shows "i'm sure". Timing is unchanged.
    """
    result, sentence_start = [], True
    for word in words:
        text = word.text
        bare = text.strip(_STRIP).lower()
        if bare == "i" or bare.startswith(("i'", "i’")):
            text = text.replace("i", "I", 1)
        elif sentence_start and text[:1].isalpha():
            text = text[0].upper() + text[1:]
        sentence_start = text.rstrip("\"”’").endswith((".", "!", "?"))
        result.append(replace(word, text=text) if text != word.text else word)
    return result


def keyword_font_path() -> str:
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
    return str(FONT_REGISTRY[KEYWORD_FONT_KEY].path)


def choose_card_words(plans, word_prominence, states) -> list[CardChoice]:
    """One card per caption block from its prominence winner, timed to speech.

    Only content words qualify (not the words prominence treats as needing
    extra stress evidence, "very", "will", "that", nor ``NON_CARD_WORDS``);
    a block without one has no card.

    Onset is the first card word's spoken start; the card leaves with its
    phrase (the block's last subtitle state), never overlapping the next card.
    """
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    choices = []
    for ci, plan in enumerate(plans):
        words = plan.caption.words
        scores = list(word_prominence[ci]) if ci < len(word_prominence or ()) else []
        candidates = [s for s in scores if _clean(words[s.word_index].text)
                      and _clean(words[s.word_index].text) not in _STRESS_MARGIN_WORDS | NON_CARD_WORDS
                      and s.semantic_score > 0]
        if not candidates:
            continue
        best = max(candidates, key=lambda s: (s.selected, s.score))
        indices = (best.word_index,)
        lead = best.word_index - 1
        if lead >= 0 and _clean(words[lead].text) in LEAD_WORDS and _clean(words[best.word_index].text) not in LEAD_WORDS:
            indices = (lead, best.word_index)
        text = " ".join(_clean(words[i].text) for i in indices)
        phrase_end = max((s.end for s in states if starts[ci] <= s.start < starts[ci + 1]),
                         default=plan.caption.end)
        onset = words[indices[0]].start
        choices.append(CardChoice(ci, indices, text, onset, max(phrase_end, onset + MIN_CARD_SECONDS),
                                  onset, best.score))
    result = []
    for i, choice in enumerate(choices):
        end = choice.end if i + 1 == len(choices) else min(choice.end, choices[i + 1].start)
        if end - choice.start >= MIN_CARD_SECONDS / 2:
            result.append(replace(choice, end=end))
    return result


def _clean(text: str) -> str:
    return text.strip().strip(_STRIP).lower()


@dataclass(frozen=True)
class CardGeometry:
    name: str
    font_px: int
    x: int  # keyword slot centre (renderer convention)
    baseline: int
    card: tuple[int, int, int, int]  # x0, y0, x1, y1


def fit_card(text, video, safe, *, align="center", scale=1., top_ratio=CARD_TOP_RATIO) -> CardGeometry:
    """Measured fit: padded ink box inside the safe area, never touching the card edge."""
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    path = keyword_font_path()
    left, top, right, bottom = safe
    size = max(8, round(video.height * KEYWORD_HEIGHT_RATIO * scale))
    for _ in range(40):
        run = measure_text(path, size, text)
        ref = measure_text(path, size, "lhgy")  # constant card height per size
        pad_x, pad_y = ceil(size * CARD_PAD_X_EM), ceil(size * CARD_PAD_Y_EM)
        ink_w = run.bbox[2] - run.bbox[0]
        width = ink_w + 2 * pad_x
        y_top = min(run.bbox[1], ref.bbox[1]) - pad_y
        y_bottom = max(run.bbox[3], ref.bbox[3]) + pad_y
        if width <= right - left and y_bottom - y_top <= bottom - top:
            break
        size = max(8, floor(size * min(.97, (right - left) / max(1, width))))
    if size < video.height * MIN_KEYWORD_HEIGHT_RATIO:
        raise ValueError(f"Keyword card '{text}' cannot fit inside the safe area")
    x0 = left if align == "left" else right - width if align == "right" else round((left + right - width) / 2)
    card_top = max(top, round(video.height * top_ratio))
    baseline = card_top - floor(y_top)
    card = (int(x0), int(card_top), int(x0 + width), int(ceil(baseline + y_bottom)))
    ink_x0 = x0 + pad_x
    # Renderer: draw origin = slot - (min(0,bbox0) + max(advance,bbox2)) / 2.
    origin = ink_x0 - run.bbox[0]
    slot = origin + (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    return CardGeometry(f"{align}@{scale:g}" + ("" if top_ratio == CARD_TOP_RATIO else "-top"), size, round(slot), int(baseline), card)


def letter_masks(text, geometry: CardGeometry, video):
    """Per-letter glyph masks cropped to the card: (box, [mask per visible letter])."""
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    run = measure_text(keyword_font_path(), geometry.font_px, text)
    origin = geometry.x - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
    x0, y0, x1, y1 = geometry.card
    letters = []
    for i, char in enumerate(text):
        if char.isspace():
            continue
        image = Image.new("L", (x1 - x0, y1 - y0))
        ImageDraw.Draw(image).text((origin - x0 + run.font.getlength(text[:i]), geometry.baseline - y0),
                                   char, font=run.font, anchor="ls", fill=255)
        mask = np.asarray(image) > 127
        if mask.any():
            letters.append(mask)
    return (x0, y0, x1, y1), letters


def occlusion(text, geometry: CardGeometry, video, masks) -> tuple[float, float]:
    """90th-percentile (worst-letter share, whole-word share) under the person mask."""
    (x0, y0, x1, y1), letters = letter_masks(text, geometry, video)
    if not letters or not masks:
        return 0., 0.
    word = np.logical_or.reduce(letters)
    worst, total = [], []
    for mask in masks:
        person = mask[y0:y1, x0:x1] > 127
        worst.append(max(float((m & person).sum()) / m.sum() for m in letters))
        total.append(float((word & person).sum()) / word.sum())
    return float(np.percentile(worst, 90)), float(np.percentile(total, 90))


def head_masks(analyses, start, end, video):
    """Face/head evidence masks at output size for samples over [start, end]."""
    import cv2
    frames = [f for f in analyses if start - .25 <= f.timestamp <= end + .25]
    masks = []
    for frame in frames:
        face = frame.face_map
        if isinstance(face, np.ndarray) and face.size:
            masks.append(cv2.resize(face, (video.width, video.height), interpolation=cv2.INTER_NEAREST) > 127)
    return masks


def head_share(geometry: CardGeometry, heads) -> float:
    """Largest share of the card rectangle any face/head region covers."""
    x0, y0, x1, y1 = geometry.card
    return max((float(m[y0:y1, x0:x1].mean()) for m in heads), default=0.)


# Card sizes (fractions of the nominal keyword height) and alignments to try,
# largest first; VEED's centred full-size card is the first candidate.
CARD_SCALES = (1., .85, .7, .58, .48, .4)
CARD_ALIGNS = ("center", "left", "right")


# Card top edges: VEED's band, then the top of the safe area (above heads).
CARD_TOPS = (CARD_TOP_RATIO, 0.)


def _candidates(choice, words_text):
    texts = [choice.text] + ([words_text[-1]] if len(words_text) > 1 else [])
    for scale in CARD_SCALES:
        for text in texts:
            for top in CARD_TOPS:
                for align in CARD_ALIGNS:
                    yield text, align, scale, top


def plan_keyword_cards(states, plans, word_prominence, video, analyses, safe, style):
    """Add card layers to approved states; return states, compositor settings, records.

    Modes: BEHIND_SUBJECT (glyph occlusion within the legibility threshold) or
    FOREGROUND (no candidate is legible behind the speaker, or no continuous
    person mask): the whole card is drawn in front at its least occluded fit.
    """
    from magic_hour_subtitles._3_creative.placement.occlusion_policy import (
        MAX_DROPOUT_FRAMES, TemporalMaskProvider, iter_dense_masks)
    choices = choose_card_words(plans, word_prominence, states)
    provider = TemporalMaskProvider(analyses, output_width=video.width, output_height=video.height,
        dilate=MASK_DILATE, blur=MASK_BLUR, mask_kind="person", min_confidence=MASK_MIN_CONFIDENCE)
    cards, records = [], []
    for choice in choices:
        times = np.arange(choice.start, choice.end, 1 / SAMPLE_FPS)
        masks = [m for m in (provider.mask_at(float(t)) for t in times) if m is not None] if analyses else []
        continuous = bool(analyses) and len(masks) == len(times)
        if continuous:
            try:
                fps = max(30, round(video.fps))
                _, _, dense = iter_dense_masks(provider, [], replace(video, fps=fps, duration=choice.end),
                    max_fps=fps, active_intervals=[(choice.start, choice.end)], require_continuity=True)
                for _ in dense:
                    pass
            except ValueError:
                continuous = False
        words_text = choice.text.split(" ")
        measured = []
        for text, align, scale, top in _candidates(choice, words_text):
            try:
                geometry = fit_card(text, video, safe, align=align, scale=scale, top_ratio=top)
            except ValueError:
                continue
            share, word_share = occlusion(text, geometry, video, masks) if continuous else (0., 0.)
            measured.append((text, geometry, share, word_share))
            if share <= MAX_OCCLUDED_GLYPH_SHARE:
                break
        if not measured:
            continue
        text, geometry, share, word_share = min(measured, key=lambda m: (m[2] > MAX_OCCLUDED_GLYPH_SHARE, m[2]))
        mode = "BEHIND_SUBJECT" if continuous and share <= MAX_OCCLUDED_GLYPH_SHARE else "FOREGROUND"
        if mode == "FOREGROUND" and analyses:
            # A card in front may cover a gesture, never a head: take the
            # largest candidate clear of every detected face/head region.
            heads = head_masks(analyses, choice.start, choice.end, video)
            front = next(((t, g, head_share(g, heads)) for t, g, *_ in measured
                          if head_share(g, heads) <= MAX_FRONT_CARD_HEAD_SHARE), None)
            if front is None:
                records.append(dict(text=choice.text, caption_index=choice.caption_index,
                    word_onset=round(choice.word_onset, 3), mode="SKIPPED", person_mask=continuous,
                    best_letter_occluded_p90=round(share, 4),
                    centered_letter_occluded_p90=round(measured[0][2], 4),
                    centered_word_occluded_p90=round(measured[0][3], 4)))
                continue
            text, geometry, _ = front
            share = word_share = 0.
        if text != choice.text:
            choice = replace(choice, text=text)
        cards.append((choice, geometry, mode))
        records.append(dict(text=choice.text, caption_index=choice.caption_index,
            word_onset=round(choice.word_onset, 3), start=round(choice.start, 3), end=round(choice.end, 3),
            placement=geometry.name, font_px=geometry.font_px, card=list(geometry.card), mode=mode,
            person_mask=continuous, letter_occluded_p90=round(share, 4), word_occluded_p90=round(word_share, 4),
            centered_letter_occluded_p90=round(measured[0][2], 4),
            centered_word_occluded_p90=round(measured[0][3], 4),
            score=round(choice.score, 3)))
    states, blocks = _splice_cards(states, cards, style)
    compositor = dict(behind_subject=any(b["mode"] == "BEHIND_SUBJECT" for b in blocks),
        headline_blocks=tuple(blocks), frame_analyses=[replace(f, foreground_map=f.person_map,
            clutter_map=None, motion_map=None, gray_map=None, text_gray_map=None, chroma=None,
            face_map=None, face_boxes=(), face_directions=(), product_map=None, product_boxes=()) for f in analyses],
        mask_dilate=MASK_DILATE, mask_blur=MASK_BLUR, headline_mask_min_confidence=MASK_MIN_CONFIDENCE,
        headline_mask_max_dropout_frames=MAX_DROPOUT_FRAMES)
    return states, compositor, records


def card_layer(choice: CardChoice, geometry: CardGeometry, font_size: int):
    x0, y0, x1, y1 = geometry.card
    word = RenderedWord(text=choice.text, x=geometry.x, y=geometry.baseline, scale=geometry.font_px / font_size,
        font_role=FontRole.HIGHLIGHT, asr_start=choice.word_onset, asr_end=choice.end,
        raw_start=choice.word_onset, raw_end=choice.end, aligned_start=choice.word_onset,
        aligned_end=choice.end, visual_reveal_time=choice.start,
        resolved_font_path=keyword_font_path(), resolved_color=KEYWORD_COLOR)
    # A horizontal line of thickness h centred on y is the card rectangle.
    line = ResolvedDecorationLine(x1=x0, x2=x1, y=round((y0 + y1) / 2), thickness=y1 - y0, color=CARD_COLOR)
    return word, line


def _splice_cards(states, cards, style):
    """Split states at card boundaries and add each card's word and rectangle.

    Gaps inside a card interval get card-only states. Returns the new states
    and one compositor headline block per card.
    """
    if not cards:
        return list(states), []
    result = []
    timeline = sorted(states, key=lambda s: s.start)
    for state in timeline:
        cuts = sorted({state.start, state.end, *(t for c, _, _ in cards for t in (c.start, c.end)
                                                    if state.start < t < state.end)})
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
    for choice, geometry, mode in cards:
        rows, card_rows = [], []
        for i, state in enumerate(result):
            if not (choice.start - 1e-6 <= state.start and state.end <= choice.end + 1e-6):
                continue
            word, line = card_layer(choice, geometry, (state.visual_style or style).font_size)
            index = len(state.rendered_words)
            result[i] = replace(state, rendered_words=[*state.rendered_words, word],
                                decoration_lines=(*state.decoration_lines, line))
            card_rows.append((state.start, (index,)))
            rows.append((state.start, (index,) if mode == "BEHIND_SUBJECT" else ()))
        if rows:
            blocks.append(dict(start=choice.start, end=choice.end, mode=mode,
                               states=tuple(rows), card_states=tuple(card_rows)))
    return result, blocks
