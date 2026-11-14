"""Deterministic accent color per caption block: character, then shot, then gold.

A block's character (``character_colors.resolve_block_characters``) gives its
color when usable. A known neutral/uncertain character or ambiguous speaker
keeps the authored accent. Only a block without a character uses its shot: a subject-focused shot
takes its subject's dominant vivid hue, otherwise the scene's dominant vivid
hue when it covers a meaningful share of the frame. Grey, near-black and
skin-tone pixels never count. Failing all, the authored accent is kept. Only
accent word colors change: fonts, scale, rows, timing and motion are untouched.
"""
import colorsys
from dataclasses import replace

import numpy as np

from ..style.readability import color_luma, relative_luma

# Frames decoded per shot and their working width (px).
SAMPLES_PER_SHOT = 3
SAMPLE_WIDTH = 160
# OpenCV HSV (H 0-180, S/V 0-255). Vivid: saturated, not near-black, and
# with enough absolute chroma (max-min channel) that dark compression noise
# never counts. Graded film keeps saturated reds dark, so value stays low.
MIN_VIVID_SATURATION = 100
MIN_VIVID_VALUE = 30
MIN_VIVID_CHROMA = 24
# Skin: lit warm hues (0-50 deg) with moderate saturation, excluded so faces
# never tint the accent. Strongly saturated or dark reds/oranges still count.
SKIN_MAX_HUE = 25
SKIN_MAX_SATURATION = 165
SKIN_MIN_VALUE = 80
# Letterbox rows/columns (every channel at most this) are not picture.
LETTERBOX_MAX = 20
# 30-degree hue bins, centred on red so it never splits across 0/360.
HUE_BINS = 12
# Generic scene: the winning hue must cover this share of the picture
# (letterbox excluded).
MIN_AREA_SHARE = .08
# Subject-focused: detected person/character pixels (the vision pass's
# person or foreground masks) cover this share of the picture; then the
# subject's winning hue must cover this share of the subject's own pixels.
SUBJECT_MIN_SHARE = .10
SUBJECT_MIN_HUE_SHARE = .15
# Accent variety: a shot's next hue must cover this share of its picture.
NEXT_HUE_MIN_SHARE = .03
# Accent lightness/saturation (HLS); lightness rises until readable.
ACCENT_LIGHTNESS = .6
MAX_ACCENT_LIGHTNESS = .76
ACCENT_SATURATION = .88
# Sara's black shadow carries the glyph edge, so a same-hue accent must be
# large-text readable (3:1) against the shadow-darkened backdrop and still
# clearly lighter (1.5:1) than the raw backdrop it sits on.
MIN_SHADOW_CONTRAST = 3.
MIN_BACKDROP_CONTRAST = 1.5
SHADOW_ALPHA = 220
# Caption band (left, top, right, bottom fractions of frame) whose median
# luma stands for the backdrop; templates reading elsewhere pass their own.
CAPTION_BAND = (.2, .45, .8, .85)
HUE_NAMES = ("red", "orange", "yellow", "yellow-green", "green", "green-teal",
             "teal", "azure", "blue", "violet", "magenta", "rose")



def shots_from_analyses(analyses, duration):
    """Shot intervals between the vision pass's scene cuts."""
    cuts = sorted({0., float(duration), *(float(f.timestamp) for f in analyses
                                          if f.scene_cut and 0 < f.timestamp < duration)})
    return list(zip(cuts, cuts[1:]))


def _subject_mask(analysis, shape, cv2):
    """Person or foreground (character, animal) pixels of one analysed frame."""
    maps = [m for m in (analysis.person_map, analysis.foreground_map)
            if isinstance(m, np.ndarray) and m.size]
    if not maps:
        return None
    maximum = 255. if np.issubdtype(maps[0].dtype, np.integer) else 1.
    union = np.any([m.astype(np.float32) >= maximum * .5 for m in maps], axis=0).astype(np.uint8)
    return cv2.resize(union, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def decode_shot_frames(path, shots, analyses=(), *, block_times=()):
    """Per shot, RGB frames (SAMPLE_WIDTH wide), subject masks and analyses.

    Frames are taken at analysed timestamps inside the shot, so each carries
    the vision pass's person/foreground mask and its FrameAnalysis; shots
    without analysed frames are sampled evenly with no mask or analysis (None).
    """
    import cv2
    from magic_hour_subtitles._0_media.frames import open_video_capture
    cap = open_video_capture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot decode frames for scene accent: {path}")
    frames, masks, used = [], [], []
    try:
        for start, end in shots:
            inside = [f for f in analyses if start <= f.timestamp < end]
            if inside:
                picks = {round(k * (len(inside) - 1) / max(1, SAMPLES_PER_SHOT - 1))
                         for k in range(SAMPLES_PER_SHOT)}
                # Long shots need evidence at each caption's moment, not only
                # at the beginning, middle and end of the entire shot.
                picks.update(min(range(len(inside)), key=lambda i: abs(inside[i].timestamp - t))
                             for t in block_times if start <= t < end)
                picks = sorted(picks)
                points = [(inside[i].timestamp, inside[i]) for i in picks]
            else:
                points = [(start + (end - start) * (k + 1) / (SAMPLES_PER_SHOT + 1), None)
                          for k in range(SAMPLES_PER_SHOT)]
            shot, shot_masks, shot_analyses = [], [], []
            for timestamp, analysis in points:
                cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ok, frame = cap.read()
                if ok:
                    height = max(1, round(frame.shape[0] * SAMPLE_WIDTH / frame.shape[1]))
                    rgb = cv2.cvtColor(cv2.resize(frame, (SAMPLE_WIDTH, height),
                                                  interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    shot.append(rgb)
                    shot_masks.append(_subject_mask(analysis, rgb.shape, cv2) if analysis else None)
                    shot_analyses.append(analysis)
            frames.append(shot)
            masks.append(shot_masks)
            used.append(shot_analyses)
    finally:
        cap.release()
    return frames, masks, used


def _hex(rgb):
    return "#" + "".join(f"{round(v * 255):02X}" for v in rgb)


def _contrast(color, luma):
    a, b = color_luma(color), luma
    return (max(a, b) + .05) / (min(a, b) + .05)


def _backdrop_luma(frames, band=CAPTION_BAND):
    """Brightest median relative luma of the caption band across the shot."""
    left, top, right, bottom = band
    values = []
    for rgb in frames:
        h, w = rgb.shape[:2]
        band = rgb[int(top * h):max(int(top * h) + 1, int(bottom * h)),
                   int(left * w):max(int(left * w) + 1, int(right * w))].reshape(-1, 3)
        values.append(float(np.median(relative_luma(band) @ np.array((.2126, .7152, .0722)))))
    return max(values)


def _picture(rgb):
    """Slices of the frame without letterbox/pillarbox bars (all if all dark)."""
    rows = np.flatnonzero(rgb.max(axis=(1, 2)) > LETTERBOX_MAX)
    cols = np.flatnonzero(rgb.max(axis=(0, 2)) > LETTERBOX_MAX)
    if not rows.size or not cols.size:
        return slice(None), slice(None)
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def _circular_mean_hue(hue):
    """Mean of OpenCV hues (0-179) as a 0-1 hue, wrapping around red."""
    angles = np.radians(hue * 2.)
    return float(np.degrees(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())) % 360) / 360


def _dominant_hue(hue, vivid, bins, region):
    """Winning hue bin inside ``region``: (bin, share of region, circular mean hue)."""
    counts = np.bincount(bins[vivid & region], minlength=HUE_BINS)
    winner = int(np.argmax(counts))
    share = float(counts[winner] / max(1, int(region.sum())))
    pixels = hue[vivid & region & (bins == winner)]
    return winner, share, _circular_mean_hue(pixels) if pixels.size else 0.


def _readable_accent(mean_hue, backdrop):
    """A vivid tone of the hue, lightened until readable: (accent, evidence, readable)."""
    lightness = ACCENT_LIGHTNESS
    while True:
        accent = _hex(colorsys.hls_to_rgb(mean_hue, lightness, ACCENT_SATURATION))
        contrast = _contrast(accent, backdrop)
        shadow_contrast = _contrast(accent, backdrop * (1 - SHADOW_ALPHA / 255))
        readable = contrast >= MIN_BACKDROP_CONTRAST and shadow_contrast >= MIN_SHADOW_CONTRAST
        if readable or lightness >= MAX_ACCENT_LIGHTNESS - 1e-9:
            break
        lightness = min(MAX_ACCENT_LIGHTNESS, lightness + .04)
    return accent, dict(hue_degrees=round(mean_hue * 360, 1), backdrop_luma=round(backdrop, 3),
                        contrast=round(contrast, 2), shadow_contrast=round(shadow_contrast, 2)), readable


def _pixel_channels(pictures):
    """Flattened hue, chroma, skin, vivid and hue-bin arrays of RGB pictures."""
    import cv2
    rgb = np.concatenate([p.reshape(-1, 3) for p in pictures]).astype(int)
    hsv = np.concatenate([cv2.cvtColor(p, cv2.COLOR_RGB2HSV).reshape(-1, 3) for p in pictures]).astype(int)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    chroma = rgb.max(axis=1) - rgb.min(axis=1)
    skin = (hue <= SKIN_MAX_HUE) & (sat < SKIN_MAX_SATURATION) & (val >= SKIN_MIN_VALUE)
    vivid = ((sat >= MIN_VIVID_SATURATION) & (val >= MIN_VIVID_VALUE)
             & (chroma >= MIN_VIVID_CHROMA) & ~skin)
    bins = ((hue * 2 + 15) % 360) // (360 // HUE_BINS)
    return hue, skin, vivid, bins


def resolve_shot_accent(frames, fallback, masks=None, band=CAPTION_BAND):
    """One accent for a shot's frames (subject first, then scene), with the reason."""
    if not frames:
        return fallback, dict(source="fallback", reason="no decoded frames")
    masks = masks or [None] * len(frames)
    crops = [_picture(f) for f in frames]
    pictures = [np.ascontiguousarray(f[c]) for f, c in zip(frames, crops)]
    subject = np.concatenate([(m[c] if m is not None else np.zeros(p.shape[:2], bool)).ravel()
                              for m, c, p in zip(masks, crops, pictures, strict=True)])
    hue, skin, vivid, bins = _pixel_channels(pictures)
    backdrop = _backdrop_luma(frames, band)
    subject_share = float(subject.mean())
    evidence = dict(subject_share=round(subject_share, 3), vivid_share=round(float(vivid.mean()), 3),
                    skin_share=round(float(skin.mean()), 3))
    notes = []
    if subject_share >= SUBJECT_MIN_SHARE:
        winner, share, mean_hue = _dominant_hue(hue, vivid, bins, subject)
        evidence.update(subject_hue=HUE_NAMES[winner], subject_hue_share=round(share, 3))
        if share >= SUBJECT_MIN_HUE_SHARE:
            accent, measured, readable = _readable_accent(mean_hue, backdrop)
            if readable:
                return accent, dict(source="subject", reason=(
                    f"subject-focused ({subject_share:.0%} of picture); {HUE_NAMES[winner]} "
                    f"covers {share:.0%} of the subject"), **evidence, **measured)
            notes.append("subject hue not readable over the caption backdrop")
        else:
            notes.append(f"subject has no vivid hue over {SUBJECT_MIN_HUE_SHARE:.0%}")
    # Generic scene (or a colorless subject): the background's dominant hue,
    # as a share of the whole picture.
    winner, share, mean_hue = _dominant_hue(hue, vivid, bins, ~subject)
    share *= float((~subject).mean())
    evidence.update(hue_name=HUE_NAMES[winner], area_share=round(share, 3))
    if share < MIN_AREA_SHARE:
        return fallback, dict(source="fallback", reason="; ".join(
            [*notes, f"no vivid hue covers {MIN_AREA_SHARE:.0%} of the shot"]), **evidence)
    accent, measured, readable = _readable_accent(mean_hue, backdrop)
    evidence.update(measured)
    if not readable:
        return fallback, dict(source="fallback", reason="; ".join(
            [*notes, "scene hue not readable over the caption backdrop"]), **evidence)
    return accent, dict(source="scene", reason="; ".join(
        [*notes, f"dominant {HUE_NAMES[winner]} covers {share:.0%} of the shot"]), **evidence)


def _hue_bin(degrees):
    return int(((degrees + 15) % 360) // (360 // HUE_BINS))


def _hues_repeat(a, b):
    """Same or neighbouring 30-degree hue bin: reads as the same colour."""
    return min((a - b) % HUE_BINS, (b - a) % HUE_BINS) <= 1


def _next_shot_accent(frames, avoid, band):
    """The shot's strongest readable hue that does not repeat bin ``avoid``.

    Returns (accent, reason) or None. Hues are ranked over the whole picture,
    subject included, and each must cover ``NEXT_HUE_MIN_SHARE`` of it.
    """
    pictures = [np.ascontiguousarray(f[_picture(f)]) for f in frames]
    hue, _, vivid, bins = _pixel_channels(pictures)
    counts = np.bincount(bins[vivid], minlength=HUE_BINS)
    backdrop = _backdrop_luma(frames, band)
    for winner in (int(b) for b in np.argsort(counts)[::-1]):
        share = float(counts[winner] / max(1, bins.size))
        if share < NEXT_HUE_MIN_SHARE:
            return None
        if _hues_repeat(winner, avoid):
            continue
        accent, measured, readable = _readable_accent(_circular_mean_hue(hue[vivid & (bins == winner)]), backdrop)
        if readable:
            return accent, dict(source="variety", hue_name=HUE_NAMES[winner], area_share=round(share, 3),
                                reason=f"next hue {HUE_NAMES[winner]} covers {share:.0%} of the shot", **measured)
    return None


def _block_shot(plan, shots):
    """The shot covering most of the block's spoken span."""
    start, end = plan.caption.start, max(plan.caption.end, plan.caption.start + 1e-3)
    overlaps = [max(0., min(end, b) - max(start, a)) for a, b in shots]
    return int(np.argmax(overlaps)) if overlaps and max(overlaps) > 0 else None


def apply_scene_accents(plans, shots, shot_frames, authored, shot_masks=None, block_characters=None,
                        band=CAPTION_BAND, vary_repeats=False, shot_colors=True):
    """Recolor each block's authored-accent words: character, then shot, then authored.

    With ``shot_colors`` False, only characters recolor: a block without a
    character color keeps the authored accent instead of the shot's.

    With ``vary_repeats``, a shot color that repeats the hue of the last shown
    color (the authored accent does not count) takes the shot's next readable
    hue, else the authored accent; character colors never change.

    Returns the plans and one diagnostic record per block. Words whose color
    is not the authored accent (body text) are never changed.
    """
    from .character_colors import block_speaker
    shot_masks = shot_masks or [None] * len(shot_frames)
    block_characters = block_characters or [None] * len(plans)
    resolved = [resolve_shot_accent(frames, authored, masks, band)
                for frames, masks in zip(shot_frames, shot_masks, strict=True)]
    result, records, last_hue = [], [], None
    for index, (plan, person) in enumerate(zip(plans, block_characters, strict=True)):
        shot = _block_shot(plan, shots) if shots else None
        accent, reason = resolved[shot] if shot is not None else (authored, dict(source="fallback",
                                                                                 reason="no shots"))
        if not shot_colors:
            accent, reason = authored, dict(source="fallback", reason="template takes character colors only")
        if person is not None and person["hue"] is not None and shot is not None and shot_frames[shot]:
            spoken, measured, readable = _readable_accent(person["hue"], _backdrop_luma(shot_frames[shot], band))
            if readable:
                accent, reason = spoken, dict(source=person["source"], reason=(
                    f"{person['character']} ({person['how']}): {person['reason']}"), **measured)
            else:
                accent, reason = authored, dict(source="fallback",
                                                reason=f"{person['character']} color not readable over this shot")
        elif person is not None:
            # A known character keeps one look: without its own color it stays
            # on the authored accent instead of borrowing another person's.
            accent, reason = authored, dict(source="fallback",
                                            reason=f"{person['character']} ({person['how']}): {person['reason']}")
        if vary_repeats and any(w.color == authored for w in plan.resolved_word_styles):
            degrees = reason.get("hue_degrees")
            if (reason["source"] in ("scene", "subject") and last_hue is not None and degrees is not None
                    and _hues_repeat(_hue_bin(degrees), last_hue)):
                repeated = accent
                accent, reason = _next_shot_accent(shot_frames[shot], last_hue, band) or (authored, dict(
                    source="fallback", reason=f"{repeated} repeats the last accent; no other readable hue"))
            if reason["source"] != "fallback" and reason.get("hue_degrees") is not None:
                last_hue = _hue_bin(reason["hue_degrees"])
        reason = dict(reason, speaker=block_speaker(plan),
                      character=person["character"] if person is not None else None)
        if accent != authored:
            plan = replace(
                plan,
                resolved_word_styles=tuple(replace(w, color=accent) if w.color == authored else w
                                           for w in plan.resolved_word_styles),
                resolved_lines=tuple(replace(line, keyword_color=accent) if line.keyword_color == authored
                                     else line for line in plan.resolved_lines))
        has_accent = any(w.color == accent for w in plan.resolved_word_styles)
        result.append(plan)
        records.append(dict(block=index, start=round(plan.caption.start, 3), shot=shot,
                            shot_start=round(shots[shot][0], 3) if shot is not None else None,
                            accent=accent, has_accent_word=has_accent, **reason))
    return result, records
