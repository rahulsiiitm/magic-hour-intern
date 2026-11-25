"""Deterministic accent color per caption block: character, then background, then gold.

A block's character (``character_colors.resolve_block_characters``) gives its
color when usable and readable. A character without one (neutral, uncertain,
or a hue another character owns) takes the shot's background: the scene with
the people masked out, so a line never takes another person's color; without
person masks the background is unknown and the authored accent is kept. A
block without a character uses its shot: the subject's hue in a
subject-focused shot, then the shot's colors, those that stand out from the
color behind the words first. Scenery names its hue from soft saturation;
skin tones are excluded only inside people; grey and near-black never count.
Each candidate is tried as a vivid tone, then as a pale tint, and must be
lighter than what it sits on. Failing all, the authored accent is kept,
lightened until readable. ``finalize_accents_at_text`` re-checks the choice
on the pixels behind the words after layout. Only accent word colors change:
fonts, scale, rows, timing and motion are untouched.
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
# Scenery names its hue from this saturation (25%): anime skies and
# watercolor rooms sit at 20-35%. The accent is rebuilt as a vivid tone, so
# the source pixel only has to say which hue it is (Kaiju No. 8 ending,
# 2026-11-20: pale blues and greens never counted at 100).
MIN_SCENE_SATURATION = 64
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
# A hue that stands out from the caption backdrop (and a variety pick) must
# cover this share of the picture; others need MIN_AREA_SHARE.
NEXT_HUE_MIN_SHARE = .03
# A hue covering this share of the caption band is the color behind the
# words: candidates of another hue family stand out and rank first.
BACKDROP_HUE_MIN_SHARE = .25
# Accent lightness/saturation (HLS); lightness rises until readable.
ACCENT_LIGHTNESS = .6
MAX_ACCENT_LIGHTNESS = .76
# A readability rescue may go paler than a winning scene hue: the scene's
# next hue when its dominant one cannot be read, and the authored accent
# (kept in its own hue). On a yellow scene (relative luma .46) no vivid tone
# reaches the 1.5:1 backdrop bar; Sara's gold gets there near .82 lightness.
RESCUE_MAX_LIGHTNESS = .9
# Character colors only (Redline): a hue this close to the authored accent is not
# a second color. A red cape graded to 344 degrees rendered hot pink beside the
# template's red, and red-orange clothing rendered coral.
AUTHORED_FAMILY_DEGREES = 25.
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


def _lift(color, luma):
    """How much lighter ``color`` is than a backdrop of relative ``luma`` (below 1: darker).

    Sara-style captions are light text carried by a dark shadow, so an accent
    must be lighter than what it sits on; a darker accent on a white window
    (orange at 1.8:1 the other way) is not readable.
    """
    return (color_luma(color) + .05) / (luma + .05)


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


def _readable_accent(mean_hue, backdrop, max_lightness=MAX_ACCENT_LIGHTNESS):
    """A vivid tone of the hue, lightened until readable: (accent, evidence, readable)."""
    lightness = ACCENT_LIGHTNESS
    while True:
        accent = _hex(colorsys.hls_to_rgb(mean_hue, lightness, ACCENT_SATURATION))
        contrast = _lift(accent, backdrop)
        shadow_contrast = _lift(accent, backdrop * (1 - SHADOW_ALPHA / 255))
        readable = contrast >= MIN_BACKDROP_CONTRAST and shadow_contrast >= MIN_SHADOW_CONTRAST
        if readable or lightness >= max_lightness - 1e-9:
            break
        lightness = min(max_lightness, lightness + .04)
    return accent, dict(hue_degrees=round(mean_hue * 360, 1), backdrop_luma=round(backdrop, 3),
                        contrast=round(contrast, 2), shadow_contrast=round(shadow_contrast, 2)), readable


def _pixel_channels(pictures):
    """Flattened hue, chroma, skin, vivid and hue-bin arrays of RGB pictures.

    The strict reading used for people (``character_colors``): skin is
    excluded everywhere and only saturated pixels are vivid.
    """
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


def _scene_channels(pictures, subject):
    """Hue, colored-pixel and hue-bin arrays for scenery.

    Softer than ``_pixel_channels``: a pixel names its hue from
    ``MIN_SCENE_SATURATION`` (pale skies, watercolor rooms), and warm
    skin-like tones are excluded only inside ``subject`` (the people), so
    lamplight, hair and wallpaper count. Greys and near-blacks never count.
    """
    import cv2
    rgb = np.concatenate([p.reshape(-1, 3) for p in pictures]).astype(int)
    hsv = np.concatenate([cv2.cvtColor(p, cv2.COLOR_RGB2HSV).reshape(-1, 3) for p in pictures]).astype(int)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    chroma = rgb.max(axis=1) - rgb.min(axis=1)
    skin = (hue <= SKIN_MAX_HUE) & (sat < SKIN_MAX_SATURATION) & (val >= SKIN_MIN_VALUE)
    colored = ((sat >= MIN_SCENE_SATURATION) & (val >= MIN_VIVID_VALUE)
               & (chroma >= MIN_VIVID_CHROMA) & ~(skin & subject))
    bins = ((hue * 2 + 15) % 360) // (360 // HUE_BINS)
    return hue, colored, bins


def _shot_pixels(frames, masks):
    """A shot's scenery channels over its letterbox-free pictures, its subject mask and evidence."""
    masks = masks or [None] * len(frames)
    crops = [_picture(f) for f in frames]
    pictures = [np.ascontiguousarray(f[c]) for f, c in zip(frames, crops)]
    subject = np.concatenate([(m[c] if m is not None else np.zeros(p.shape[:2], bool)).ravel()
                              for m, c, p in zip(masks, crops, pictures, strict=True)])
    hue, colored, bins = _scene_channels(pictures, subject)
    evidence = dict(subject_share=round(float(subject.mean()), 3),
                    colored_share=round(float(colored.mean()), 3))
    return hue, colored, bins, subject, evidence


def _band_hue_bin(frames, masks, band):
    """The hue bin behind the captions: one covering ``BACKDROP_HUE_MIN_SHARE`` of the band, else None."""
    left, top, right, bottom = band
    masks = masks or [None] * len(frames)
    pictures, subjects = [], []
    for rgb, mask in zip(frames, masks, strict=True):
        h, w = rgb.shape[:2]
        rows = slice(int(top * h), max(int(top * h) + 1, int(bottom * h)))
        cols = slice(int(left * w), max(int(left * w) + 1, int(right * w)))
        pictures.append(np.ascontiguousarray(rgb[rows, cols]))
        subjects.append((mask[rows, cols] if mask is not None else np.zeros(pictures[-1].shape[:2], bool)).ravel())
    _, colored, bins = _scene_channels(pictures, np.concatenate(subjects))
    counts = np.bincount(bins[colored], minlength=HUE_BINS)
    winner = int(np.argmax(counts))
    return winner if counts[winner] >= BACKDROP_HUE_MIN_SHARE * bins.size else None


def _ranked_candidates(hue, colored, bins, region, backdrop_bin, source):
    """Hue candidates of ``region``, colors that stand out from the backdrop first.

    Shares are of the whole picture. A hue is a candidate when it covers
    ``MIN_AREA_SHARE``, or ``NEXT_HUE_MIN_SHARE`` when it stands out from the
    caption backdrop's hue (not the same or a neighbouring bin). Candidates
    that stand out come first, by share; the backdrop's own hue family last.
    """
    counts = np.bincount(bins[colored & region], minlength=HUE_BINS)
    total = max(1, bins.size)
    found = []
    for winner in (int(b) for b in np.argsort(counts, kind="stable")[::-1]):
        share = float(counts[winner] / total)
        if share < NEXT_HUE_MIN_SHARE:
            break
        stands_out = backdrop_bin is not None and not _hues_repeat(winner, backdrop_bin)
        if share < MIN_AREA_SHARE and not stands_out:
            continue
        mean = _circular_mean_hue(hue[colored & region & (bins == winner)])
        note = (f"{HUE_NAMES[winner]} covers {share:.0%} of the shot"
                + (f" and stands out from the {HUE_NAMES[backdrop_bin]} behind the words" if stands_out else ""))
        found.append((not stands_out if backdrop_bin is not None else False, -share,
                      dict(hue=round(mean * 360, 1), source=source, reason=note,
                           hue_name=HUE_NAMES[winner], area_share=round(share, 3))))
    return [c for *_, c in sorted(found, key=lambda item: item[:2])]


def _near_authored(degrees, authored):
    hue = colorsys.rgb_to_hls(*(int(authored[i:i + 2], 16) / 255 for i in (1, 3, 5)))[0] * 360
    return abs((degrees - hue + 180) % 360 - 180) <= AUTHORED_FAMILY_DEGREES


def _first_readable(candidates, backdrop, tiers=(MAX_ACCENT_LIGHTNESS, RESCUE_MAX_LIGHTNESS)):
    """The first candidate readable over ``backdrop``: vivid tones first, then pale ones.

    A character's own color is tried vivid and then pale before any other
    candidate, so a person keeps one color family (a paler blue, never the
    wall's orange). Returns (accent, record) or (None, None).
    """
    own = [c for c in candidates if str(c["source"]).startswith("character")]
    rest = [c for c in candidates if not str(c["source"]).startswith("character")]
    for group in (own, rest):
        for max_lightness in tiers:
            for candidate in group:
                accent, measured, readable = _readable_accent(candidate["hue"] / 360, backdrop, max_lightness)
                if readable:
                    return accent, dict({k: v for k, v in candidate.items() if k != "hue"}, **measured)
    return None, None


def _shot_candidates(frames, masks, band, *, people_masked):
    """Ordered candidates for a shot, its backdrop luma and evidence.

    ``people_masked`` (a character without a usable color): only the
    background behind the people, never a person's own color.
    """
    hue, colored, bins, subject, evidence = _shot_pixels(frames, masks)
    counts = np.bincount(bins[colored & ~subject], minlength=HUE_BINS)
    evidence.update(hue_name=HUE_NAMES[int(np.argmax(counts))],
                    area_share=round(float(counts.max() / max(1, bins.size)), 3))
    backdrop_bin = _band_hue_bin(frames, masks, band)
    evidence.update(backdrop_luma=round(_backdrop_luma(frames, band), 3),
                    backdrop_hue=HUE_NAMES[backdrop_bin] if backdrop_bin is not None else None)
    notes, candidates = [], []
    if people_masked:
        if not subject.any():
            return [], evidence, ["no person mask to separate the background"]
        return (_ranked_candidates(hue, colored, bins, ~subject, backdrop_bin, "background"),
                evidence, notes)
    subject_share = evidence["subject_share"]
    if subject_share >= SUBJECT_MIN_SHARE:
        winner, share, mean_hue = _dominant_hue(hue, colored, bins, subject)
        evidence.update(subject_hue=HUE_NAMES[winner], subject_hue_share=round(share, 3))
        if share >= SUBJECT_MIN_HUE_SHARE:
            candidates.append(dict(hue=round(mean_hue * 360, 1), source="subject", hue_name=HUE_NAMES[winner],
                                   reason=(f"subject-focused ({subject_share:.0%} of picture); {HUE_NAMES[winner]} "
                                           f"covers {share:.0%} of the subject")))
        else:
            notes.append(f"subject has no vivid hue over {SUBJECT_MIN_HUE_SHARE:.0%}")
    candidates += _ranked_candidates(hue, colored, bins, ~subject, backdrop_bin, "scene")
    return candidates, evidence, notes


def _resolve(frames, fallback, masks, band, *, people_masked):
    if not frames:
        return fallback, dict(source="fallback", reason="no decoded frames", candidates=[])
    candidates, evidence, notes = _shot_candidates(frames, masks, band, people_masked=people_masked)
    prefix = "background: " if people_masked else ""
    if not candidates:
        reason = notes or [f"no color covers {MIN_AREA_SHARE:.0%} of the shot"]
        return fallback, dict(source="fallback", reason=prefix + "; ".join(reason), candidates=[], **evidence)
    accent, chosen = _first_readable(candidates, evidence["backdrop_luma"])
    if accent is None:
        top = {k: candidates[0][k] for k in ("hue_name", "area_share") if k in candidates[0]}
        return fallback, dict(evidence, **top, source="fallback", candidates=candidates, reason=prefix + "; ".join(
            [*notes, "no candidate color reads over the caption backdrop"]))
    return accent, dict(evidence, **dict(chosen, candidates=candidates,
                                         reason=prefix + "; ".join([*notes, chosen["reason"]])))


def resolve_shot_accent(frames, fallback, masks=None, band=CAPTION_BAND):
    """One accent for a shot's frames (subject first, then scene colors), with the reason."""
    return _resolve(frames, fallback, masks, band, people_masked=False)


def resolve_background_accent(frames, fallback, masks=None, band=CAPTION_BAND):
    """The shot's background accent (people masked out), with the reason.

    For a block whose character has no usable color: the scene behind the
    people, never a person's own color. Without person masks the background
    cannot be separated from the people, so the fallback is kept.
    """
    return _resolve(frames, fallback, masks, band, people_masked=True)


def _readable_authored(color, backdrop):
    """``color`` lightened in its own hue and saturation until readable over ``backdrop``.

    Returns (color, lightened). An already readable color, or one no
    lightness up to ``RESCUE_MAX_LIGHTNESS`` makes readable, is unchanged.
    """
    if _is_readable(color, backdrop):
        return color, False
    hue, lightness, saturation = colorsys.rgb_to_hls(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    while lightness < RESCUE_MAX_LIGHTNESS - 1e-9:
        lightness = min(RESCUE_MAX_LIGHTNESS, lightness + .02)
        candidate = _hex(colorsys.hls_to_rgb(hue, lightness, saturation))
        if _is_readable(candidate, backdrop):
            return candidate, True
    return color, False


def _is_readable(color, backdrop):
    return (_lift(color, backdrop) >= MIN_BACKDROP_CONTRAST
            and _lift(color, backdrop * (1 - SHADOW_ALPHA / 255)) >= MIN_SHADOW_CONTRAST)


def _hue_bin(degrees):
    return int(((degrees + 15) % 360) // (360 // HUE_BINS))


def _hues_repeat(a, b):
    """Same or neighbouring 30-degree hue bin: reads as the same colour."""
    return min((a - b) % HUE_BINS, (b - a) % HUE_BINS) <= 1


def _color_hue_bin(color):
    return _hue_bin(colorsys.rgb_to_hls(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))[0] * 360)


def _block_shot(plan, shots):
    """The shot covering most of the block's spoken span."""
    start, end = plan.caption.start, max(plan.caption.end, plan.caption.start + 1e-3)
    overlaps = [max(0., min(end, b) - max(start, a)) for a, b in shots]
    return int(np.argmax(overlaps)) if overlaps and max(overlaps) > 0 else None


def apply_scene_accents(plans, shots, shot_frames, authored, shot_masks=None, block_characters=None,
                        band=CAPTION_BAND, vary_repeats=False, shot_colors=True):
    """Recolor each block's authored-accent words: character, then background or shot, then authored.

    Each block gets ordered candidates: its character's color when it has
    one, then (with ``shot_colors``) the background behind the people for a
    character, or the shot's colors for a block without one. The first that
    reads over the shot's caption band is provisional; ``finalize_accents_at_text``
    re-checks it where the words land. With ``shot_colors`` False (Redline)
    only a character recolors, with a vivid tone or not at all (no pale tint),
    and a hue near the authored accent keeps the authored accent.

    With ``vary_repeats``, a shot color that repeats the hue of the last shown
    color (the authored accent does not count) takes the next readable
    candidate of another hue, else the authored accent when it is another
    color, else stays; character colors never change.

    Returns the plans and one diagnostic record per block, with its
    candidates. Words whose color is not the authored accent never change.
    """
    from .character_colors import block_speaker
    shot_masks = shot_masks or [None] * len(shot_frames)
    block_characters = block_characters or [None] * len(plans)
    shot_resolved = [resolve_shot_accent(frames, authored, masks, band)
                     for frames, masks in zip(shot_frames, shot_masks, strict=True)]
    background_resolved = {}
    result, records, last_hue = [], [], None
    for index, (plan, person) in enumerate(zip(plans, block_characters, strict=True)):
        shot = _block_shot(plan, shots) if shots else None
        frames = shot_frames[shot] if shot is not None else []
        if shot is None:
            accent, reason = authored, dict(source="fallback", reason="no shots", candidates=[])
        elif person is None:
            accent, reason = (shot_resolved[shot] if shot_colors else (authored, dict(
                source="fallback", reason="template takes character colors only", candidates=[])))
        else:
            why = f"{person['character']} ({person['how']}): {person['reason']}"
            spoken = ([dict(hue=round(person["hue"] * 360, 1), source=person["source"], reason=why)]
                      if person["hue"] is not None and frames else [])
            if shot_colors and shot not in background_resolved:
                background_resolved[shot] = resolve_background_accent(frames, authored, shot_masks[shot], band)
            background = background_resolved[shot][1] if shot_colors else dict(candidates=[], reason="")
            candidates = spoken + background["candidates"]
            if not shot_colors and spoken and _near_authored(spoken[0]["hue"], authored):
                candidates = []
                why = f"{why}; close to the template accent, which is kept"
            tiers = (MAX_ACCENT_LIGHTNESS, RESCUE_MAX_LIGHTNESS) if shot_colors else (MAX_ACCENT_LIGHTNESS,)
            accent, chosen = (_first_readable(candidates, _backdrop_luma(frames, band), tiers)
                              if frames and candidates else (None, None))
            if accent is None:
                accent, reason = authored, dict(source="fallback", candidates=candidates, reason="; ".join(
                    filter(None, [why, background["reason"] if shot_colors else ""])))
            else:
                reason = dict(chosen, candidates=candidates, reason=(
                    chosen["reason"] if chosen["source"] == person["source"] else
                    f"{why}; {person['character']} color not usable here; {chosen['reason']}"))
        if vary_repeats and any(w.color == authored for w in plan.resolved_word_styles):
            degrees = reason.get("hue_degrees")
            if (reason["source"] in ("scene", "subject") and last_hue is not None and degrees is not None
                    and _hues_repeat(_hue_bin(degrees), last_hue)):
                others = [c for c in reason["candidates"] if not _hues_repeat(_hue_bin(c["hue"]), last_hue)]
                varied, chosen = _first_readable(others, _backdrop_luma(frames, band)) if others else (None, None)
                if varied is not None:
                    accent, reason = varied, dict(reason, **dict(chosen, source="variety",
                                                                 reason=f"next color: {chosen['reason']}"))
                elif not _hues_repeat(_color_hue_bin(authored), last_hue):
                    accent, reason = authored, dict(reason, source="fallback",
                                                    reason=f"{accent} repeats the last accent; no other readable hue")
                else:
                    reason = dict(reason, reason=(f"{reason['reason']}; repeats the last accent, and neither "
                                                  "another readable hue nor the authored accent is a different color"))
            if reason["source"] != "fallback" and reason.get("hue_degrees") is not None:
                last_hue = _hue_bin(reason["hue_degrees"])
        if accent == authored and shot_colors and frames:
            lifted, lightened = _readable_authored(authored, _backdrop_luma(frames, band))
            if lightened:
                accent, reason = lifted, dict(reason, reason=(
                    f"{reason['reason']}; authored accent lightened to read over the caption backdrop"))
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


def _text_backdrop_luma(states, regions, analyses, video, accent):
    """Brightest median relative luma under ``accent``-colored words over their display, or None."""
    from ..style.readability import MAX_EVIDENCE_DISTANCE_SECONDS, local_pixels
    frames = [f for f in analyses if isinstance(f.gray_map, np.ndarray) and f.gray_map.size]
    brightest = None
    for state, boxes in zip(states, regions, strict=True):
        if not frames:
            break
        nearest = min(frames, key=lambda f: abs(f.timestamp - state.start))
        samples = ([nearest] if abs(nearest.timestamp - state.start) <= MAX_EVIDENCE_DISTANCE_SECONDS else []) + [
            f for f in frames if state.start < f.timestamp < state.end]
        for frame in samples:
            pixels = np.concatenate([local_pixels(frame, box, video)
                                     for word, box in zip(state.rendered_words, boxes, strict=True)
                                     if word.text and word.opacity > 0 and word.resolved_color == accent]
                                    or [np.zeros(0)])
            if pixels.size:
                luma = float(np.median(relative_luma(pixels)))
                brightest = luma if brightest is None else max(brightest, luma)
    return brightest


def finalize_accents_at_text(states, regions, analyses, video, block_of, records, authored):
    """Re-check each block's accent on the pixels behind its words, after layout.

    The provisional accent was judged over a fixed caption band of the shot;
    the words may land on a white window or a dark one. A chosen color that
    reads where its words sit stays. Otherwise (or for the fallback) the
    block's first candidate that reads there wins, else the authored accent
    lightened until it reads, else the provisional color stays and the record
    says it is unreadable there (the backdrop shadow carries it). Returns the
    states and the updated records; only accent-colored words change.
    """
    states, records = list(states), [dict(r) for r in records]
    members: dict[int, list[int]] = {}
    for index, block in enumerate(block_of):
        if block is not None and 0 <= block < len(records):
            members.setdefault(block, []).append(index)
    for block, indices in members.items():
        record = records[block]
        provisional = record.get("accent")
        luma = _text_backdrop_luma([states[i] for i in indices], [regions[i] for i in indices],
                                   analyses, video, provisional) if provisional else None
        if luma is None:
            record["final_check"] = "no evidence under the words"
            continue
        record["text_backdrop_luma"] = round(luma, 3)
        if record.get("source") != "fallback" and _is_readable(provisional, luma):
            record["final_check"] = "kept"
            continue
        final, chosen = _first_readable(record.get("candidates", []), luma)
        if final is not None:
            record.update({k: v for k, v in chosen.items() if k != "reason"}, accent=final,
                          final_check="recolored where the words sit", reason=f"{record['reason']}; at the words: {chosen['reason']}")
        elif _is_readable(provisional, luma):
            record["final_check"] = "kept"
            continue
        else:
            lifted, lightened = _readable_authored(authored, luma)
            if not lightened and not _is_readable(lifted, luma):
                record["final_check"] = "unreadable where the words sit; the backdrop shadow carries it"
                continue
            final = lifted
            record.update(accent=final, source="fallback", final_check="authored accent lightened where the words sit")
        for i in indices:
            state = states[i]
            states[i] = replace(state, rendered_words=[
                replace(word, resolved_color=final) if word.resolved_color == provisional else word
                for word in state.rendered_words])
    return states, records
