"""Censor beeps: a word bleeped out of the soundtrack is captioned as "***".

Broadcast and creator edits hide a swear word under a steady sine tone
(usually 1 kHz). Speech recognition hears no word there and the caption
silently closes the gap ("pick me up and me up"). A beep is found from the
audio alone, never from a word list: a single frequency between 700 Hz and
2.5 kHz holding most of the frame's energy for at least 0.12 s. Voices are
tonal too, but their strongest partials sit lower and drift; sound effects
(a glass clink, a notification ding) can be steady tones as well, so a beep
only marks a word it overlaps or a short gap inside a sentence.

Spoken swear words are never changed: no stage filters profanity, and
``transcription._spelled_out_suppression`` keeps Whisper from starring words
out ("f**k"), so heard words stay uncensored. Only audio that was already
censored shows "***".
"""
from __future__ import annotations

from dataclasses import replace

from magic_hour_subtitles.core.models import Word

CENSORED_TEXT = "***"
SAMPLE_RATE = 16000
BEEP_FREQUENCY_RANGE = (700., 2500.)
# Share of a frame's spectral energy within the peak's +-2 bins.
BEEP_TONE_SHARE = .6
BEEP_MIN_SECONDS = .12
# A beep becomes a word only inside a gap of at most this long between two
# words of one sentence; longer pauses hold sound effects, not hidden words.
MAX_CENSORED_GAP_SECONDS = 1.
_WINDOW = 2048
_HOP = 256
_SENTENCE_END = (".", "!", "?")
# Punctuation a censored word keeps around its stars ("f**k," -> "***,").
_PUNCTUATION = ".,!?;:\"'()[]-"


def find_censor_beeps(audio, sample_rate: int = SAMPLE_RATE) -> list[tuple[float, float]]:
    """``(start, end)`` seconds of steady beep tones in mono ``audio``."""
    import numpy as np
    samples = np.asarray(audio, dtype=np.float32)
    if len(samples) < _WINDOW:
        return []
    starts = np.arange(0, len(samples) - _WINDOW, _HOP)
    frames = samples[starts[:, None] + np.arange(_WINDOW)] * np.hanning(_WINDOW).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    peak = power.argmax(axis=1)
    padded = np.pad(power, ((0, 0), (2, 2)))
    near = sum(padded[np.arange(len(peak)), peak + k] for k in range(5))
    share = near / (power.sum(axis=1) + 1e-12)
    frequency = peak * sample_rate / _WINDOW
    tone = (share > BEEP_TONE_SHARE) & (frequency >= BEEP_FREQUENCY_RANGE[0]) & (frequency <= BEEP_FREQUENCY_RANGE[1])
    beeps, k, bin_width = [], 0, sample_rate / _WINDOW
    while k < len(tone):
        if not tone[k]:
            k += 1
            continue
        j = k
        # One held pitch: neighbouring frames stay within two bins.
        while j + 1 < len(tone) and tone[j + 1] and abs(frequency[j + 1] - frequency[k]) <= 2 * bin_width:
            j += 1
        # Window centres: a window only qualifies once the tone fills most of it.
        start, end = (starts[k] + _WINDOW / 2) / sample_rate, (starts[j] + _WINDOW / 2) / sample_rate
        if end - start >= BEEP_MIN_SECONDS:
            beeps.append((float(start), float(end)))
        k = j + 1
    return beeps


def mark_censor_beeps(words: list[Word], beeps: list[tuple[float, float]]) -> list[Word]:
    """``words`` with the word each beep hides shown as ``CENSORED_TEXT``.

    Whatever covers more of the beep decides: a word heard over it (Whisper's
    guess at the bleeped word) is shown as ``CENSORED_TEXT``, keeping its
    punctuation; a short gap inside a sentence receives a new
    ``CENSORED_TEXT`` word. Beeps touching neither are sound effects.
    """
    result = list(words)
    for beep_start, beep_end in beeps:
        def overlap(start, end):
            return max(0., min(end, beep_end) - max(start, beep_start))
        best, choice = 0., None
        for i, word in enumerate(result):
            covered = overlap(word.start, word.end)
            if covered > best:
                best, choice = covered, ("word", i)
        for i in range(len(result) - 1):
            before, after = result[i], result[i + 1]
            covered = overlap(before.end, after.start)
            if (covered > best and 0 < after.start - before.end <= MAX_CENSORED_GAP_SECONDS
                    and not before.text.rstrip("\"')]").endswith(_SENTENCE_END)
                    and CENSORED_TEXT not in (before.text, after.text)):
                best, choice = covered, ("gap", i)
        if choice is None:
            continue
        kind, i = choice
        if kind == "word":
            word = result[i]
            core = word.text.strip(_PUNCTUATION)
            if core and core != CENSORED_TEXT:
                lead = word.text[:len(word.text) - len(word.text.lstrip(_PUNCTUATION))]
                trail = word.text[len(word.text.rstrip(_PUNCTUATION)):]
                result[i] = replace(word, text=f"{lead}{CENSORED_TEXT}{trail}", alignment_source="censor-beep")
        else:
            before, after = result[i], result[i + 1]
            result.insert(i + 1, Word(CENSORED_TEXT, max(before.end, beep_start), after.start,
                                      alignment_source="censor-beep"))
    return result
