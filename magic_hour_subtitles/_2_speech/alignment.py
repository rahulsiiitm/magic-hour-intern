"""Align transcript words to audio or a supplied script.

CTC letter peaks validate phonetic content, but are not word onsets: an initial
consonant can peak hundreds of milliseconds into a word. Preserve decoder
onsets on connected speech; use measured pause attacks when available. Retain
CTC evidence separately and bound repeated occurrences to their decoder spans.
"""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import re
import unicodedata
import warnings

import numpy as np

from magic_hour_subtitles._2_speech.prosody import audio_time_offset
from magic_hour_subtitles.core.models import Word


ALIGNMENT_MODEL = "facebook/wav2vec2-base-960h"
ALIGNMENT_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
SAMPLE_RATE = 16000

_SMALL_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def _spoken_integer(value: int) -> str:
    if value < 20:
        return _SMALL_NUMBERS[value]
    if value < 100:
        return _TENS[value // 10] + (" " + _spoken_integer(value % 10) if value % 10 else "")
    for scale, name in ((10**12, "trillion"), (10**9, "billion"),
                        (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if value >= scale:
            return (_spoken_integer(value // scale) + " " + name
                    + (" " + _spoken_integer(value % scale) if value % scale else ""))


def _alignment_text(text: str) -> str:
    """Expand ordinary numeric tokens for CTC without changing display text."""
    if re.fullmatch(r"^,[0-9]{3}[.,!?;:]*$", text):
        return "thousand"
    match = re.fullmatch(
        r"([+-]?)([$£€]?)([0-9]+(?:,[0-9]{3})*)(?:\.([0-9]+))?(%?)[.,!?;:]*",
        text,
    )
    if not match:
        # Model numbers such as "386H" or "4K": without expansion only the
        # letters reach CTC and the digits' speech is squeezed out of the span.
        model_number = re.fullmatch(r"((?:[A-Za-z]+|[0-9]+)(?:-?(?:[A-Za-z]+|[0-9]+))*)[.,!?;:]*", text)
        if model_number and re.search(r"[0-9]", text) and re.search(r"[A-Za-z]", text):
            return " ".join(_alignment_text(run) if run[0].isdigit() else run
                            for run in re.findall(r"[A-Za-z]+|[0-9]+", model_number.group(1)))
        return text
    sign, currency, integer, fraction, percent = match.groups()
    digits = integer.replace(",", "")
    # Long identifiers and leading-zero strings are normally spoken digitwise.
    spoken = (" ".join(_SMALL_NUMBERS[int(d)] for d in digits)
              if len(digits) > 15 or (len(digits) > 1 and digits[0] == "0")
              else _spoken_integer(int(digits)))
    if currency:
        singular, plural = {"$": ("dollar", "dollars"), "£": ("pound", "pounds"),
                            "€": ("euro", "euros")}[currency]
        spoken += " " + (singular if int(digits) == 1 else plural)
        if fraction and int(fraction):
            if len(fraction) <= 2:
                cents = int(fraction.ljust(2, "0"))
                unit = "penny" if currency == "£" and cents == 1 else "pence" if currency == "£" else "cent" if cents == 1 else "cents"
                spoken += " " + _spoken_integer(cents) + " " + unit
            else:
                return text  # Unusual precision needs an explicit spoken transcript.
    elif fraction is not None:
        spoken += " point " + " ".join(_SMALL_NUMBERS[int(d)] for d in fraction)
    if percent:
        spoken += " percent"
    return ({"-": "minus ", "+": "plus "}.get(sign, "") + spoken)


@lru_cache(maxsize=1)
def _load_aligner():
    try:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    except ImportError as exc:
        raise RuntimeError(
            "Word-level alignment requires transformers. Install the project dependencies."
        ) from exc
    from magic_hour_subtitles.core.models import resolve_bundled_reference
    resolved_model = resolve_bundled_reference(ALIGNMENT_MODEL)
    options = {"revision": ALIGNMENT_REVISION, "local_files_only": True}
    try:
        processor = Wav2Vec2Processor.from_pretrained(resolved_model, **options)
        model = Wav2Vec2ForCTC.from_pretrained(resolved_model, **options).eval()
    except OSError:
        options["local_files_only"] = False
        processor = Wav2Vec2Processor.from_pretrained(resolved_model, **options)
        model = Wav2Vec2ForCTC.from_pretrained(resolved_model, **options).eval()
    return processor, model


def _emissions(audio: np.ndarray, processor, model):
    import torch

    stride = int(np.prod(model.config.conv_stride))
    receptive_field = 1
    jump = 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive_field += (kernel - 1) * jump
        jump *= step
    hop, context = 10 * SAMPLE_RATE, SAMPLE_RATE
    scores, times = [], []
    with torch.inference_mode():
        for core_start in range(0, len(audio), hop):
            core_end = min(core_start + hop, len(audio))
            begin, end = max(0, core_start - context), min(len(audio), core_end + context)
            samples = audio[begin:end]
            if len(samples) < receptive_field:
                continue
            inputs = processor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            logits = model(inputs.input_values).logits[0].log_softmax(-1).cpu().numpy()
            centers = begin + np.arange(len(logits)) * stride + receptive_field / 2
            keep = (centers >= core_start) & (centers < core_end)
            scores.append(logits[keep])
            times.append(centers[keep] / SAMPLE_RATE)
    if not scores:
        raise ValueError("Audio is too short for word alignment.")
    return np.concatenate(scores), np.concatenate(times), stride / SAMPLE_RATE


def _ctc_path(log_probs: np.ndarray, tokens: list[int], blank: int) -> np.ndarray:
    """Viterbi path over blank/letter states, including repeated-letter rules."""
    if not tokens:
        return np.zeros(len(log_probs), dtype=np.int32)
    labels = np.full(2 * len(tokens) + 1, blank, dtype=np.int32)
    labels[1::2] = tokens
    skip = np.zeros(len(labels), dtype=bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    previous = np.full(len(labels), -np.inf)
    previous[0] = 0
    back = np.zeros((len(log_probs), len(labels)), dtype=np.uint8)
    for frame, emission in enumerate(log_probs):
        stay = previous
        advance = np.r_[-np.inf, previous[:-1]]
        jump = np.r_[-np.inf, -np.inf, previous[:-2]]
        jump[~skip] = -np.inf
        options = np.stack((stay, advance, jump))
        back[frame] = np.argmax(options, axis=0)
        previous = options.max(axis=0) + emission[labels]
    state = len(labels) - (1 if previous[-1] >= previous[-2] else 2)
    if not np.isfinite(previous[state]):
        raise ValueError("Transcript has more acoustic tokens than the audio can align.")
    path = np.empty(len(log_probs), dtype=np.int32)
    for frame in range(len(log_probs) - 1, -1, -1):
        path[frame] = state
        state -= int(back[frame, state])
    return path


# A forced path must put every letter somewhere, so a word's first letter can
# land on a breath or noise long before the word ("H" 1.3 s ahead of the rest of
# "Housewarming"). At most this many leading letters, at most this share of the
# word, count as stranded when this long a quiet gap follows them.
STRANDED_MAX_LETTERS = 2
STRANDED_MAX_SHARE = 1 / 3
STRANDED_MIN_GAP_SECONDS = .5
# The gap's typical level sits this far under the loudest sound after it.
STRANDED_QUIET_DB = 10.
# A stranded letter was never really heard there. A clearly heard one is real
# speech, such as the first "wasn't" of a repeat the transcript kept once.
STRANDED_MAX_LETTER_PROBABILITY = .6


def _main_onset(letter_spans, letter_probabilities, is_quiet):
    """Where the word's letters really start: after a stranded prefix, else None.

    ``letter_spans`` are (first, end) times of each aligned letter in order and
    ``letter_probabilities`` each one's best acoustic probability.
    ``is_quiet(gap_start, gap_end, word_end)`` must confirm the audio; without
    it a held sound would look like a gap.
    """
    if is_quiet is None:
        return None
    for count in range(1, STRANDED_MAX_LETTERS + 1):
        if (count > STRANDED_MAX_SHARE * len(letter_spans)
                or letter_probabilities[count - 1] >= STRANDED_MAX_LETTER_PROBABILITY):
            break
        gap_start, gap_end = letter_spans[count - 1][1], letter_spans[count][0]
        if gap_end - gap_start >= STRANDED_MIN_GAP_SECONDS and is_quiet(gap_start, gap_end, letter_spans[-1][1]):
            return gap_end
    return None


def _quiet_gap(audio, time_offset):
    """``is_quiet`` over 20 ms levels of the alignment audio."""
    hop = SAMPLE_RATE // 50
    count = len(audio) // hop
    frames = np.asarray(audio[:count * hop], np.float64).reshape(count, hop)
    levels = 20 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-5)

    def is_quiet(gap_start, gap_end, word_end):
        first, resume, last = (max(0, round((t - time_offset) * 50)) for t in (gap_start, gap_end, word_end))
        gap, rest = levels[first:resume], levels[resume:max(resume + 1, last)]
        return bool(gap.size and rest.size and np.median(gap) <= rest.max() - STRANDED_QUIET_DB)
    return is_quiet


def _align_emissions(words, log_probs, frame_times, frame_duration, vocab, blank, is_quiet=None):
    tokens, owners = [], []
    separator = vocab["|"]
    for index, word in enumerate(words):
        normalized = unicodedata.normalize("NFKD", _alignment_text(word.text).replace("’", "'"))
        decomposed = "".join(c for c in normalized if not unicodedata.combining(c))
        unsupported = {c for c in decomposed.upper() if c.isalpha() and c not in vocab}
        if unsupported:
            raise ValueError(f"Cannot align word {word.text!r} with the English acoustic vocabulary; "
                             "supply its spoken English spelling.")
        letters = [separator if c == " " else vocab[c] for c in decomposed.upper()
                   if c == " " or (c in vocab and (c.isalpha() or c == "'"))]
        if not letters:
            raise ValueError(f"Cannot align word {word.text!r}: no supported acoustic tokens; "
                             "supply its spoken English spelling.")
        if tokens:
            tokens.append(separator)
            owners.append(-1)
        tokens.extend(letters)
        owners.extend([index] * len(letters))
    path = _ctc_path(log_probs, tokens, blank)
    result = []
    owners = np.asarray(owners)
    token_ids = np.asarray(tokens)
    token_frames = (path % 2) == 1
    token_positions = np.maximum(0, (path - 1) // 2)
    for index, word in enumerate(words):
        frames = np.flatnonzero(token_frames & (owners[token_positions] == index))
        if not len(frames):
            raise ValueError(f"No acoustic evidence aligned for word {word.text!r}.")
        start = float(frame_times[frames[0]])
        end = float(frame_times[frames[-1]] + frame_duration)
        spans, probabilities = {}, {}
        for frame in frames:
            letter = token_positions[frame]
            first, _ = spans.get(letter, (float(frame_times[frame]), 0.))
            spans[letter] = (first, float(frame_times[frame] + frame_duration))
            probabilities[letter] = max(probabilities.get(letter, 0.),
                                        float(np.exp(log_probs[frame, token_ids[letter]])))
        order = sorted(spans)
        onset = _main_onset([spans[p] for p in order], [probabilities[p] for p in order], is_quiet)
        if onset is not None:
            start = onset
        score = float(np.exp(log_probs[frames, token_ids[token_positions[frames]]]).mean())
        result.append(replace(
            word, start=start, end=end, aligned_start=start, aligned_end=end,
            asr_start=word.asr_start if word.asr_start is not None else word.start,
            asr_end=word.asr_end if word.asr_end is not None else word.end,
            alignment_score=score, alignment_source="wav2vec2-ctc",
        ))
    return result


ANCHOR_GAP_SECONDS = .35
ANCHOR_PAD_SECONDS = .5
DRIFT_TOLERANCE_SECONDS = .2


def _asr_bounds(word: Word) -> tuple[float, float]:
    return (word.asr_start if word.asr_start is not None else word.start,
            word.asr_end if word.asr_end is not None else word.end)


def _asr_groups(words: list[Word]) -> list[list[int]]:
    """Split words at ASR pauses so drifted spans can be re-aligned locally."""
    groups = [[0]]
    for index in range(1, len(words)):
        if _asr_bounds(words[index])[0] - _asr_bounds(words[index - 1])[1] >= ANCHOR_GAP_SECONDS:
            groups.append([])
        groups[-1].append(index)
    return groups


def _drifted(word: Word) -> bool:
    asr_start, asr_end = _asr_bounds(word)
    return (word.start > asr_end + DRIFT_TOLERANCE_SECONDS
            or word.end < asr_start - DRIFT_TOLERANCE_SECONDS)


def _align_drift_guarded(words, log_probs, frame_times, frame_duration, vocab, blank, is_quiet=None):
    """Whole-clip alignment, re-anchored near ASR time wherever it drifts.

    Under music or effects, misheard words can absorb unrelated frames in the
    single Viterbi path and push every later word seconds late. A pause group
    with a word beyond DRIFT_TOLERANCE_SECONDS of its ASR span is aligned again
    inside a window around its ASR time. Windows stop at the midpoint between
    neighbouring groups, so re-anchored groups never overlap. Groups within
    tolerance keep the whole-clip result, which recovers ASR-absorbed pauses.
    """
    aligned = _align_emissions(words, log_probs, frame_times, frame_duration, vocab, blank, is_quiet)
    groups = _asr_groups(words)
    anchored = set()
    for position, group in enumerate(groups):
        previous = groups[position - 1] if position else None
        following = groups[position + 1] if position + 1 < len(groups) else None
        if not (any(_drifted(aligned[i]) for i in group)
                or (previous and position - 1 in anchored and aligned[group[0]].start < aligned[previous[-1]].end)):
            continue
        low = _asr_bounds(words[group[0]])[0] - ANCHOR_PAD_SECONDS
        high = _asr_bounds(words[group[-1]])[1] + ANCHOR_PAD_SECONDS
        if previous:
            low = max(low, (_asr_bounds(words[previous[-1]])[1] + _asr_bounds(words[group[0]])[0]) / 2)
        if following:
            high = min(high, (_asr_bounds(words[group[-1]])[1] + _asr_bounds(words[following[0]])[0]) / 2)
        frames = (frame_times >= low) & (frame_times < high)
        try:
            local = _align_emissions([words[i] for i in group], log_probs[frames],
                                     frame_times[frames], frame_duration, vocab, blank, is_quiet)
        except ValueError:
            # The window holds fewer frames than the group's letters; the
            # whole-clip path is still a valid alignment for these words.
            continue
        for i, word in zip(group, local):
            aligned[i] = word
        anchored.add(position)
    return aligned


ONSET_HOP_SAMPLES = 80  # 5 ms at the alignment sample rate.
ONSET_MIN_PAUSE_SECONDS = .12
ONSET_MAX_SHIFT_SECONDS = .25
ONSET_MIN_RISE_DB = 15.
ONSET_RISE_FRACTION = .3
# Whisper word starts can run ahead of the sound in connected speech or
# singing. A word with confident CTC letter evidence near its ASR span may
# appear at most this far before that evidence.
MAX_ONSET_LEAD_SECONDS = .1


def _refine_onsets_after_pauses(words: list[Word], audio: np.ndarray, time_offset: float,
                              *, speech_band: bool = False) -> list[Word]:
    """Refine late CTC letter spikes using a clear pause-to-speech RMS rise.

    Letter confidence often peaks inside the sound. Only a measured attack
    can move its onset earlier: connected speech and noisy/music beds without
    a clear rise retain CTC. Never cross the preceding aligned word's end,
    move more than 250 ms, or change the ASR provenance or word ending.
    """
    count = len(audio) // ONSET_HOP_SAMPLES
    if not count:
        return words
    frames = audio[:count * ONSET_HOP_SAMPLES].astype(np.float64).reshape(count, ONSET_HOP_SAMPLES)
    levels = 20 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-5)
    if speech_band:
        # Bass-heavy music can hide a vocal attack in full-mix RMS. The
        # centered 25 ms spectrum measures 500–4000 Hz on the same 5 ms clock.
        padded = np.pad(audio.astype(np.float64), (200, 200))
        windows = np.lib.stride_tricks.sliding_window_view(padded, 400)[::ONSET_HOP_SAMPLES][:count]
        spectrum = np.abs(np.fft.rfft(windows * np.hanning(400))) ** 2
        levels = 10 * np.log10(spectrum[:, 13:101].sum(axis=1) + 1e-10)
    hop = ONSET_HOP_SAMPLES / SAMPLE_RATE

    def frame_at(time: float) -> int:
        return round((time - time_offset) / hop)

    result = list(words)
    for index, word in enumerate(words):
        previous_end = words[index - 1].end if index else time_offset
        if word.start - previous_end < ONSET_MIN_PAUSE_SECONDS and index:
            continue
        start = frame_at(word.start)
        pause = max(0, frame_at(previous_end))
        if start - pause < 4 or not 0 <= start < count:
            continue
        floor = np.percentile(levels[pause:max(pause + 1, start - 6)], 20)
        peak = levels[start:min(count, start + 40)].max()
        if peak - floor < (10. if speech_band else ONSET_MIN_RISE_DB):
            continue
        threshold = floor + (.5 if speech_band else ONSET_RISE_FRACTION) * (peak - floor)
        earliest = max(pause, frame_at(word.start - ONSET_MAX_SHIFT_SECONDS))
        if speech_band:
            # A sustained vocal-band rise, rather than an isolated drum hit.
            crossings = [k for k in range(earliest + 1, min(count - 8, start + 16))
                         if levels[k - 1] <= threshold < levels[k]
                         and np.percentile(levels[k:k + 8], 20) > threshold]
            if not crossings:
                continue
            # The previous word's decay or room echo can briefly cross the
            # threshold inside the pause; the word starts at the last rise
            # before its letter evidence, not the first one after silence.
            leading = [k for k in crossings if k <= start]
            onset_seconds = max(previous_end, time_offset + (leading[-1] if leading else crossings[0]) * hop)
            result[index] = replace(word, start=onset_seconds, aligned_start=onset_seconds)
            continue
        if levels[start] <= threshold:
            continue
        onset = start
        while onset > earliest and levels[onset - 1] > threshold:
            onset -= 1
        # Without a threshold crossing the search may have hit earlier speech.
        if onset == earliest and onset > 0 and levels[onset - 1] > threshold:
            continue
        onset_seconds = max(previous_end, time_offset + onset * hop)
        if onset_seconds < word.start:
            result[index] = replace(word, start=onset_seconds, aligned_start=onset_seconds)
    return result


def align_words(audio_path: str | Path, words: list[Word], *, language: str = "en") -> list[Word]:
    if not words:
        return words
    from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_numeric_words

    words = normalize_numeric_words(words)
    words = [w for w in words if any(c.isalnum() for c in w.text)]
    if not words:
        return words
    if not language.lower().startswith("en"):
        warnings.warn("Acoustic word alignment currently supports English; retaining ASR timing.", RuntimeWarning)
        return words
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
    processor, model = _load_aligner()
    emissions, times, frame_duration = _emissions(audio, processor, model)
    # decode_audio returns samples, without their container PTS. A clip may
    # have leading video before its first audio sample (43 ms in the benchmark).
    time_offset = audio_time_offset(audio_path)
    times = times + time_offset
    aligned = _align_drift_guarded(words, emissions, times, frame_duration,
                                    processor.tokenizer.get_vocab(), model.config.pad_token_id,
                                    _quiet_gap(audio, time_offset))
    attacks = _refine_onsets_after_pauses(aligned, audio, time_offset, speech_band=True)
    uncertain = [word.text for word in aligned if word.alignment_score < .1]
    if uncertain:
        warnings.warn(f"Low-confidence word alignments need review: {', '.join(uncertain)}", RuntimeWarning)
    decoded = _decoder_onsets(aligned, time_offset)
    for i, (peak, attack) in enumerate(zip(aligned, attacks)):
        start, end = _asr_bounds(peak)
        previous_end = _asr_bounds(aligned[i - 1])[1] if i else 0.
        gap = start - previous_end
        # A distant letter peak in an ordinary short word may be its final
        # consonant. Only trust a nearby attack, or a genuinely long pause
        # with confident letter evidence: over music, a weak peak can lock
        # onto the score a second before the voice. Even after a long pause the
        # attack may not show a word much before the decoder heard it: a peak
        # on an earlier sound would put the caption ahead of the speaker.
        after_pause = (gap >= ONSET_MIN_PAUSE_SECONDS and
                       abs(peak.start - start - time_offset) <= ONSET_MAX_SHIFT_SECONDS) or (
                           gap >= 1. and peak.alignment_score >= .1
                           and attack.start >= start + time_offset - ONSET_MAX_SHIFT_SECONDS)
        absorbed_pause = end - start >= .75 and peak.start - start - time_offset >= .35
        # The decoder can absorb silence into a short word too ("I'd" after
        # another speaker, or "more" after a hesitation). A measured sustained
        # attack after a CTC-confirmed pause is stronger onset evidence than
        # that early ASR boundary; do not require an arbitrary long word span.
        ctc_previous_end = aligned[i - 1].end if i else time_offset
        measured_pause = (peak.start - ctc_previous_end >= ONSET_MIN_PAUSE_SECONDS
                          and peak.alignment_score >= .1
                          and attack.start >= start + time_offset + .08)
        if (abs(attack.start - peak.start) > 1e-6 and (after_pause or absorbed_pause or measured_pause)
                and attack.start < decoded[i].end
                and (i + 1 == len(decoded) or attack.start < decoded[i + 1].start)):
            decoded[i] = replace(decoded[i], start=attack.start, aligned_start=attack.start,
                                 alignment_source="speech-band-attack/ctc-evidence")
            continue
        capped = peak.start - MAX_ONSET_LEAD_SECONDS
        # Music can drag a confident-looking letter score down at a line's
        # opening. After a long pause, a vocal-band attack measured at the
        # letter peak is independent evidence that Whisper started too early.
        confirmed = peak.alignment_score >= .1 or (gap >= 1. and abs(attack.start - peak.start) <= .05)
        if (confirmed and decoded[i].start < capped
                and peak.start <= end + time_offset + DRIFT_TOLERANCE_SECONDS and capped < decoded[i].end - .05):
            decoded[i] = replace(decoded[i], start=capped, aligned_start=capped,
                                 alignment_source="ctc-capped-whisper-onset")
    return decoded


def _decoder_onsets(words: list[Word], time_offset: float = 0.) -> list[Word]:
    """Separate the word onset from CTC's later letter posterior peak.

    ASR timestamps refer to decoded sample zero; CTC timestamps already include
    the media PTS offset. Avoid both a blanket lead and assigning a repeated
    token to another occurrence. The CTC end is useful only near the decoder
    interval; otherwise retain the decoder end. Preserve the CTC score for audit.
    """
    result = []
    for index, word in enumerate(words):
        start, end = _asr_bounds(word)
        start, end = start + time_offset, end + time_offset
        ctc_end = word.aligned_end if word.aligned_end is not None else word.end
        if start < ctc_end <= end + .2:
            end = ctc_end
        if index + 1 < len(words):
            end = min(end, _asr_bounds(words[index + 1])[0] + time_offset)
        result.append(replace(word, start=start, end=max(start + .01, end),
                              aligned_start=start, aligned_end=max(start + .01, end),
                              alignment_source="whisper-onset/ctc-evidence"))
    return result


def align_to_script(
    whisper_words: list[Word],
    script_path: str | Path,
) -> list[Word]:
    """Correct transcript text from a known script while preserving timing."""
    script_tokens = _tokenize(Path(script_path).read_text(encoding="utf-8", errors="ignore"))
    if not script_tokens or not whisper_words:
        return whisper_words

    whisper_tokens = [_normalise(word.text) for word in whisper_words]
    normalized_script = [_normalise(token) for token in script_tokens]
    result: list[Word] = []
    matcher = SequenceMatcher(None, whisper_tokens, normalized_script, autojunk=False)
    for tag, word_start, word_end, script_start, script_end in matcher.get_opcodes():
        word_slice = whisper_words[word_start:word_end]
        script_slice = script_tokens[script_start:script_end]
        if tag == "equal":
            result.extend(replace(word, text=text) for word, text in zip(word_slice, script_slice))
        elif tag == "replace":
            _merge_replace(result, word_slice, script_slice)

    return _trim_trailing_outliers(_smooth_timing(result))


def _smooth_timing(words: list[Word], max_word_gap: float = 1.5) -> list[Word]:
    """Repair invalid durations without collapsing legitimate speech pauses."""
    del max_word_gap
    return [
        replace(word, end=word.end if word.end > word.start else word.start + 0.2)
        for word in words
    ]


def _trim_trailing_outliers(words: list[Word], gap_threshold: float = 4.0) -> list[Word]:
    """Drop timestamp reversals while preserving legitimate long pauses."""
    del gap_threshold
    if len(words) < 2:
        return words
    clean = [words[0]]
    for word in words[1:]:
        if word.start >= clean[-1].start:
            clean.append(word)
    return clean


def _merge_replace(result: list[Word], word_slice: list[Word], script_slice: list[str]) -> None:
    if not word_slice or not script_slice:
        return
    if len(word_slice) == len(script_slice):
        result.extend(replace(word, text=text) for word, text in zip(word_slice, script_slice))
        return

    block_start = word_slice[0].start
    word_duration = (word_slice[-1].end - block_start) / len(script_slice)
    confidence = min(word.confidence for word in word_slice)
    asr_start = min(
        word.asr_start if word.asr_start is not None else word.start
        for word in word_slice
    )
    asr_end = max(
        word.asr_end if word.asr_end is not None else word.end
        for word in word_slice
    )
    for index, text in enumerate(script_slice):
        start = block_start + index * word_duration
        end = start + word_duration
        result.append(Word(
            text=text,
            start=round(start, 3),
            end=round(end, 3),
            confidence=confidence,
            asr_start=asr_start,
            asr_end=asr_end,
            aligned_start=round(start, 3),
            aligned_end=round(end, 3),
        ))


def _tokenize(text: str) -> list[str]:
    return [token for token in text.split() if any(character.isalnum() for character in token)]


def _normalise(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return re.sub(r"[^\w]", "", normalized)
