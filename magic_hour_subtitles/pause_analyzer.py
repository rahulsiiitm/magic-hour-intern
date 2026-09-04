"""Independent speech pause and silence analysis using Voice Activity Detection.

This module performs silence and acoustic pause detection independently from ASR,
ensuring that pause-analysis thresholds never mutate Whisper tokens or word bounds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from .models import SpeechPause, Word


def classify_pause(duration: float) -> str:
    """Classify pause duration into standardized rhythm tiers."""
    if duration < 0.080:
        return "continuous"
    elif duration < 0.200:
        return "micro"
    elif duration < 0.450:
        return "natural"
    else:
        return "strong"


def analyze_speech_pauses(
    audio_source: Union[str, Path, np.ndarray, None],
    words: list[Word],
    *,
    min_silence_duration_ms: int = 80,
    speech_pad_ms: int = 30,
) -> list[SpeechPause]:
    """Analyze acoustic pauses between words using independent Silero VAD.

    Parameters
    ----------
    audio_source:
        Path to the audio file or a 1D float32 numpy array sampled at 16kHz.
        If None or unreadable, falls back to timestamp-based gap analysis.
    words:
        Ordered list of transcribed Word objects.
    min_silence_duration_ms:
        Minimum silence duration in ms to consider as an acoustic pause boundary.
    speech_pad_ms:
        Padding applied to speech chunks in ms.

    Returns
    -------
    list[SpeechPause]:
        Detected speech pauses between words with duration and rhythm classification.
    """
    if not words:
        return []

    # Attempt VAD-based acoustic analysis
    vad_pauses = _analyze_with_vad(
        audio_source,
        words,
        min_silence_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )
    if vad_pauses is not None:
        return vad_pauses

    # Fallback: compute pauses from word timestamps
    return _analyze_from_word_timestamps(words)


def _analyze_with_vad(
    audio_source: Union[str, Path, np.ndarray, None],
    words: list[Word],
    min_silence_ms: int,
    speech_pad_ms: int,
) -> list[SpeechPause] | None:
    if audio_source is None:
        return None

    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import get_speech_timestamps

        if isinstance(audio_source, (str, Path)):
            audio_path = Path(audio_source)
            if not audio_path.is_file():
                return None
            audio = decode_audio(str(audio_path), sampling_rate=16000)
        elif isinstance(audio_source, np.ndarray):
            audio = audio_source
        else:
            return None

        chunks = get_speech_timestamps(
            audio,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        if not chunks:
            return None

        silence_intervals = []
        for i in range(len(chunks) - 1):
            s = chunks[i]["end"] / 16000.0
            e = chunks[i + 1]["start"] / 16000.0
            if e > s:
                silence_intervals.append((s, e, e - s))

        pauses: list[SpeechPause] = []
        for sil_s, sil_e, dur in silence_intervals:
            # Map silence to adjacent words
            prev_idx = _find_preceding_word_index(words, sil_s)
            next_idx = _find_following_word_index(words, sil_e)
            if prev_idx is not None and next_idx is not None and prev_idx < next_idx:
                pauses.append(
                    SpeechPause(
                        start=round(sil_s, 3),
                        end=round(sil_e, 3),
                        duration=round(dur, 3),
                        previous_word_index=prev_idx,
                        next_word_index=next_idx,
                        classification=classify_pause(dur),
                    )
                )
        return pauses
    except Exception:
        return None


def _find_preceding_word_index(words: list[Word], timestamp: float) -> int | None:
    best_idx = None
    min_diff = float("inf")
    for i, w in enumerate(words):
        if w.end <= timestamp + 0.15:  # Allow small alignment tolerance
            diff = abs(timestamp - w.end)
            if diff < min_diff:
                min_diff = diff
                best_idx = i
    return best_idx


def _find_following_word_index(words: list[Word], timestamp: float) -> int | None:
    best_idx = None
    min_diff = float("inf")
    for i, w in enumerate(words):
        if w.start >= timestamp - 0.15:  # Allow small alignment tolerance
            diff = abs(w.start - timestamp)
            if diff < min_diff:
                min_diff = diff
                best_idx = i
    return best_idx


def _analyze_from_word_timestamps(words: list[Word]) -> list[SpeechPause]:
    pauses = []
    for i in range(len(words) - 1):
        w1 = words[i]
        w2 = words[i + 1]
        gap = w2.start - w1.end
        if gap > 0.050:
            pauses.append(
                SpeechPause(
                    start=round(w1.end, 3),
                    end=round(w2.start, 3),
                    duration=round(gap, 3),
                    previous_word_index=i,
                    next_word_index=i + 1,
                    classification=classify_pause(gap),
                )
            )
    return pauses
