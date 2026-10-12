"""Immutable canonical Layer 2 speech output and compatibility builder."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src._2_speech.alignment import (
    ALIGNMENT_MODEL,
    ALIGNMENT_REVISION,
    align_to_script,
    align_words,
)
from src._2_speech.transcript_normalizer import (
    normalize_numeric_words,
    normalize_transcript_words,
)
from src._2_speech.transcription import (
    TranscriptionResult,
    _default_cpu_model,
    _package_version,
    prompt_fingerprint,
    transcribe,
    transcribe_with_provenance,
    recover_uncertain_windows,
    RECOVERY_WINDOW_SECONDS,
)
from src.core.models import Word


SPEECH_PLAN_SCHEMA_VERSION = "speech-plan.v1"
NORMALIZATION_STAGES = (
    ("normalize_numeric_words", "v1"),
    ("normalize_transcript_words", "v1"),
)

TranscribeFn = Callable[..., list[Word] | TranscriptionResult]
AlignFn = Callable[..., list[Word]]
StageCallback = Callable[[str, bool], None]
WordsCallback = Callable[[tuple[Word, ...]], None]


@dataclass(frozen=True)
class CanonicalWord:
    index: int
    text: str
    start: float
    end: float
    confidence: float
    asr_start: float | None
    asr_end: float | None
    aligned_start: float | None
    aligned_end: float | None
    alignment_score: float | None
    alignment_source: str

    @classmethod
    def from_legacy(cls, index: int, word: Word) -> CanonicalWord:
        return cls(
            index=index,
            text=word.text,
            start=word.start,
            end=word.end,
            confidence=word.confidence,
            asr_start=word.asr_start,
            asr_end=word.asr_end,
            aligned_start=word.aligned_start,
            aligned_end=word.aligned_end,
            alignment_score=word.alignment_score,
            alignment_source=word.alignment_source,
        )

    def to_legacy(self) -> Word:
        return Word(
            text=self.text,
            start=self.start,
            end=self.end,
            confidence=self.confidence,
            asr_start=self.asr_start,
            asr_end=self.asr_end,
            aligned_start=self.aligned_start,
            aligned_end=self.aligned_end,
            alignment_score=self.alignment_score,
            alignment_source=self.alignment_source,
        )


@dataclass(frozen=True)
class SpeechProvenance:
    asr_engine: str
    asr_package_version: str
    requested_model: str
    requested_device: str
    requested_compute_type: str
    fallback_model: str
    effective_model: str
    effective_device: str
    effective_compute_type: str
    language: str
    speech_timing: bool
    prompt_fingerprint: str | None
    script_correction_applied: bool
    script_content_hash: str | None
    alignment_applied: bool
    alignment_model: str
    alignment_revision: str
    alignment_language: str
    alignment_state: str
    normalization_stages: tuple[tuple[str, str], ...]
    primary_model: str = ""
    primary_device: str = ""
    primary_compute_type: str = ""
    recovery_windows: tuple[tuple[float, float], ...] = ()
    transcription_segments: tuple[tuple[float, float, float, float, bool], ...] = ()
    corroboration_segments: tuple[tuple[float, float, float, float, bool], ...] = ()
    rejected_words: tuple[str, ...] = ()


@dataclass(frozen=True)
class CanonicalSpeechPlan:
    schema_version: str
    language: str
    words: tuple[CanonicalWord, ...]
    provenance: SpeechProvenance

    def __post_init__(self) -> None:
        object.__setattr__(self, "words", tuple(self.words))
        if tuple(word.index for word in self.words) != tuple(range(len(self.words))):
            raise ValueError("CanonicalWord indices must be sequential from zero")

    def to_legacy_words(self) -> list[Word]:
        """Return fresh mutable Word objects for existing downstream consumers."""
        return [word.to_legacy() for word in self.words]


def _notify(callback: StageCallback | None, stage: str, done: bool) -> None:
    if callback is not None:
        callback(stage, done)


def _uncertain_windows(words: list[Word], duration: float) -> tuple[tuple[float, float], ...]:
    """Route poor acoustic support to recovery, never to a semantic accent."""
    windows = []
    for start in range(0, int(duration) + 1, int(RECOVERY_WINDOW_SECONDS)):
        end = min(duration, start + RECOVERY_WINDOW_SECONDS)
        if end <= start:
            continue
        block = [w for w in words if start <= (w.asr_start if w.asr_start is not None else w.start) < end]
        weak = sum(w.alignment_score is not None and w.alignment_score < .1 for w in block)
        if weak >= 3 or (weak >= 2 and weak / len(block) >= .15):
            windows.append((float(start), end))
    return tuple(windows)


def _unsupported_word_indices(words: list[Word]) -> set[int]:
    """Require weak word and utterance evidence before deleting speech.

    Music can defeat the English CTC recognizer even on a correctly decoded
    question. Corroborating utterance evidence protects those short words;
    its low individual CTC score still disqualifies an accent.
    """
    from src._2_speech.caption_chunker import spoken_phrase_ranges
    rejected = set()
    for phrase in spoken_phrase_ranges(words):
        scores = [words[i].alignment_score for i in phrase if words[i].alignment_score is not None]
        supported = (scores and sum(scores) / len(scores) >= .1) or (
            sum(words[i].confidence for i in phrase) / len(phrase) >= .75)
        if not supported:
            rejected.update(i for i in phrase if words[i].alignment_score is not None
                            and words[i].alignment_score < .1 and words[i].confidence < .5)
    return rejected


def _merge_recovery_words(primary: list[Word], corroboration: list[Word],
                          recovery: list[Word],
                          rejected_spans: tuple[tuple[float, float], ...] = ()) -> list[Word]:
    """Replace overlapping phrases, retaining primary speech in recovery gaps.

    An omission is not a no-speech verdict. A corroborated VAD phrase may refine
    the primary decode in a gap, but absent corroboration cannot erase it.
    VAD-only music inventions cannot be added.
    Recovery retains authority over competing decodes at the same occurrence.
    A span where the recovery decoder looped (``rejected_spans``) is the one
    exception: overlapping words cannot return, but the rest of a phrase stays.
    """
    from src._2_speech.caption_chunker import spoken_phrase_ranges
    token = lambda w: ''.join(c.lower() for c in w.text if c.isalnum())

    def overlaps(utterance: list[Word], words: list[Word]) -> bool:
        low, high = min(w.start for w in utterance), max(w.end for w in utterance)
        return any(w.start < high and w.end > low for w in words)

    def looped(word: Word) -> bool:
        return any(start < word.end and end > word.start for start, end in rejected_spans)

    primary = [w for w in primary if not looped(w)]
    corroboration = [w for w in corroboration if not looped(w)]
    recovery = [w for w in recovery if not looped(w)]
    result = list(recovery)
    for phrase in spoken_phrase_ranges(corroboration):
        utterance = [corroboration[i] for i in phrase]
        if overlaps(utterance, recovery):
            continue
        agreed = sum(any(token(w) == token(p) and abs(w.start - p.start) <= .35
                         for p in primary) for w in utterance)
        if agreed >= 3 and agreed / len(utterance) >= .5:
            result.extend(utterance)
    for phrase in spoken_phrase_ranges(primary):
        utterance = [primary[i] for i in phrase]
        if not overlaps(utterance, result):
            result.extend(utterance)
    return sorted(result, key=lambda w: w.start)


def _legacy_transcription_result(
    words: list[Word],
    *,
    model: str,
    device: str,
    compute_type: str,
    prompt: str | None,
) -> TranscriptionResult:
    """Adapt injected legacy transcribers without changing their public contract."""
    return TranscriptionResult(
        words=tuple(words),
        engine="faster-whisper",
        package_version=_package_version("faster-whisper"),
        effective_model=model,
        effective_device=device,
        effective_compute_type=compute_type,
        prompt_fingerprint=prompt_fingerprint(prompt),
    )


def build_canonical_speech_plan(
    transcription_audio_path: str | Path,
    alignment_audio_path: str | Path,
    *,
    language: str,
    prompt: str | None,
    model_size: str,
    device: str,
    compute_type: str,
    cpu_model_size: str | None,
    speech_timing: bool,
    transcript_path: str | Path | None = None,
    transcribe_fn: TranscribeFn | None = None,
    align_words_fn: AlignFn = align_words,
    stage_callback: StageCallback | None = None,
    transcription_callback: WordsCallback | None = None,
) -> CanonicalSpeechPlan:
    """Run the existing Layer 2 sequence once and freeze its final words."""

    transcription_kwargs = {
        "language": language,
        "prompt": prompt,
        "model_size": model_size,
        "device": device,
        "compute_type": compute_type,
        "cpu_model_size": cpu_model_size,
        **({"speech_timing": True} if speech_timing else {}),
    }
    _notify(stage_callback, "transcription", False)
    if transcribe_fn is None or transcribe_fn is transcribe:
        transcription = transcribe_with_provenance(
            transcription_audio_path, **transcription_kwargs
        )
    else:
        produced = transcribe_fn(transcription_audio_path, **transcription_kwargs)
        transcription = (
            produced
            if isinstance(produced, TranscriptionResult)
            else _legacy_transcription_result(
                list(produced),
                model=model_size,
                device=device,
                compute_type=compute_type,
                prompt=prompt,
            )
        )
    _notify(stage_callback, "transcription", True)
    if transcription_callback is not None:
        transcription_callback(transcription.words)
    words = list(transcription.words)
    primary = transcription
    recovery_windows = ()
    rejected_words = ()
    corroboration_segments = ()

    script_applied = bool(transcript_path and words)
    script_hash = None
    if script_applied:
        _notify(stage_callback, "script_alignment", False)
        words = align_to_script(words, transcript_path)
        script_hash = hashlib.sha256(Path(transcript_path).read_bytes()).hexdigest()
        _notify(stage_callback, "script_alignment", True)

    words = normalize_numeric_words(words)

    alignment_applied = False
    if not speech_timing:
        alignment_state = "disabled"
    elif not words:
        alignment_state = "empty_transcript"
    else:
        _notify(stage_callback, "acoustic_alignment", False)
        words = align_words_fn(alignment_audio_path, words, language=language)
        _notify(stage_callback, "acoustic_alignment", True)
        if language.lower().startswith("en"):
            alignment_applied = True
            alignment_state = "applied"
        else:
            alignment_state = "unsupported_language"

        # Recovery is part of the real runtime, not injected test/legacy
        # transcribers or supplied-script correction. CTC is a second opinion
        # on content, not a replacement for decoder onset timestamps.
        if (language.lower().startswith("en") and not script_applied and primary.segments
                and (transcribe_fn is None or transcribe_fn is transcribe)):
            from faster_whisper.audio import decode_audio
            duration = len(decode_audio(str(transcription_audio_path), sampling_rate=16000)) / 16000
            recovery_windows = _uncertain_windows(words, duration)
            loops = ()
            if recovery_windows:
                try:
                    recovery = recover_uncertain_windows(transcription_audio_path, recovery_windows,
                        language=language, primary_words=primary.words)
                except OSError as exc:
                    warnings.warn(f"Offline ASR recovery unavailable; retaining primary decode: {exc}", RuntimeWarning)
                    recovery_windows = ()
                else:
                    # The same primary model with VAD is a corroborating view,
                    # never a destructive transcript replacement. It can hear
                    # soundtrack vocals the recovery decoder skips, while the
                    # original unfiltered view guards against VAD-only lyrics.
                    corroboration = transcribe_with_provenance(transcription_audio_path,
                        **{**transcription_kwargs, "speech_timing": False},
                        vad_parameters={"min_silence_duration_ms": 100, "speech_pad_ms": 30})
                    corroboration_segments = corroboration.segments
                    loops = recovery.rejected_loops
                    in_window = lambda w: any(start <= w.start < end
                                              for start, end in recovery_windows)
                    recovered = _merge_recovery_words(list(primary.words),
                        [w for w in corroboration.words if in_window(w)],
                        [w for w in recovery.words if in_window(w)],
                        tuple((start, end) for start, end, _text in loops))
                    words = align_words_fn(alignment_audio_path, normalize_numeric_words(recovered), language=language)
                    transcription = recovery
                    alignment_state = "recovered"
            # A weak letter alignment by itself cannot veto speech under music:
            # require corroborating decoder uncertainty. Record the decision.
            rejected = _unsupported_word_indices(words)
            rejected_words = (*(text for _start, _end, text in loops),
                              *(words[i].text for i in sorted(rejected)))
            words = [w for i, w in enumerate(words) if i not in rejected]

    words = normalize_transcript_words(words)
    canonical_words = tuple(
        CanonicalWord.from_legacy(index, word) for index, word in enumerate(words)
    )
    fallback_model = cpu_model_size or _default_cpu_model(language)
    provenance = SpeechProvenance(
        asr_engine=transcription.engine,
        asr_package_version=transcription.package_version,
        requested_model=model_size,
        requested_device=device,
        requested_compute_type=compute_type,
        fallback_model=fallback_model,
        effective_model=transcription.effective_model,
        effective_device=transcription.effective_device,
        effective_compute_type=transcription.effective_compute_type,
        language=language,
        speech_timing=speech_timing,
        prompt_fingerprint=transcription.prompt_fingerprint,
        script_correction_applied=script_applied,
        script_content_hash=script_hash,
        alignment_applied=alignment_applied,
        alignment_model=ALIGNMENT_MODEL,
        alignment_revision=ALIGNMENT_REVISION,
        alignment_language=language,
        alignment_state=alignment_state,
        normalization_stages=NORMALIZATION_STAGES,
        primary_model=primary.effective_model,
        primary_device=primary.effective_device,
        primary_compute_type=primary.effective_compute_type,
        recovery_windows=recovery_windows,
        transcription_segments=(*primary.segments, *transcription.segments) if recovery_windows else primary.segments,
        rejected_words=rejected_words,
        corroboration_segments=corroboration_segments,
    )
    return CanonicalSpeechPlan(
        schema_version=SPEECH_PLAN_SCHEMA_VERSION,
        language=language,
        words=canonical_words,
        provenance=provenance,
    )
