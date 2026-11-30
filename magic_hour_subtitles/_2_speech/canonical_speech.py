"""Immutable canonical Layer 2 speech output and compatibility builder."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

from magic_hour_subtitles._2_speech.alignment import (
    ALIGNMENT_MODEL,
    ALIGNMENT_REVISION,
    align_to_script,
    align_words,
)
from magic_hour_subtitles._2_speech.transcript_normalizer import (
    normalize_numeric_words,
    normalize_transcript_words,
)
from magic_hour_subtitles._2_speech.transcription import (
    AUTO_LANGUAGE,
    TranscriptionResult,
    _default_cpu_model,
    _package_version,
    prompt_fingerprint,
    transcribe,
    transcribe_with_provenance,
    recover_uncertain_windows,
    speech_gaps,
    RECOVERY_WINDOW_SECONDS,
)
from magic_hour_subtitles.core.models import Word


SPEECH_PLAN_SCHEMA_VERSION = "speech-plan.v1"
# External input contract for words timed by another system (e.g. Magic Hour
# HQ's own ASR); versioned because callers outside this repository write it.
SUPPLIED_WORDS_SCHEMA_VERSION = "timed-words.v1"
NORMALIZATION_STAGES = (
    ("normalize_numeric_words", "v1"),
    ("normalize_transcript_words", "v1"),
    ("separate_stacked_onsets", "v1"),
    ("mark_censor_beeps", "v1"),
)
# Two words cannot be spoken from the same instant. A decoder can still stamp
# both with one onset ("I had" both at 3.10 s); the earlier word then lasts no
# video frame and one-word templates never draw it. 50 ms spans a frame at 20+ FPS.
MIN_ONSET_GAP_SECONDS = 0.05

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
    speaker_id: str | None = None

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
            speaker_id=word.speaker_id,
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
            speaker_id=self.speaker_id,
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
    # sha256 of a supplied timed-words file; None when this engine transcribed.
    supplied_words_hash: str | None = None
    # (start, end) stretches of at least SPEECH_GAP_MIN_SECONDS where voice
    # activity detection hears speech but no final word overlaps: lines the
    # speech model may have missed. Music can register as speech, so this is a
    # review report, not a deletion or recovery signal.
    speech_without_words: tuple[tuple[float, float], ...] = ()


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


def _speech_without_words(audio_path: str | Path, words: list[Word]) -> tuple[tuple[float, float], ...]:
    """Detected speech no final word covers, in stretches of at least SPEECH_GAP_MIN_SECONDS."""
    from faster_whisper.audio import decode_audio
    return speech_gaps(decode_audio(str(audio_path), sampling_rate=16000).astype("float32"), words)


def separate_stacked_onsets(words: list[Word], gap: float = MIN_ONSET_GAP_SECONDS) -> list[Word]:
    """Give each word an onset at least ``gap`` after the previous word's onset.

    Only a word that starts within ``gap`` of its predecessor moves, and only
    when it keeps at least ``gap`` of its own duration; the predecessor then
    ends no later than the moved onset. Text and every other word stay as
    decoded; ``asr_*`` keep the decoder's original stamps.
    """
    result: list[Word] = []
    for word in words:
        if result and word.start - result[-1].start < gap:
            onset = result[-1].start + gap
            if word.end - onset >= gap:
                aligned = word.aligned_start
                word = replace(word, start=onset,
                               aligned_start=None if aligned is None else max(aligned, onset))
                if result[-1].end > onset:
                    result[-1] = replace(result[-1], end=onset)
        result.append(word)
    return result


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
    from magic_hour_subtitles._2_speech.caption_chunker import spoken_phrase_ranges
    rejected = set()
    for phrase in spoken_phrase_ranges(words):
        scores = [words[i].alignment_score for i in phrase if words[i].alignment_score is not None]
        supported = (scores and sum(scores) / len(scores) >= .1) or (
            sum(words[i].confidence for i in phrase) / len(phrase) >= .75)
        if not supported:
            rejected.update(i for i in phrase if words[i].alignment_score is not None
                            and words[i].alignment_score < .1 and words[i].confidence < .5)
    return rejected


# A gap of at least this many seconds between recovered words is a recovery
# omission: primary words inside it are kept. Shorter gaps are pauses within
# the recovery's own phrasing, so primary words never interleave with it.
RECOVERY_OMISSION_SECONDS = 2.


def _in_omission(word: Word, heard: list[Word]) -> bool:
    before = max((o.end for o in heard if o.end <= word.start), default=-math.inf)
    after = min((o.start for o in heard if o.start >= word.end), default=math.inf)
    return after - before >= RECOVERY_OMISSION_SECONDS


# The recovery decode can write a different word where the primary and VAD
# decodes agree ("Bye-bye." for "further." at the end of a 30 s block,
# "Körnungs." for "kernels"). Both agreeing words must be this sure, and the
# recovery word less sure than RECOVERY_DOUBT_CONFIDENCE, for them to replace
# it; an unsure agreement leaves the recovery its authority.
AGREED_CONFIDENCE = .9
RECOVERY_DOUBT_CONFIDENCE = .8
# A run of words the recovery decode reads differently ("I mix" for "I'm
# excited") must start and end within this of the primary run it gives way to,
# the decoder timing tolerance used for the same occurrence elsewhere.
RUN_EDGE_TOLERANCE_SECONDS = .35


def _same_slot(a: Word, b: Word) -> bool:
    """Whether two words mostly overlap: over half of the shorter one."""
    shared = min(a.end, b.end) - max(a.start, b.start)
    return shared > .5 * min(a.end - a.start, b.end - b.start)


def _restore_agreed_substitutions(primary: list[Word], corroboration: list[Word],
                                  recovery: list[Word]) -> list[Word]:
    """``recovery`` with its doubtful substitutions undone.

    A single recovery word standing where a single primary word stands is
    replaced. So is a run of consecutive recovery words that the primary
    decode reads differently with the same number of words over the same
    stretch ("I mix" for "I'm excited" at the end of a 30 s block): every
    recovery word in it must be doubtful and every primary word agreed. The
    word count never changes, so the recovery decode's own phrasing is never
    re-split. An unpunctuated replacement keeps the recovery word's sentence
    end, which caption grouping relies on.
    """
    token = lambda w: ''.join(c.lower() for c in w.text if c.isalnum())

    def agreed_elsewhere(agreed: Word, word: Word) -> bool:
        return (token(agreed) != token(word) and agreed.confidence >= AGREED_CONFIDENCE
                and any(token(c) == token(agreed) and abs(c.start - agreed.start) <= .35
                        and c.confidence >= AGREED_CONFIDENCE for c in corroboration)
                and not any(token(r) == token(agreed) and abs(r.start - agreed.start) <= .6 for r in recovery))

    def restored(agreed: Word, word: Word) -> Word:
        stop = word.text[-1] if word.text[-1] in ".?!" and agreed.text[-1].isalnum() else ""
        return replace(agreed, text=agreed.text + stop)

    result = list(recovery)
    for index, word in enumerate(recovery):
        if word.confidence >= RECOVERY_DOUBT_CONFIDENCE:
            continue
        rivals = [p for p in primary if _same_slot(p, word)]
        if len(rivals) != 1 or sum(_same_slot(rivals[0], r) for r in recovery) != 1:
            continue
        if agreed_elsewhere(rivals[0], word):
            result[index] = restored(rivals[0], word)
    blocks = SequenceMatcher(None, [token(w) for w in result], [token(p) for p in primary], autojunk=False)
    for tag, low, high, primary_low, primary_high in blocks.get_opcodes():
        run, rivals = result[low:high], primary[primary_low:primary_high]
        if (tag != "replace" or len(run) < 2 or len(run) != len(rivals)
                or abs(run[0].start - rivals[0].start) > RUN_EDGE_TOLERANCE_SECONDS
                or abs(run[-1].end - rivals[-1].end) > RUN_EDGE_TOLERANCE_SECONDS):
            continue
        if (all(word.confidence < RECOVERY_DOUBT_CONFIDENCE for word in run)
                and all(agreed_elsewhere(agreed, word) for agreed, word in zip(rivals, run))):
            result[low:high] = [restored(agreed, word) for agreed, word in zip(rivals, run)]
    return result


def _merge_recovery_words(primary: list[Word], corroboration: list[Word],
                          recovery: list[Word],
                          rejected_spans: tuple[tuple[float, float], ...] = (),
                          windows: tuple[tuple[float, float], ...] = ()) -> list[Word]:
    """Replace overlapping phrases, retaining primary speech in recovery gaps.

    An omission is not a no-speech verdict. A corroborated VAD phrase may refine
    the primary decode in a gap, but absent corroboration cannot erase it.
    VAD-only music inventions cannot be added.
    Recovery retains authority over competing decodes at the same occurrence.
    A span where the recovery decoder looped (``rejected_spans``) is the one
    exception: overlapping words cannot return, but the rest of a phrase stays.
    Recovery decodes only its ``windows``: a primary phrase crossing a window
    edge keeps its words outside every window ("Both fighting a losing battle
    against the" before a 30 s block that starts mid-sentence). Inside a
    window, a primary word in a gap of at least ``RECOVERY_OMISSION_SECONDS``
    between recovered words is in a recovery omission and stays too: sung
    lyrics with no punctuation or pause form one long phrase, and the recovery
    decoder can skip half a minute of it (Kaiju No. 8 ending, 29.8-61.5 s).
    So does a shorter omission's word that both the primary and the VAD decode
    heard at the same time ("Step one," before "making the glass cold"): two
    views of it outweigh the recovery decoder saying nothing there. A copy the
    recovery placed just beside it is not repeated. When both views are sure of
    that word, a recovery word that merely clips its edge does not hide it
    ("in human" between a stretched "revolution" and "history").
    One exception to that authority: a doubtful recovery word, or an equal run
    of them, standing where the primary and VAD decodes confidently agree on
    other words gives way to them (``_restore_agreed_substitutions``).
    A recovered word that is the primary's word at the same occurrence keeps
    the primary's punctuation and case: the recovery decode is unpunctuated,
    and sentence and clause boundaries drive caption grouping. If the VAD decode
    heard it there too, the recovery decoder's doubt does not lower its
    confidence below what both other views gave it (``_unsupported_word_indices``
    would otherwise delete the "I" of "Can I lie?").
    """
    from magic_hour_subtitles._2_speech.caption_chunker import spoken_phrase_ranges
    token = lambda w: ''.join(c.lower() for c in w.text if c.isalnum())

    def overlaps(utterance: list[Word], words: list[Word]) -> bool:
        low, high = min(w.start for w in utterance), max(w.end for w in utterance)
        return any(w.start < high and w.end > low for w in words)

    def looped(word: Word) -> bool:
        return any(start < word.end and end > word.start for start, end in rejected_spans)

    def same_occurrence(word: Word, others: list[Word], within: float) -> bool:
        return any(token(word) == token(o) and abs(o.start - word.start) <= within for o in others)

    primary = [w for w in primary if not looped(w)]
    corroboration = [w for w in corroboration if not looped(w)]
    recovery = [w for w in recovery if not looped(w)]

    def matching(word: Word, others: list[Word]) -> Word | None:
        return next((o for o in others if token(o) == token(word) and abs(o.start - word.start) <= .35), None)

    def primary_display(word: Word) -> Word:
        same = matching(word, primary)
        if same is None:
            return word
        second = matching(word, corroboration)
        agreed = min(same.confidence, second.confidence) if second is not None else 0.
        if same.text == word.text and agreed <= word.confidence:
            return word
        return replace(word, text=same.text, confidence=max(word.confidence, agreed))

    def sure_in_both(word: Word) -> bool:
        second = matching(word, corroboration)
        return (second is not None and min(word.confidence, second.confidence) >= RECOVERY_DOUBT_CONFIDENCE
                and not same_occurrence(word, result, .6)
                and not any(_same_slot(word, r) for r in result))

    restored = _restore_agreed_substitutions(primary, corroboration, recovery)
    result = [primary_display(w) if w is original else w for w, original in zip(restored, recovery)]
    recovery = restored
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
        elif windows:
            unheard = [w for w in utterance
                       if (not any(r.start < w.end and r.end > w.start for r in result)
                           and (not any(start <= w.start < end for start, end in windows)
                                or _in_omission(w, result)
                                or (same_occurrence(w, corroboration, .35)
                                    and not same_occurrence(w, result, .6))))
                       or sure_in_both(w)]
            result.extend(unheard)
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


def load_supplied_words(path: str | Path) -> tuple[TranscriptionResult, str]:
    """Read externally timed words and return them with the file's sha256.

    ``{"schema_version": "timed-words.v1", "words": [{"text": "Hello",
    "start": 0.12, "end": 0.48, "confidence": 0.98}, ...]}`` with times in
    seconds on the source media clock; ``confidence`` (0-1) is optional.
    Words must be non-empty, ordered by start, with 0 <= start <= end.
    """
    raw = Path(path).read_bytes()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"Timed words {path} are not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != SUPPLIED_WORDS_SCHEMA_VERSION:
        raise ValueError(f"Timed words {path} must be an object with schema_version "
                         f"{SUPPLIED_WORDS_SCHEMA_VERSION!r}")
    entries = data.get("words")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Timed words {path} need a non-empty 'words' list")
    words, previous = [], 0.
    for index, entry in enumerate(entries):
        try:
            text = entry["text"]
            start, end = float(entry["start"]), float(entry["end"])
            confidence = float(entry.get("confidence", 1.))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Timed word {index} in {path} needs text, start and end: {exc}") from exc
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Timed word {index} in {path} has empty text")
        if not all(math.isfinite(v) for v in (start, end, confidence)) or not 0. <= start <= end:
            raise ValueError(f"Timed word {index} in {path} needs finite 0 <= start <= end")
        if start < previous:
            raise ValueError(f"Timed word {index} in {path} starts before the previous word")
        if not 0. <= confidence <= 1.:
            raise ValueError(f"Timed word {index} in {path} has confidence outside 0-1")
        previous = start
        speaker_id = entry.get("speaker_id")
        if speaker_id is not None and (not isinstance(speaker_id, str) or not speaker_id.strip()):
            raise ValueError(f"Timed word {index} in {path} needs a non-empty string speaker_id")
        words.append(Word(text.strip(), start, end, confidence=confidence, asr_start=start, asr_end=end,
                          speaker_id=speaker_id))
    transcription = TranscriptionResult(
        words=tuple(words), engine="supplied", package_version="", effective_model="supplied",
        effective_device="none", effective_compute_type="none", prompt_fingerprint=None)
    return transcription, hashlib.sha256(raw).hexdigest()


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
    supplied_words_path: str | Path | None = None,
    transcribe_fn: TranscribeFn | None = None,
    align_words_fn: AlignFn = align_words,
    stage_callback: StageCallback | None = None,
    transcription_callback: WordsCallback | None = None,
    report_speech_gaps: bool = False,
) -> CanonicalSpeechPlan:
    """Run the existing Layer 2 sequence once and freeze its final words.

    ``supplied_words_path`` replaces ASR with externally timed words
    (``load_supplied_words``). They are still acoustically aligned, but are
    authoritative content: no script correction, recovery decode or
    low-evidence deletion changes them. ``report_speech_gaps`` runs voice
    activity detection on the audio to fill ``speech_without_words``.
    """
    if supplied_words_path is not None and transcript_path is not None:
        raise ValueError("Supplied timed words cannot be combined with a transcript script")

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
    supplied_hash = None
    if supplied_words_path is not None:
        transcription, supplied_hash = load_supplied_words(supplied_words_path)
    elif transcribe_fn is None or transcribe_fn is transcribe:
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
    if language.lower() == AUTO_LANGUAGE:
        # Supplied and injected words carry no detection; they keep the
        # English default this pipeline used before automatic detection.
        language = transcription.language or "en"
        transcription_kwargs["language"] = language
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
        if (language.lower().startswith("en") and not script_applied and supplied_hash is None
            and primary.segments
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
                        tuple((start, end) for start, end, _text in loops),
                        windows=recovery_windows)
                    # Heard inside a rejected loop's span, where the merge keeps nothing.
                    recovered = sorted([*recovered, *(w for w in recovery.redecoded_words if in_window(w))],
                                       key=lambda w: w.start)
                    words = align_words_fn(alignment_audio_path, normalize_numeric_words(recovered), language=language)
                    transcription = recovery
                    alignment_state = "recovered"
            # A weak letter alignment by itself cannot veto speech under music:
            # require corroborating decoder uncertainty. Record the decision.
            rejected = set() if supplied_hash is not None else _unsupported_word_indices(words)
            rejected_words = (*(text for _start, _end, text in loops),
                              *(words[i].text for i in sorted(rejected)))
            words = [w for i, w in enumerate(words) if i not in rejected]

    words = separate_stacked_onsets(normalize_transcript_words(words))
    # Injected transcribers (tests, legacy callers) run on no real audio.
    real_audio = supplied_words_path is not None or transcribe_fn is None or transcribe_fn is transcribe
    if real_audio and supplied_words_path is None and words:
        # A word bleeped out of the soundtrack is captioned "***" (founder 2026-11-28).
        from faster_whisper.audio import decode_audio
        from .censor_beeps import find_censor_beeps, mark_censor_beeps
        try:
            audio = decode_audio(str(transcription_audio_path), sampling_rate=16000)
        except (OSError, ValueError) as exc:  # PyAV raises ValueError subclasses for unreadable media
            warnings.warn(f"Censor-beep check skipped; audio could not be decoded: {exc}", RuntimeWarning)
        else:
            words = mark_censor_beeps(words, find_censor_beeps(audio))
    speech_without_words = (_speech_without_words(transcription_audio_path, words)
                            if report_speech_gaps and real_audio else ())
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
        supplied_words_hash=supplied_hash,
        speech_without_words=speech_without_words,
    )
    return CanonicalSpeechPlan(
        schema_version=SPEECH_PLAN_SCHEMA_VERSION,
        language=language,
        words=canonical_words,
        provenance=provenance,
    )
