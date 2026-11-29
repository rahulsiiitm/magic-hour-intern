"""Local faster-whisper integration with word-level timestamps."""

from __future__ import annotations

import warnings
import hashlib
import importlib.metadata
import re
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

from magic_hour_subtitles.core.models import Word


DEFAULT_GPU_MODEL = "large-v3-turbo"
# Detect the spoken language like the production subtitle worker does. The
# detected code then drives the prompt, alignment and recovery choices.
AUTO_LANGUAGE = "auto"
# Style-only prompt for English when the caller supplies none.
DEFAULT_ENGLISH_PROMPT = "Punctuated transcript: Yes. No. Well, okay."
DEFAULT_CPU_MODEL_ENGLISH = "small.en"
DEFAULT_CPU_MODEL_MULTILINGUAL = "small"
PROMPT_CHAR_LIMIT = 500
CACHED_RECOVERY_MODEL = "large-v3-turbo"
RECOVERY_WINDOW_SECONDS = 30.
# Speech before the first decoded word: with the style prompt, Whisper can
# start its first segment after a short opening line by another voice ("Close
# to them." before the speaker, 0.0-0.5 s). A stretch at least this long that
# holds at least OPENING_MIN_SPEECH seconds of detected speech is decoded again
# on its own.
OPENING_MIN_SECONDS = .3
OPENING_MIN_SPEECH = .15
# Short openings over music make Whisper invent text or echo its prompt
# ("No. Well, okay." on 4 of 26 evaluation clips, average log probability
# -0.88 to -1.41); the real opening line scored -0.43. Keep only confident
# opening segments that are not a piece of the prompt.
OPENING_MIN_LOGPROB = -.6
# Speech the decoder skipped anywhere else ("Come on. Come on. Three, two..."
# over a demonstration): each stretch of detected speech of at least
# SPEECH_GAP_MIN_SECONDS that no word covers (within SPEECH_GAP_WORD_MARGIN)
# is decoded on its own, for English caption timing only. Segments need the opening's confidence;
# on 11 flagged stretches from six clips, made-up text scored -0.68 to -1.30
# and the one real line -0.35. A confident "Grrrr..." over a fight is
# rejected by Whisper's own repeated-text measure.
SPEECH_GAP_MIN_SECONDS = 1.
SPEECH_GAP_WORD_MARGIN = .3
RECOVERED_MAX_COMPRESSION_RATIO = 2.4
# Whisper can split one written word into two tokens: "26" "%", "next" "-gen"
# and "o" "'clock". The second token has no leading space and starts where the
# first ends. Only these three shapes are joined, so scripts written without
# spaces are never glued together, and a spaced dialogue dash stays its own word.
CONTINUATION_MAX_GAP_SECONDS = .05
_PERCENT_TAIL = re.compile(r"""^%[.,!?;:…"'”’)\]]*$""")
_HYPHEN_TAIL = re.compile(r"""^-[^\W_][\w'’-]*[.,!?;:…"”)\]]*$""")
_APOSTROPHE_TAIL = re.compile(r"""^['’][^\W\d_][\w'’-]*[.,!?;:…"”)\]]*$""")


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def prompt_fingerprint(prompt: str | None) -> str | None:
    """Hash the exact prompt text Faster-Whisper receives."""
    if not prompt:
        return None
    effective = prompt[:PROMPT_CHAR_LIMIT]
    return hashlib.sha256(effective.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TranscriptionResult:
    """Transcribed words plus truthful evidence-producing runtime identity."""

    words: tuple[Word, ...]
    engine: str
    package_version: str
    effective_model: str
    effective_device: str
    effective_compute_type: str
    prompt_fingerprint: str | None
    # start, end, no_speech_prob, avg_logprob, accepted. Keep rejected spans
    # in the audit rather than silently losing their decoding evidence.
    segments: tuple[tuple[float, float, float, float, bool], ...] = ()
    # Recovery-only repetitions rejected after checking the primary decode:
    # start, end, text. This is decoder disagreement, not proof of silence.
    rejected_loops: tuple[tuple[float, float, str], ...] = ()
    # Language the decoder actually used (detected when AUTO_LANGUAGE was asked).
    language: str | None = None
    # Recovery-only words heard by a later restart inside a rejected loop's
    # span. Kept apart from ``words`` because the span still suppresses every
    # decode's words, and these replace what it removed.
    redecoded_words: tuple[Word, ...] = ()


def transcribe(
    audio_path: str | Path,
    *,
    language: str = AUTO_LANGUAGE,
    prompt: str | None = None,
    model_size: str = DEFAULT_GPU_MODEL,
    device: str = "cuda",
    compute_type: str = "float16",
    cpu_model_size: str | None = None,
    speech_timing: bool = False,
) -> list[Word]:
    """Transcribe audio locally, falling back to CPU/int8 when CUDA fails."""
    return list(
        transcribe_with_provenance(
            audio_path,
            language=language,
            prompt=prompt,
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            cpu_model_size=cpu_model_size,
            speech_timing=speech_timing,
        ).words
    )


def transcribe_with_provenance(
    audio_path: str | Path,
    *,
    language: str = AUTO_LANGUAGE,
    prompt: str | None = None,
    model_size: str = DEFAULT_GPU_MODEL,
    device: str = "cuda",
    compute_type: str = "float16",
    cpu_model_size: str | None = None,
    speech_timing: bool = False,
    vad_parameters: dict[str, int] | None = None,
) -> TranscriptionResult:
    """Transcribe while reporting the model/runtime that actually produced words."""
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    timing_options = {"speech_timing": True} if speech_timing else {}
    if vad_parameters is not None:
        timing_options["vad_parameters"] = vad_parameters
    evidence: list[tuple[float, float, float, float, bool]] = []
    timing_options["evidence"] = evidence
    resolved_language = language

    def decode(model: Any) -> list[Word]:
        nonlocal resolved_language
        resolved_language = _resolve_language(model, audio_path, language)
        return _transcribe_with_model(model, audio_path, resolved_language, prompt, **timing_options)

    def result(
        words: list[Word], model: str, used_device: str, used_compute_type: str
    ) -> TranscriptionResult:
        english = resolved_language.lower().startswith("en")
        return TranscriptionResult(
            words=tuple(words),
            engine="faster-whisper",
            package_version=_package_version("faster-whisper"),
            effective_model=model,
            effective_device=used_device,
            effective_compute_type=used_compute_type,
            prompt_fingerprint=prompt_fingerprint(prompt or (DEFAULT_ENGLISH_PROMPT if english else None)),
            segments=tuple(evidence),
            language=resolved_language,
        )

    if device.lower() == "cuda" and not _cuda_available():
        fallback_model = cpu_model_size or _default_cpu_model(language)
        warnings.warn(
            "CUDA is not available to CTranslate2. "
            f"Using {fallback_model!r} on CPU with int8.",
            RuntimeWarning,
            stacklevel=2,
        )
        model = _load_model(fallback_model, "cpu", "int8")
        words = decode(model)
        return result(words, fallback_model, "cpu", "int8")

    try:
        model = _load_model(model_size, device, compute_type)
        words = decode(model)
        return result(words, model_size, device, compute_type)
    except Exception as gpu_exc:
        if device.lower() == "cpu":
            raise
        evidence.clear()

        fallback_model = cpu_model_size or _default_cpu_model(language)
        warnings.warn(
            f"faster-whisper CUDA transcription failed ({gpu_exc}). "
            f"Falling back to {fallback_model!r} on CPU with int8.",
            RuntimeWarning,
            stacklevel=2,
        )

        try:
            model = _load_model(fallback_model, "cpu", "int8")
            words = decode(model)
            return result(words, fallback_model, "cpu", "int8")
        except Exception as cpu_exc:
            raise RuntimeError(
                "faster-whisper failed on both CUDA and CPU. "
                f"CUDA error: {gpu_exc}; CPU error: {cpu_exc}"
            ) from cpu_exc


def _ensure_cuda_dlls() -> None:
    """Ensure CUDA runtime DLLs (cublas64_12.dll, etc.) from torch/lib are discoverable on Windows."""
    import sys
    if sys.platform == "win32":
        try:
            import os
            import torch

            torch_lib = Path(torch.__file__).parent / "lib"
            if torch_lib.is_dir():
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(torch_lib))
                os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass


@lru_cache(maxsize=4)
def _load_model(model_size: str, device: str, compute_type: str, *, local_files_only: bool = False) -> Any:
    """Load and cache a faster-whisper model without importing it at module load."""
    if device.lower() == "cuda":
        _ensure_cuda_dlls()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run: pip install -e ."
        ) from exc

    from magic_hour_subtitles.core.models import resolve_bundled_reference
    resolved_model = resolve_bundled_reference(model_size)
    return WhisperModel(
        resolved_model,
        device=device,
        compute_type=compute_type,
        **({"local_files_only": True} if local_files_only else {}),
    )


def _spelled_out_suppression(model: Any) -> list[int]:
    """Whisper's default symbol suppression plus every vocabulary token holding "*".

    Whisper learned from subtitles that star out swear words ("f**k"); with
    these tokens unavailable it spells out what it hears, so captions stay
    uncensored (Rahul 2026-11-29). Audio that was itself censored is captioned
    "***" by ``censor_beeps`` instead. Models without a readable vocabulary
    (test doubles) keep the default.
    """
    tokenizer = getattr(model, "hf_tokenizer", None)
    size = tokenizer.get_vocab_size() if tokenizer is not None else None
    if not isinstance(size, int):
        return [-1]
    if id(tokenizer) not in _STAR_TOKENS:
        _STAR_TOKENS[id(tokenizer)] = tuple(i for i in range(size) if "*" in (tokenizer.id_to_token(i) or ""))
    return [-1, *_STAR_TOKENS[id(tokenizer)]]


# Star-holding token ids per loaded tokenizer (models are cached, so are these).
_STAR_TOKENS: dict[int, tuple[int, ...]] = {}


def _cuda_available() -> bool:
    _ensure_cuda_dlls()
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except (ImportError, RuntimeError):
        return False


def _resolve_language(model: Any, audio_path: Path, language: str) -> str:
    """Return ``language``, or Whisper's detection on speech for AUTO_LANGUAGE.

    Detection uses the first 30 s of VAD-kept speech, as the production
    worker's ``transcribe(language=None, vad_filter=True)`` does, so an
    instrumental intro cannot decide the language. Audio where VAD keeps
    nothing is detected from its unfiltered opening instead.
    """
    if language.lower() != AUTO_LANGUAGE:
        return language
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import get_speech_timestamps

    audio = decode_audio(str(audio_path), sampling_rate=16000)
    detected, _probability, _all = model.detect_language(
        audio, vad_filter=bool(get_speech_timestamps(audio)))
    return detected


def _transcribe_with_model(
    model: Any,
    audio_path: Path,
    language: str,
    prompt: str | None,
    *,
    speech_timing: bool = False,
    evidence: list | None = None,
    vad_parameters: dict[str, int] | None = None,
) -> list[Word]:
    """Run faster-whisper and convert its lazy segment stream to Word models."""
    kwargs: dict[str, Any] = {
        "language": language,
        "word_timestamps": True,
        "vad_filter": not speech_timing,
        "condition_on_previous_text": False,
        "beam_size": 5,
        "temperature": 0.,
        "suppress_tokens": _spelled_out_suppression(model),
    }
    if not prompt and language.lower().startswith("en"):
        # Without previous-text conditioning, large-v3-turbo writes unpunctuated
        # lower case; a short punctuated prompt sets the style. Caption chunking
        # relies on sentence and clause punctuation.
        prompt = DEFAULT_ENGLISH_PROMPT
    if prompt:
        kwargs["initial_prompt"] = prompt[:PROMPT_CHAR_LIMIT]
    if vad_parameters is not None:
        kwargs["vad_parameters"] = vad_parameters
    segments, _info = model.transcribe(str(audio_path), **kwargs)
    words = _segment_words(segments, evidence=evidence)
    words = _recover_opening(model, audio_path, words, kwargs, evidence) + words
    if speech_timing and language.lower().startswith("en"):
        # Caption timing only: the VAD-filtered decodes (plain subtitles, the
        # recovery pass's second opinion) never gain recovered words.
        words = _recover_gaps(model, audio_path, words, kwargs, evidence)
    return words


def speech_gaps(audio, words: Sequence[Word]) -> tuple[tuple[float, float], ...]:
    """Detected speech in 16 kHz ``audio`` that no word covers, in long enough stretches."""
    from faster_whisper.vad import get_speech_timestamps
    covered = sorted((w.start - SPEECH_GAP_WORD_MARGIN, w.end + SPEECH_GAP_WORD_MARGIN) for w in words)
    gaps = []
    for span in get_speech_timestamps(audio):
        start, end = span["start"] / 16000, span["end"] / 16000
        cursor = start
        for low, high in covered:
            if high <= cursor or low >= end:
                continue
            if low - cursor >= SPEECH_GAP_MIN_SECONDS:
                gaps.append((round(cursor, 2), round(low, 2)))
            cursor = max(cursor, high)
        if end - cursor >= SPEECH_GAP_MIN_SECONDS:
            gaps.append((round(cursor, 2), round(end, 2)))
    return tuple(gaps)


def _recover_gaps(model: Any, audio_path: Path, words: list[Word], kwargs: dict[str, Any],
                  evidence: list | None) -> list[Word]:
    """``words`` plus confident speech Whisper skipped between them.

    Each stretch from ``speech_gaps`` is decoded on its own with the same
    settings. Existing words are never changed or removed.
    """
    if not words:
        return words
    from faster_whisper.audio import decode_audio
    audio = decode_audio(str(audio_path), sampling_rate=16000).astype("float32")
    prompt = " ".join(str(kwargs.get("initial_prompt", "")).lower().split())
    recovered: list[Word] = []
    for low, high in speech_gaps(audio, words):
        segments, _info = model.transcribe(audio[round(low * 16000):round(high * 16000)],
                                           **{**kwargs, "vad_filter": False})
        confident = [segment for segment in segments
                     if float(getattr(segment, "avg_logprob", -9.)) >= OPENING_MIN_LOGPROB
                     and float(getattr(segment, "compression_ratio", 0.)) <= RECOVERED_MAX_COMPRESSION_RATIO
                     and " ".join(str(getattr(segment, "text", "")).lower().split()) not in prompt]
        recovered += [word for word in _segment_words(confident, offset=low, evidence=evidence)
                      if word.end <= high + .05]
    return sorted([*words, *recovered], key=lambda word: word.start) if recovered else words


def _recover_opening(model: Any, audio_path: Path, words: list[Word], kwargs: dict[str, Any],
                     evidence: list | None) -> list[Word]:
    """Words Whisper skipped before its first decoded word, or [].

    The stretch before the first word is decoded on its own with the same
    settings when the voice activity detector finds speech in it. Only
    confident segments (OPENING_MIN_LOGPROB) that are not a piece of the prompt
    are kept, so music or silence there adds nothing.
    """
    if not words or words[0].start < OPENING_MIN_SECONDS:
        return []
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import get_speech_timestamps
    first = words[0].start
    audio = decode_audio(str(audio_path), sampling_rate=16000)[:round(first * 16000)]
    speech = sum(span["end"] - span["start"] for span in get_speech_timestamps(audio)) / 16000
    if speech < OPENING_MIN_SPEECH:
        return []
    segments, _info = model.transcribe(audio, **kwargs)
    prompt = " ".join(str(kwargs.get("initial_prompt", "")).lower().split())
    confident = [segment for segment in segments
                 if float(getattr(segment, "avg_logprob", -9.)) >= OPENING_MIN_LOGPROB
                 and " ".join(str(getattr(segment, "text", "")).lower().split()) not in prompt]
    return [word for word in _segment_words(confident, evidence=evidence) if word.end <= first + .05]


def _segment_words(segments, *, offset: float = 0., evidence: list | None = None) -> list[Word]:
    """Gate jointly weak/no-speech decodes without vetoing speech under music."""

    words: list[Word] = []
    for segment in segments:
        no_speech = float(getattr(segment, "no_speech_prob", 0.))
        logprob = float(getattr(segment, "avg_logprob", 0.))
        accepted = not (no_speech >= .6 and logprob <= -1.)
        if evidence is not None:
            evidence.append((float(getattr(segment, "start", 0.)) + offset,
                             float(getattr(segment, "end", 0.)) + offset,
                             no_speech, logprob, accepted))
        if not accepted:
            continue
        for word in segment.words or []:
            text = word.word.strip()
            if not text or word.start is None or word.end is None:
                continue
            if words and _continues_word(words[-1], word.word, float(word.start) + offset):
                end = max(words[-1].end, float(word.end) + offset)
                probability = getattr(word, "probability", None)
                words[-1] = replace(words[-1], text=words[-1].text + text, end=end,
                    asr_end=end, aligned_end=end,
                    confidence=words[-1].confidence if probability is None
                    else min(words[-1].confidence, float(probability)))
                continue
            if not any(c.isalnum() for c in text):
                continue
            prob = float(getattr(word, "probability", 1.0)) if getattr(word, "probability", None) is not None else 1.0
            s_val = float(word.start) + offset
            e_val = float(word.end) + offset
            words.append(
                Word(
                    text=text,
                    start=s_val,
                    end=e_val,
                    confidence=prob,
                    asr_start=s_val,
                    asr_end=e_val,
                    aligned_start=s_val,
                    aligned_end=e_val,
                )
            )
    return words


def _continues_word(previous: Word, raw: str, start: float) -> bool:
    """Whether the raw decoder token ``raw`` is the rest of ``previous``."""
    if raw[:1].isspace() or start - previous.end > CONTINUATION_MAX_GAP_SECONDS:
        return False
    token = raw.strip()
    if _PERCENT_TAIL.match(token):
        return previous.text[-1:].isdigit()
    return bool(_HYPHEN_TAIL.match(token) or _APOSTROPHE_TAIL.match(token)) and previous.text[-1:].isalnum()


def recover_uncertain_windows(
    audio_path: str | Path, windows: tuple[tuple[float, float], ...], *, language: str,
    primary_words: Sequence[Word] = (),
) -> TranscriptionResult:
    """Offline-only recovery on original, bounded decoder windows.

    Short isolated music crops deprive Whisper of linguistic context and can
    invent lyrics. Decode complete 30-second blocks instead, without destructive
    VAD or stochastic temperature fallback. Never download the recovery model.
    """
    from faster_whisper.audio import decode_audio

    model = _load_model(CACHED_RECOVERY_MODEL, "cpu", "int8", local_files_only=True)
    audio = decode_audio(str(audio_path), sampling_rate=16000)
    words, evidence, loops, redecoded = [], [], [], []
    for start, end in windows:
        segments, _ = model.transcribe(audio[round(start * 16000):round(end * 16000)],
            language=language, word_timestamps=True, vad_filter=False,
            condition_on_previous_text=False, beam_size=5, temperature=0.,
            suppress_tokens=_spelled_out_suppression(model))
        for segment in segments:
            utterance = _segment_words([segment], offset=start, evidence=evidence)
            # Whisper sometimes assigns a pause to a word ("hear" spanning
            # several seconds). Re-decode near that word's end for a timing
            # second opinion. A crop cannot introduce or remove transcript
            # tokens; only an agreed run, or the same long word ending at the
            # same occurrence, can supply replacement timestamps.
            stretched = [w for w in utterance if w.end - w.start >= 1.25]
            for word in stretched:
                low = max(start, word.end - 2.)
                high = min(end, float(segment.end) + start + .5)
                cropped, _ = model.transcribe(audio[round(low * 16000):round(high * 16000)],
                    language=language, word_timestamps=True, vad_filter=False,
                    condition_on_previous_text=False, beam_size=5, temperature=0.,
                    suppress_tokens=_spelled_out_suppression(model))
                candidate = _segment_words(cropped, offset=low, evidence=evidence)
                utterance = _retime_agreed_words(utterance, candidate)
            utterance, looped = split_repetition_loops(utterance, primary_words=primary_words)
            words.extend(utterance)
            loops.extend(looped)
            for loop_start, loop_end, _text in looped:
                if loop_end - loop_start >= LOOP_RETRY_MIN_SECONDS:
                    redecoded.extend(_redecode_after_loop(
                        model, audio, loop_start, loop_end, end, language=language,
                        primary_words=primary_words, evidence=evidence))
    return TranscriptionResult(tuple(words), "faster-whisper", _package_version("faster-whisper"),
                               CACHED_RECOVERY_MODEL, "cpu", "int8", None, tuple(evidence), tuple(loops),
                               redecoded_words=tuple(redecoded))


# A loop this long hides whatever is said after the sound that started it: on a
# comedy short, shouting at the start of a 30 s block filled 20.8 s with one
# word and the closing lines were in no decode. Decoding again from later
# fixed points heard them. Temperature stays 0, so a re-render gets the same
# words.
LOOP_RETRY_MIN_SECONDS = 10.
LOOP_RETRY_STEP_SECONDS = 5.
LOOP_RETRY_MIN_TAIL_SECONDS = 3.
# Whisper's own low-confidence limit. The stricter OPENING_MIN_LOGPROB would
# drop the real closing line above (-0.68), while its loop scored -0.1.
LOOP_RETRY_MIN_LOGPROB = -1.


def _redecode_after_loop(
    model: Any, audio: Any, loop_start: float, loop_end: float, window_end: float, *,
    language: str, primary_words: Sequence[Word], evidence: list,
) -> list[Word]:
    """Words inside a rejected loop's span from the first later restart that does not loop.

    A restart whose decode repeats itself anywhere (a rejected run, or a segment
    over RECOVERED_MAX_COMPRESSION_RATIO) is discarded whole and the next one is
    tried. If every restart repeats itself, nothing is added.
    """
    restart = loop_start + LOOP_RETRY_STEP_SECONDS
    while restart <= loop_end - LOOP_RETRY_MIN_TAIL_SECONDS:
        segments, _ = model.transcribe(audio[round(restart * 16000):round(window_end * 16000)],
            language=language, word_timestamps=True, vad_filter=False,
            condition_on_previous_text=False, beam_size=5, temperature=0.,
            suppress_tokens=_spelled_out_suppression(model))
        found, seen, repeated = [], [], False
        for segment in segments:
            if float(getattr(segment, "compression_ratio", 0.)) > RECOVERED_MAX_COMPRESSION_RATIO:
                repeated = True
                break
            if float(getattr(segment, "avg_logprob", 0.)) < LOOP_RETRY_MIN_LOGPROB:
                continue
            heard, looped = split_repetition_loops(
                _segment_words([segment], offset=restart, evidence=seen), primary_words=primary_words)
            if looped:
                repeated = True
                break
            found.extend(heard)
        if not repeated:
            evidence.extend(seen)
            return [word for word in found if loop_start <= word.start < loop_end]
        restart += LOOP_RETRY_STEP_SECONDS
    return []


# Whisper without VAD or temperature fallback can lock into repeating one token
# over music ("no, no, no, no, ..."). Require disagreement from the primary
# decode before rejecting a repeated stretch; genuine repeated speech stays.
REPETITION_LOOP_MIN = 4


def split_repetition_loops(
    words: list[Word], *, primary_words: Sequence[Word] = (),
) -> tuple[list[Word], list[tuple[float, float, str]]]:
    """Reject 4+ repeated recovery tokens unless the primary repeats them too.

    Agreement requires 4+ consecutive matching primary tokens at the same
    occurrence, allowing the existing 350 ms decoder timing tolerance.
    Returns kept words and one (start, end, text) record per rejected run.
    """
    token = lambda w: "".join(c for c in w.text.casefold() if c.isalnum())
    kept, loops, index = [], [], 0
    while index < len(words):
        end = index + 1
        while end < len(words) and token(words[end]) and token(words[end]) == token(words[index]):
            end += 1
        if token(words[index]) and end - index >= REPETITION_LOOP_MIN:
            start_time, end_time = words[index].start, words[end - 1].end
            agreeing_run = 0
            for primary in primary_words:
                if primary.start >= end_time + .35 or primary.end <= start_time - .35:
                    continue
                agreeing_run = agreeing_run + 1 if token(primary) == token(words[index]) else 0
                if agreeing_run >= REPETITION_LOOP_MIN:
                    break
            if agreeing_run >= REPETITION_LOOP_MIN:
                kept.extend(words[index:end])
            else:
                loops.append((start_time, end_time,
                              " ".join(w.text for w in words[index:end])))
        else:
            kept.extend(words[index:end])
        index = end
    return kept, loops


def _retime_agreed_words(words: list[Word], candidate: list[Word]) -> list[Word]:
    """Preserve content and occurrence identity when refining absorbed pauses."""
    token = lambda w: ''.join(c.lower() for c in w.text if c.isalnum())
    result = list(words)
    for block in SequenceMatcher(None, [token(w) for w in words],
                                 [token(w) for w in candidate], autojunk=False).get_matching_blocks():
        for i, j in zip(range(block.a, block.a + block.size), range(block.b, block.b + block.size)):
            old, new = words[i], candidate[j]
            if block.size < 3 and not (old.end - old.start >= 1.25 and abs(old.end - new.end) <= .2):
                continue
            result[i] = replace(old, start=new.start, end=new.end,
                                asr_start=new.start, asr_end=new.end,
                                aligned_start=new.start, aligned_end=new.end)
    # A matching crop must not reverse untouched neighbouring tokens.
    if any(a.end > b.start + .05 for a, b in zip(result, result[1:])):
        return words
    return result


def _default_cpu_model(language: str) -> str:
    return (
        DEFAULT_CPU_MODEL_ENGLISH
        if language.lower().startswith("en")
        else DEFAULT_CPU_MODEL_MULTILINGUAL
    )
