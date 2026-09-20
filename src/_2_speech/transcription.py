"""Local faster-whisper integration with word-level timestamps."""

from __future__ import annotations

import warnings
import hashlib
import importlib.metadata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.core.models import Word


DEFAULT_GPU_MODEL = "distil-large-v3"
DEFAULT_CPU_MODEL_ENGLISH = "small.en"
DEFAULT_CPU_MODEL_MULTILINGUAL = "small"
PROMPT_CHAR_LIMIT = 500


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


def transcribe(
    audio_path: str | Path,
    *,
    language: str = "en",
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
    language: str = "en",
    prompt: str | None = None,
    model_size: str = DEFAULT_GPU_MODEL,
    device: str = "cuda",
    compute_type: str = "float16",
    cpu_model_size: str | None = None,
    speech_timing: bool = False,
) -> TranscriptionResult:
    """Transcribe while reporting the model/runtime that actually produced words."""
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    timing_options = {"speech_timing": True} if speech_timing else {}
    fingerprint = prompt_fingerprint(prompt)

    def result(
        words: list[Word], model: str, used_device: str, used_compute_type: str
    ) -> TranscriptionResult:
        return TranscriptionResult(
            words=tuple(words),
            engine="faster-whisper",
            package_version=_package_version("faster-whisper"),
            effective_model=model,
            effective_device=used_device,
            effective_compute_type=used_compute_type,
            prompt_fingerprint=fingerprint,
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
        words = _transcribe_with_model(model, audio_path, language, prompt, **timing_options)
        return result(words, fallback_model, "cpu", "int8")

    try:
        model = _load_model(model_size, device, compute_type)
        words = _transcribe_with_model(model, audio_path, language, prompt, **timing_options)
        return result(words, model_size, device, compute_type)
    except Exception as gpu_exc:
        if device.lower() == "cpu":
            raise

        fallback_model = cpu_model_size or _default_cpu_model(language)
        warnings.warn(
            f"faster-whisper CUDA transcription failed ({gpu_exc}). "
            f"Falling back to {fallback_model!r} on CPU with int8.",
            RuntimeWarning,
            stacklevel=2,
        )

        try:
            model = _load_model(fallback_model, "cpu", "int8")
            words = _transcribe_with_model(model, audio_path, language, prompt, **timing_options)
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
def _load_model(model_size: str, device: str, compute_type: str) -> Any:
    """Load and cache a faster-whisper model without importing it at module load."""
    if device.lower() == "cuda":
        _ensure_cuda_dlls()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run: pip install -r requirements.txt"
        ) from exc

    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
    )


def _cuda_available() -> bool:
    _ensure_cuda_dlls()
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except (ImportError, RuntimeError):
        return False


def _transcribe_with_model(
    model: Any,
    audio_path: Path,
    language: str,
    prompt: str | None,
    *,
    speech_timing: bool = False,
) -> list[Word]:
    """Run faster-whisper and convert its lazy segment stream to Word models."""
    kwargs: dict[str, Any] = {
        "language": language,
        "word_timestamps": True,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "beam_size": 5,
    }
    if prompt:
        kwargs["initial_prompt"] = prompt[:PROMPT_CHAR_LIMIT]
    if speech_timing:
        # Whisper's default VAD retains pauses shorter than two seconds and
        # pads speech by 400 ms. Those pauses get absorbed into word bounds.
        kwargs["vad_parameters"] = {
            "min_silence_duration_ms": 100,
            "speech_pad_ms": 30,
        }

    segments, _info = model.transcribe(str(audio_path), **kwargs)

    words: list[Word] = []
    for segment in segments:
        for word in segment.words or []:
            text = word.word.strip()
            if not text or word.start is None or word.end is None or not any(c.isalnum() for c in text):
                continue
            prob = float(getattr(word, "probability", 1.0)) if getattr(word, "probability", None) is not None else 1.0
            s_val = float(word.start)
            e_val = float(word.end)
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


def _default_cpu_model(language: str) -> str:
    return (
        DEFAULT_CPU_MODEL_ENGLISH
        if language.lower().startswith("en")
        else DEFAULT_CPU_MODEL_MULTILINGUAL
    )
