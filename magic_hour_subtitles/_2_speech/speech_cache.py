"""Persistent cache of a video's final speech plan, so a re-render skips speech.

A restyle (another template, look, font or colour) needs the same words, so
``build_canonical_speech_plan`` runs once per video and speech setting. The
key covers the source video's bytes, every setting that reaches speech, the
speech code itself (``source_fingerprint``) and the libraries that decode and
align, so a code or model change is a miss rather than a stale result. Runs
that fell back to another model (CUDA to CPU) are not cached: their words
belong to the fallback model, not the requested one.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from magic_hour_subtitles.core.models import cache_directory, cache_limit_bytes, prune_cache_folder, source_fingerprint

CACHE_FORMAT = "speech-cache.v1"
# Entries are kilobytes; the cap only bounds a worker that never restarts.
SPEECH_CACHE_LIMIT_MB = 256
_TUPLE_FIELDS = ("recovery_windows", "transcription_segments", "corroboration_segments", "rejected_words",
                 "normalization_stages", "speech_without_words")


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def _file_hash(path) -> str | None:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def speech_cache_key(source_video, settings: dict) -> str:
    """Content key for the speech plan of ``source_video`` under ``settings``."""
    from magic_hour_subtitles._0_media import ffmpeg
    from magic_hour_subtitles._0_media.identity import media_sha256
    from . import alignment, canonical_speech, censor_beeps, transcript_normalizer, transcription
    manifest = {
        "format": CACHE_FORMAT,
        "source": media_sha256(source_video),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in sorted(settings.items())
                     if k not in ("transcript_path", "supplied_words_path")},
        "transcript": _file_hash(settings.get("transcript_path")),
        "supplied_words": _file_hash(settings.get("supplied_words_path")),
        # ffmpeg extracts the soundtrack when speech timing is off.
        "code": source_fingerprint(transcription, canonical_speech, alignment, transcript_normalizer, censor_beeps,
                                   ffmpeg),
        "libraries": {p: _version(p) for p in ("faster-whisper", "ctranslate2", "transformers", "torch")},
    }
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _plan_to_json(plan) -> dict:
    return {"format": CACHE_FORMAT, "plan": asdict(plan)}


def _tupled(value):
    return tuple(_tupled(v) for v in value) if isinstance(value, list) else value


def _plan_from_json(data: dict):
    from .canonical_speech import CanonicalSpeechPlan, CanonicalWord, SpeechProvenance
    if data.get("format") != CACHE_FORMAT:
        raise ValueError(f"Unsupported speech cache format {data.get('format')!r}")
    plan = data["plan"]
    provenance = {k: (_tupled(v) if k in _TUPLE_FIELDS else v) for k, v in plan["provenance"].items()}
    return CanonicalSpeechPlan(schema_version=plan["schema_version"], language=plan["language"],
                               words=tuple(CanonicalWord(**w) for w in plan["words"]),
                               provenance=SpeechProvenance(**provenance))


def load_speech_plan(key: str):
    """The cached plan for ``key``, or None (miss, caching off, or an unreadable entry)."""
    folder = cache_directory("speech_plans")
    path = folder / f"{key}.json" if folder else None
    if path is None or not path.is_file():
        return None
    try:
        plan = _plan_from_json(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        try:
            path.unlink(missing_ok=True)  # Unreadable entries are rebuilt, never trusted.
        except OSError:
            pass  # Held open by another worker (Windows); it stays a miss here.
        return None
    try:
        os.utime(path)  # Recently used entries survive pruning.
    except OSError:
        pass
    return plan


def save_speech_plan(key: str, plan) -> Path | None:
    """Write ``plan`` atomically, unless caching is off or the run used a fallback model.

    A write problem (full disk, permissions) is logged and returns None: the
    render already has its words, only the cache entry is lost.
    """
    folder = cache_directory("speech_plans")
    provenance = plan.provenance
    # The primary decode is the requested model's; recovery windows may add a
    # second decoder, which is part of the normal run.
    if folder is None or (provenance.primary_model, provenance.primary_device) != (
            provenance.requested_model, provenance.requested_device):
        return None
    path = folder / f"{key}.json"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=folder, prefix=".", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(_plan_to_json(plan), stream)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        prune_cache_folder(folder, cache_limit_bytes("MAGIC_HOUR_SPEECH_CACHE_MB", SPEECH_CACHE_LIMIT_MB), keep=key)
    except (OSError, ValueError) as exc:  # ValueError: a malformed MAGIC_HOUR_SPEECH_CACHE_MB.
        import logging
        logging.getLogger(__name__).warning("Speech cache not stored (%s); the next render transcribes again.", exc)
        return None
    return path
