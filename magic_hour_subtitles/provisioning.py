"""Model weights a render worker needs: the manifest, a readiness check and ``provision``.

Each weight lives where its loader already looks for it:

- Hugging Face repositories loaded by repository id (Whisper, wav2vec2, CLIP,
  MiniLM) live in the Hugging Face cache (``HF_HOME``).
- Single weight files and BiRefNet's model folder live in the models folder:
  ``MAGIC_HOUR_MODELS_DIR`` when set, else ``assets/models`` in the checkout
  (``models_dir``; ``resolve_bundled_reference`` reads it first).

Every entry is pinned to a commit, and single files to a sha256, so two
workers provisioned months apart run the same weights. ``check()`` reports
what a worker can render without fetching anything. A missing CLIP or
WeSpeaker model (character colours) or BiRefNet (Ezra's focus placement) does
not stop a render: it falls back with only a log warning, so the check names
those templates as degraded.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ._1_understanding.person_matte import BIREFNET_DIR, MODEL_NAME, SAM2_CHECKPOINT
from ._2_speech.alignment import ALIGNMENT_MODEL, ALIGNMENT_REVISION
from ._2_speech.speaker_voices import VOICE_MODEL
from ._3_creative.palette.character_colors import CLIP_MODEL

CHECK_SCHEMA = "worker-check.v1"


@dataclass(frozen=True)
class ModelWeights:
    id: str
    purpose: str
    license: str
    repo: str  # Hugging Face repository, or "" for url
    revision: str  # Pinned commit.
    in_hf_cache: bool  # Else stored in models_dir() under ``name``.
    name: str = ""
    filename: str = ""  # Single file of ``repo`` (else the whole repository).
    url: str = ""  # Direct download instead of ``repo``.
    sha256: str = ""  # Of the stored file; for ``fp16`` of its tensors (_tensor_sha256).
    fp16: bool = False  # Stored as a half-precision copy of the published float32 weights.
    loader_reads_main: bool = True  # The loader asks the cache for "main", not the commit.
    files: tuple[str, ...] = ()  # Hugging Face cache entries: the files the loader reads.


MODELS = (
    ModelWeights("whisper-large-v3-turbo", "speech recognition", "MIT",
                 "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf", True,
                 files=("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json")),
    ModelWeights("wav2vec2-base-960h", "word timing alignment", "Apache-2.0",
                 ALIGNMENT_MODEL, ALIGNMENT_REVISION, True, loader_reads_main=False,
                 files=("config.json", "model.safetensors", "preprocessor_config.json", "special_tokens_map.json",
                        "tokenizer_config.json", "vocab.json")),
    ModelWeights("all-MiniLM-L6-v2", "content classification", "Apache-2.0",
                 "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", True,
                 files=("1_Pooling/config.json", "config.json", "config_sentence_transformers.json", "data_config.json",
                        "model.safetensors", "modules.json", "sentence_bert_config.json", "special_tokens_map.json",
                        "tokenizer.json", "tokenizer_config.json", "vocab.txt")),
    ModelWeights("yolo11n-seg", "people and faces in sampled frames", "AGPL-3.0",
                 "", "v8.3.0", False, name=MODEL_NAME,
                 url="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt",
                 sha256="55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"),
    ModelWeights("clip-vit-base-patch32", "character colours: who is on screen", "MIT",
                 CLIP_MODEL, "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", True,
                 files=("config.json", "merges.txt", "preprocessor_config.json", "pytorch_model.bin",
                        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")),
    ModelWeights("wespeaker-resnet34", "character colours: who is speaking", "CC-BY-4.0",
                 "Wespeaker/wespeaker-voxceleb-resnet34-LM", "f0c48c298fd835726c27956a5d617bad7115627e", False,
                 name=VOICE_MODEL.removeprefix("assets/models/"), filename=Path(VOICE_MODEL).name,
                 sha256="7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"),
    ModelWeights("birefnet-matting", "subject and person edges", "MIT",
                 "ZhengPeng7/BiRefNet-matting", "eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9", False, name=BIREFNET_DIR),
    # Meta's own download host serves an expired certificate (2026-11-12);
    # facebook's Hugging Face copy holds the same values in float32.
    ModelWeights("sam2.1-hiera-tiny", "person matte tracking", "Apache-2.0",
                 "facebook/sam2.1-hiera-tiny", "de431c4043854a71d8101e17995dfe596bf101a5", False,
                 name=SAM2_CHECKPOINT, filename="sam2.1_hiera_tiny.pt", fp16=True,
                 sha256="e01671902a0e2c5c71efeff6d3405783b576ceb7418689c34008dcb20823fd1c"),
)
_BY_ID = {m.id: m for m in MODELS}
EVERY_RENDER = ("whisper-large-v3-turbo", "wav2vec2-base-960h", "all-MiniLM-L6-v2", "yolo11n-seg")
# Python packages the optional features import, by model.
_PACKAGES = {"wespeaker-resnet34": ("onnxruntime",), "birefnet-matting": ("timm", "einops", "kornia"),
             "sam2.1-hiera-tiny": ("sam2",)}


def models_dir() -> Path:
    """Where single weight files and model folders live on this worker."""
    from .core.models import _REPOSITORY_ROOT
    configured = os.environ.get("MAGIC_HOUR_MODELS_DIR")
    return Path(configured) if configured else _REPOSITORY_ROOT / "assets" / "models"


def needs_person_matte(spec) -> bool:
    """Whether ``spec`` draws text behind the speaker (the full-resolution matte)."""
    card = spec.background_card
    return card is not None and card.behind


def template_models(spec) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(models the template cannot render without, models whose absence degrades it)."""
    required = list(EVERY_RENDER)
    if needs_person_matte(spec):
        required += ["birefnet-matting"] + (["sam2.1-hiera-tiny"] if spec.background_card.matte_backend == "sam2"
                                            else [])
    degrading = ["clip-vit-base-patch32", "wespeaker-resnet34"] if spec.character_colors else []
    if spec.focus_placement and "birefnet-matting" not in required:
        degrading.append("birefnet-matting")  # Focus placement falls back to faces only.
    return tuple(required), tuple(degrading)


def _tensor_sha256(path: Path) -> str:
    import torch
    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    digest = hashlib.sha256()
    for key in sorted(weights):
        digest.update(key.encode())
        digest.update(str(weights[key].dtype).encode())
        digest.update(weights[key].contiguous().numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _cached_snapshot(model: ModelWeights) -> Path | None:
    from huggingface_hub import snapshot_download
    try:
        path = Path(snapshot_download(model.repo, revision="main" if model.loader_reads_main else model.revision,
                                      local_files_only=True))
    except Exception:  # Not cached (the hub raises several error types).
        return None
    complete = all((path / name).is_file() for name in model.files)
    return path if path.name == model.revision and complete else None


def model_status(model: ModelWeights, *, verify: bool = False) -> dict:
    """Presence (and with ``verify`` the checksum) of one model on this worker."""
    if model.in_hf_cache:
        snapshot = _cached_snapshot(model)
        return {"id": model.id, "present": snapshot is not None, "where": str(snapshot) if snapshot else None}
    path = models_dir() / model.name
    present = path.is_dir() and any(path.iterdir()) if not (model.filename or model.url) else path.is_file()
    status = {"id": model.id, "present": present, "where": str(path)}
    if verify and present and model.sha256:
        actual = _tensor_sha256(path) if model.fp16 else _file_sha256(path)
        status["verified"] = actual == model.sha256
    return status


def _download(model: ModelWeights, target: Path, scratch: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    if model.in_hf_cache:
        # One worker: huggingface_hub's parallel threads can race its Windows
        # symlink probe and fail with WinError 1314.
        snapshot_download(model.repo, revision="main" if model.loader_reads_main else model.revision,
                          allow_patterns=list(model.files), max_workers=1)
        if _cached_snapshot(model) is None:
            raise RuntimeError(f"{model.repo} 'main' is no longer commit {model.revision}; "
                               "review the new weights before updating MODELS.")
        return
    if target.is_dir():
        target.rmdir()  # An empty leftover; a filled folder counts as present.
    if not (model.filename or model.url):
        snapshot_download(model.repo, revision=model.revision, local_dir=scratch / "folder")
        shutil.rmtree(scratch / "folder" / ".cache", ignore_errors=True)
        shutil.move(str(scratch / "folder"), str(target))
        return
    if model.url:
        import requests
        fetched = scratch / target.name
        with requests.get(model.url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(fetched, "wb") as stream:
                for block in response.iter_content(1 << 22):
                    stream.write(block)
    else:
        fetched = Path(hf_hub_download(model.repo, model.filename, revision=model.revision, local_dir=scratch))
    if model.fp16:
        import torch
        weights = torch.load(fetched, map_location="cpu", weights_only=True)["model"]
        fetched = scratch / "fp16.pt"
        torch.save({"model": {k: v.half() for k, v in weights.items()}}, fetched)
    actual = _tensor_sha256(fetched) if model.fp16 else _file_sha256(fetched)
    if actual != model.sha256:
        raise RuntimeError(f"{model.id}: downloaded weights have sha256 {actual}, expected {model.sha256}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(fetched), str(target))


def provision(model_ids=None, *, log=print) -> list[dict]:
    """Download the missing models (all of them by default); return their status."""
    chosen = [_BY_ID[i] for i in model_ids] if model_ids else list(MODELS)
    models_dir().mkdir(parents=True, exist_ok=True)
    results = []
    for model in chosen:
        if model_status(model)["present"]:
            log(f"{model.id}: present")
        else:
            log(f"{model.id}: downloading {model.url or model.repo}")
            # Scratch on the destination volume, so the final move is a rename.
            scratch_root = models_dir() if not model.in_hf_cache else None
            with tempfile.TemporaryDirectory(prefix=".provision-", dir=scratch_root) as scratch:
                _download(model, models_dir() / model.name, Path(scratch))
        results.append(model_status(model, verify=True))
    return results


def check() -> dict:
    """worker-check.v1: what this worker can render, without downloading anything."""
    import platform
    import sys
    from . import __version__
    from ._0_media.ffmpeg import get_ffmpeg_version
    from ._3_creative.style.template_registry import (
        DRAFT_TEMPLATE_IDS, FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG, _require_template_fonts)
    models = {m.id: model_status(m) for m in MODELS}
    packages = {name: importlib.util.find_spec(name) is not None
                for names in _PACKAGES.values() for name in names}

    def usable(model_id):
        return models[model_id]["present"] and all(packages[p] for p in _PACKAGES.get(model_id, ()))
    templates = []
    for template_id in (*FINAL_TEMPLATE_IDS, *DRAFT_TEMPLATE_IDS):
        spec = TEMPLATE_CATALOG[template_id]
        required, degrading = template_models(spec)
        problems = [f"model {m}" for m in required if not models[m]["present"]]
        problems += [f"package {p}" for m in required for p in _PACKAGES.get(m, ()) if not packages[p]]
        try:
            _require_template_fonts(spec)
        except FileNotFoundError as exc:
            problems.append(f"font: {exc}")
        degraded = [m for m in degrading if not usable(m)]
        templates.append({"id": template_id, "final": template_id in FINAL_TEMPLATE_IDS,
                          "status": "unavailable" if problems else "degraded" if degraded else "ready",
                          "problems": problems, "degraded_without": degraded})
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            gpu = {"name": properties.name, "memory_gb": round(properties.total_memory / 2 ** 30, 1),
                   "torch_cuda": torch.version.cuda}
    except (ImportError, AssertionError, RuntimeError):
        pass  # No usable GPU, e.g. hidden by CUDA_VISIBLE_DEVICES: report none.
    try:
        ffmpeg = get_ffmpeg_version()
    except Exception as exc:  # Reported, not raised: the check describes a broken worker too.
        ffmpeg = f"unavailable: {exc}"
    return {
        "schema": CHECK_SCHEMA, "engine_version": __version__,
        "ready": all(t["status"] == "ready" for t in templates if t["final"]),
        "python": platform.python_version(), "platform": sys.platform, "gpu": gpu, "ffmpeg": ffmpeg,
        "models_dir": str(models_dir()), "hf_home": os.environ.get("HF_HOME"),
        "models": [{**models[m.id], "purpose": m.purpose, "license": m.license} for m in MODELS],
        "packages": packages, "templates": templates,
    }
