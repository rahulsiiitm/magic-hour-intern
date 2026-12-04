"""Persistent, content-addressed replay for Layer 1 frame analysis."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from magic_hour_subtitles._0_media.identity import media_sha256 as _sha256_file
from typing import Any, Sequence

import numpy as np

from magic_hour_subtitles.core.models import FrameAnalysis, VideoInfo, VisionConfig, resolve_bundled_reference
from magic_hour_subtitles._1_understanding.occupancy.detectors.source_text import (
    DETECTOR_VERSION as SOURCE_TEXT_VERSION,
)


MANIFEST_SCHEMA_VERSION = "analysis-manifest.v1"
CACHE_FORMAT_VERSION = "frame-analysis-npz.v3"
VISION_ANALYZER_VERSION = "vision-analyzer.v5"
DEFAULT_CACHE_DIR = Path(".cache/vision_analyses")
# A sampled analysis of a minute of video is tens of megabytes.
VISION_CACHE_LIMIT_MB = 4096
_CACHE_ARTIFACT_PATTERN = re.compile(r"[0-9a-f]{64}\.(?:npz|json)")
_CACHE_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")

_MAP_FIELDS = (
    "person_map",
    "clutter_map",
    "motion_map",
    "foreground_map",
    "face_map",
    "product_map",
    "gray_map",
)
_ANALYSIS_CONFIG_FIELDS = (
    "model_name",
    "analysis_fps",
    "long_side",
    "map_long_side",
    "confidence",
    "person_dilation",
    "scene_cut_threshold",
    "foreground_class_ids",
    "foreground_min_area_ratio",
    "product_class_ids",
    "face_detection",
    "face_confidence",
    "face_margin_x",
    "face_margin_y",
)



def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _opencv_version() -> str:
    # The import name is stable across opencv-python/-headless/-contrib wheels;
    # the distribution name is not, so metadata lookup can miss the installed one.
    try:
        import cv2
    except ImportError:
        return "unavailable"
    return cv2.__version__


def _model_identity(reference: str) -> str:
    path = Path(resolve_bundled_reference(reference))
    if path.is_file():
        return f"sha256:{_sha256_file(path)}"
    return f"reference:{reference}"


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, float):
        return float(format(value, ".12g"))
    return value


@dataclass(frozen=True)
class AnalysisManifest:
    """Immutable identity for replay-compatible ``FrameAnalysis`` evidence."""

    schema_version: str
    cache_format_version: str
    source_video_identity: str
    source_size: int
    video_width: int
    video_height: int
    duration: float
    source_fps: float
    analysis_config: tuple[tuple[str, Any], ...]
    detector_versions: tuple[tuple[str, str], ...]
    model_identities: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return _canonical(asdict(self))

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )

    @property
    def key(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def build_analysis_manifest(
    video_path: str | Path,
    video_info: VideoInfo,
    config: VisionConfig,
) -> AnalysisManifest:
    """Build the deterministic identity for analysis-relevant inputs only.

    The source is fully SHA-256 hashed. For normal clip sizes this small I/O cost
    is negligible beside model inference and avoids accepting stale evidence after
    an in-place media edit. Styling, typography, placement hysteresis, and device
    selection are intentionally excluded.
    """

    source = Path(video_path)
    stat = source.stat()
    analysis_config = tuple(
        (name, getattr(config, name)) for name in _ANALYSIS_CONFIG_FIELDS
    )
    detector_versions = (
        ("vision_analyzer", VISION_ANALYZER_VERSION),
        # Text blocks are read while sampling and replayed from the cache.
        ("source_text_blocks", SOURCE_TEXT_VERSION),
        ("numpy", np.__version__),
        ("opencv", _opencv_version()),
        ("torch", _package_version("torch")),
        ("ultralytics", _package_version("ultralytics")),
    )
    model_identities = (
        ("segmentation", _model_identity(config.model_name)),
        (
            "face_detection",
            _model_identity(config.face_model_path)
            if config.face_detection
            else "disabled",
        ),
    )
    return AnalysisManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        cache_format_version=CACHE_FORMAT_VERSION,
        source_video_identity=f"sha256:{_sha256_file(source)}",
        source_size=stat.st_size,
        video_width=video_info.width,
        video_height=video_info.height,
        duration=video_info.duration,
        source_fps=video_info.fps,
        analysis_config=analysis_config,
        detector_versions=detector_versions,
        model_identities=model_identities,
    )


@dataclass(frozen=True)
class CacheLoadResult:
    frames: tuple[FrameAnalysis, ...] | None
    key: str
    path: Path
    load_seconds: float
    invalidation_reason: str | None
    producer_device: str = "cache"

    @property
    def hit(self) -> bool:
        return self.frames is not None


@dataclass(frozen=True)
class CacheWriteResult:
    path: Path
    write_seconds: float
    error: str | None = None


class _ManifestMismatch(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class AnalysisCache:
    """Safe local NPZ store for complete ``FrameAnalysis`` replay.

    The folder is ``root`` when given (``VisionConfig.cache_dir``, CLI
    ``--vision-cache-dir``), else ``MAGIC_HOUR_VISION_CACHE_DIR``, else
    ``vision_analyses`` in the shared cache folder (``cache_directory``:
    ``MAGIC_HOUR_CACHE_DIR``, default ``.cache``). Without an explicit root,
    ``MAGIC_HOUR_CACHE=off`` disables it: every load is a miss and nothing is
    written. After each write the folder is pruned, least recently used first,
    to ``VISION_CACHE_LIMIT_MB`` (``MAGIC_HOUR_VISION_CACHE_MB``).
    """

    def __init__(self, root: str | Path | None = None) -> None:
        from magic_hour_subtitles.core.models import cache_directory
        shared = cache_directory("vision_analyses")
        configured = root if root is not None else os.environ.get("MAGIC_HOUR_VISION_CACHE_DIR")
        self.root = Path(configured) if configured else (shared or DEFAULT_CACHE_DIR)
        self.enabled = root is not None or shared is not None

    def data_path(self, key: str) -> Path:
        return self.root / f"{key}.npz"

    def manifest_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def clear(self, key: str | None = None) -> int:
        """Deliberately remove persistent artifacts owned by this cache.

        Passing a key purges only that analysis entry. Omitting it purges all
        content-addressed NPZ/manifest pairs while preserving unrelated files
        and the cache directory itself. A missing cache is a harmless no-op.
        """

        if key is not None:
            if _CACHE_KEY_PATTERN.fullmatch(key) is None:
                raise ValueError("analysis cache key must be a 64-character hex digest")
            paths = (self.data_path(key), self.manifest_path(key))
        else:
            if not self.root.is_dir():
                return 0
            paths = tuple(
                path
                for path in self.root.iterdir()
                if path.is_file() and _CACHE_ARTIFACT_PATTERN.fullmatch(path.name)
            )

        removed = 0
        for path in paths:
            try:
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
        return removed

    def load(self, manifest: AnalysisManifest) -> CacheLoadResult:
        started = time.perf_counter()
        path = self.data_path(manifest.key)
        if not self.enabled:
            return CacheLoadResult(None, manifest.key, path, 0.0, "cache_disabled")
        if not path.is_file():
            return CacheLoadResult(
                None, manifest.key, path, time.perf_counter() - started, "not_found"
            )

        try:
            with np.load(path, allow_pickle=False) as payload:
                metadata = json.loads(str(payload["metadata"].item()))
                stored_manifest = metadata.get("manifest", {})
                reason = self._manifest_mismatch_reason(
                    stored_manifest, manifest.to_dict()
                )
                if reason is not None:
                    raise _ManifestMismatch(reason)

                rows = metadata.get("frames")
                if not isinstance(rows, list):
                    raise ValueError("frame metadata is missing")
                if metadata.get("frame_count") != len(rows):
                    raise ValueError("frame count does not match metadata")
                if any("chroma" not in r for r in rows):
                    raise _ManifestMismatch("missing_chromatic_evidence")

                frames = tuple(
                    self._decode_frame(index, row, payload)
                    for index, row in enumerate(rows)
                )
                for touched in (path, self.manifest_path(manifest.key)):
                    try:
                        os.utime(touched)  # Recently used entries survive pruning.
                    except OSError:
                        pass
                return CacheLoadResult(
                    frames,
                    manifest.key,
                    path,
                    time.perf_counter() - started,
                    None,
                    str(metadata.get("producer_device", "cache")),
                )
        except _ManifestMismatch as exc:
            self._discard(manifest.key)
            return CacheLoadResult(
                None,
                manifest.key,
                path,
                time.perf_counter() - started,
                exc.reason,
            )
        except Exception:
            self._discard(manifest.key)
            return CacheLoadResult(
                None,
                manifest.key,
                path,
                time.perf_counter() - started,
                "corrupt_cache",
            )

    def write(
        self,
        manifest: AnalysisManifest,
        frames: Sequence[FrameAnalysis],
        *,
        producer_device: str,
    ) -> CacheWriteResult:
        started = time.perf_counter()
        path = self.data_path(manifest.key)
        if not self.enabled:
            return CacheWriteResult(path, 0.0)  # Off by choice, not a failure (load reports "cache_disabled").
        temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temp_manifest = self.manifest_path(manifest.key).with_name(
            f".{manifest.key}.{uuid.uuid4().hex}.json.tmp"
        )
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            arrays: dict[str, np.ndarray] = {}
            rows: list[dict[str, Any]] = []
            for index, frame in enumerate(frames):
                row = {
                    "timestamp": frame.timestamp,
                    "frame_index": frame.frame_index,
                    "map_width": frame.map_width,
                    "map_height": frame.map_height,
                    "foreground_type": frame.foreground_type,
                    "person_confidence": frame.person_confidence,
                    "scene_cut": frame.scene_cut,
                    "face_boxes": frame.face_boxes,
                    "face_directions": [asdict(d) for d in frame.face_directions],
                    "product_boxes": frame.product_boxes,
                    "chroma": asdict(frame.chroma) if getattr(frame, "chroma", None) is not None else None,
                    "text_blocks": None if frame.text_blocks is None else list(frame.text_blocks),
                    "lit_box": frame.lit_box,
                }
                # Rows keep full float precision: JSON floats round-trip exactly,
                # so a cache hit replays bit-identical evidence. Only manifest
                # identity is rounded, to keep cache keys stable.
                rows.append(row)
                for field in _MAP_FIELDS:
                    value = getattr(frame, field)
                    if value is not None:
                        arrays[f"frame_{index}_{field}"] = np.asarray(value)

            metadata = {
                "manifest": manifest.to_dict(),
                "frame_count": len(rows),
                "producer_device": producer_device,
                "frames": rows,
            }
            arrays["metadata"] = np.asarray(
                json.dumps(metadata, sort_keys=True, separators=(",", ":"))
            )
            with temp_path.open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            os.replace(temp_path, path)

            temp_manifest.write_text(
                json.dumps(manifest.to_dict(), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(temp_manifest, self.manifest_path(manifest.key))
            from magic_hour_subtitles.core.models import cache_limit_bytes, prune_cache_folder
            prune_cache_folder(self.root, cache_limit_bytes("MAGIC_HOUR_VISION_CACHE_MB", VISION_CACHE_LIMIT_MB),
                               keep=manifest.key)
            return CacheWriteResult(path, time.perf_counter() - started)
        except Exception as exc:
            for temporary in (temp_path, temp_manifest):
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            return CacheWriteResult(
                path,
                time.perf_counter() - started,
                f"{type(exc).__name__}: {exc}",
            )

    def _decode_frame(
        self,
        index: int,
        row: dict[str, Any],
        payload: Any,
    ) -> FrameAnalysis:
        values = dict(row)
        values["face_boxes"] = tuple(tuple(box) for box in values["face_boxes"])
        from magic_hour_subtitles.core.models import FaceDirectionEvidence
        values["face_directions"] = tuple(FaceDirectionEvidence(
            tuple(d["box"]), d["facing"], float(d["confidence"]))
            for d in values.get("face_directions", ()))
        values["product_boxes"] = tuple(
            tuple(box) for box in values["product_boxes"]
        )
        blocks = values.get("text_blocks")
        values["text_blocks"] = None if blocks is None else tuple(
            dict(block, rect=tuple(block["rect"])) for block in blocks)
        box = values.get("lit_box")
        values["lit_box"] = None if box is None else tuple(box)
        chroma_raw = values.pop("chroma", None)
        if chroma_raw is not None and isinstance(chroma_raw, dict):
            from magic_hour_subtitles.core.models import FrameChromaticEvidence
            values["chroma"] = FrameChromaticEvidence(
                mean_lightness=float(chroma_raw.get("mean_lightness", 50.0)),
                mean_saturation=float(chroma_raw.get("mean_saturation", 0.0)),
                warm_cool_score=float(chroma_raw.get("warm_cool_score", 0.0)),
                colorfulness=float(chroma_raw.get("colorfulness", 0.0)),
                dominant_colors=tuple(chroma_raw.get("dominant_colors", ())),
            )
        else:
            values["chroma"] = None

        for field in _MAP_FIELDS:
            key = f"frame_{index}_{field}"
            values[field] = np.array(payload[key], copy=True) if key in payload else None
            if values[field] is not None and values[field].shape != (
                values["map_height"],
                values["map_width"],
            ):
                raise ValueError(f"invalid {field} shape")
        for required in ("person_map", "clutter_map", "motion_map"):
            if values[required] is None:
                raise ValueError(f"required map missing: {required}")
        return FrameAnalysis(**values)

    @staticmethod
    def _manifest_mismatch_reason(
        stored: dict[str, Any], expected: dict[str, Any]
    ) -> str | None:
        if stored.get("schema_version") != expected.get("schema_version"):
            return "schema_version_mismatch"
        if stored.get("cache_format_version") != expected.get(
            "cache_format_version"
        ):
            return "cache_format_version_mismatch"
        if stored != expected:
            return "manifest_mismatch"
        return None

    def _discard(self, key: str) -> None:
        try:
            self.clear(key)
        except OSError:
            pass
