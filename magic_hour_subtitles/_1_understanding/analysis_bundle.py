"""Minimal immutable Layer 1 evidence bundle and production builder."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisManifest
from magic_hour_subtitles._1_understanding.occupancy.track import EMPTY_TRACK, OccupancyTrack
from magic_hour_subtitles._1_understanding.occupancy.registry import OccupancyDetectorRegistry, build_default_registry
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from magic_hour_subtitles.core.models import FrameAnalysis, VideoInfo, VisionConfig


ANALYSIS_BUNDLE_SCHEMA_VERSION = "analysis-bundle.v1"


@dataclass(frozen=True)
class AnalysisBundle:
    """Layer 1 evidence only; execution metadata deliberately lives elsewhere."""

    schema_version: str
    frame_manifest: AnalysisManifest
    frame_analysis: tuple[FrameAnalysis, ...]
    occupancy_track: OccupancyTrack
    occupancy_detectors: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_analysis", tuple(self.frame_analysis))
        object.__setattr__(
            self,
            "occupancy_detectors",
            tuple(sorted(self.occupancy_detectors)),
        )


@dataclass(frozen=True)
class AnalysisBuildResult:
    """Runtime observations associated with building an AnalysisBundle."""

    bundle: AnalysisBundle
    cache_diagnostics: dict[str, Any]
    vision_analysis_seconds: float
    occupancy_detection_seconds: float
    device: str
    occupancy_error: str | None = None
    occupancy_failures: tuple[tuple[str, str], ...] = ()


def build_analysis_bundle(
    video_path: str | Path,
    video_info: VideoInfo,
    config: VisionConfig,
    *,
    analyzer: VisionAnalyzer | None = None,
    registry: OccupancyDetectorRegistry | None = None,
) -> AnalysisBuildResult:
    """Build existing Layer 1 evidence with one vision analysis/replay pass."""

    analyzer = analyzer or VisionAnalyzer(config)
    frames = tuple(analyzer.analyze(video_path, video_info))
    manifest = analyzer.analysis_manifest
    if manifest is None:
        raise RuntimeError("VisionAnalyzer did not expose its analysis manifest")

    occupancy_started = time.perf_counter()
    occupancy_track = EMPTY_TRACK
    occupancy_detectors: tuple[tuple[str, str], ...] = ()
    occupancy_error = None
    failures: list[tuple[str, str]] = []
    try:
        if registry is None:
            registry = build_default_registry()
        occupancy_track = registry.run_all(
            frames, video_info, on_error=lambda detector_id, error: failures.append((detector_id, error)),
        )
        failed_ids = {detector_id for detector_id, _error in failures}
        occupancy_detectors = tuple(
            identity for identity in registry.detector_identities() if identity[0] not in failed_ids
        )
        if failures:
            occupancy_error = "; ".join(f"{detector_id}: {error}" for detector_id, error in sorted(failures))
    except Exception as exc:
        occupancy_track = EMPTY_TRACK
        occupancy_detectors = ()
        occupancy_error = f"{type(exc).__name__}: {exc}"
    occupancy_seconds = time.perf_counter() - occupancy_started

    bundle = AnalysisBundle(
        schema_version=ANALYSIS_BUNDLE_SCHEMA_VERSION,
        frame_manifest=manifest,
        frame_analysis=frames,
        occupancy_track=occupancy_track,
        occupancy_detectors=occupancy_detectors,
    )
    return AnalysisBuildResult(
        bundle=bundle,
        cache_diagnostics=dict(analyzer.analysis_cache_diagnostics),
        vision_analysis_seconds=float(analyzer.elapsed_seconds),
        occupancy_detection_seconds=occupancy_seconds,
        device=analyzer.device,
        occupancy_error=occupancy_error,
        occupancy_failures=tuple(sorted(failures)),
    )
