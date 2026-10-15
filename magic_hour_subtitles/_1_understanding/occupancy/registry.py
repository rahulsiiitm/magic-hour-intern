"""OccupancyDetector protocol and OccupancyDetectorRegistry.

No detector logic lives here — only the contract and wiring. Detectors
receive already-sampled frame analyses from VisionAnalyzer (no second video
decode) and return time-bounded OccupancyRegion objects.
"""

from __future__ import annotations

import logging
from typing import Callable, Protocol, Sequence, runtime_checkable

from magic_hour_subtitles.core.models import FrameAnalysis, VideoInfo

from .track import SCHEMA_VERSION, OccupancyRegion, OccupancyTrack

_log = logging.getLogger(__name__)


@runtime_checkable
class OccupancyDetector(Protocol):
    """Protocol for occupancy detectors.

    Attributes:
        id:      Unique, stable detector identifier (e.g. "transient_card.v1").
                 Used as the provenance string in OccupancyRegion.detector_id.
        version: Semantic version string for cache-key derivation.
    """

    id: str
    version: str

    def detect(
        self,
        frames: Sequence[FrameAnalysis],
        video_info: VideoInfo,
    ) -> Sequence[OccupancyRegion]:
        """Detect occupancy events from already-sampled frames.

        Detectors must not decode additional video or load additional models
        during detect(); they may only consume fields already present on
        FrameAnalysis (including gray_map, person_map, clutter_map, etc.).

        Returning an empty sequence is always valid (conservative).
        """
        ...


class OccupancyDetectorRegistry:
    """Registry of occupancy detectors, keyed by detector id.

    Usage::

        registry = OccupancyDetectorRegistry()
        registry.register(TransientCardDetector())
        registry.register(PersistentOverlayDetector())
        track = registry.run_all(frames, video_info)
    """

    def __init__(self) -> None:
        self._detectors: dict[str, OccupancyDetector] = {}

    def register(self, detector: OccupancyDetector) -> None:
        """Register a detector. Replaces any existing detector with the same id."""
        self._detectors[detector.id] = detector

    def get(self, detector_id: str) -> OccupancyDetector | None:
        return self._detectors.get(detector_id)

    def list_ids(self) -> list[str]:
        return sorted(self._detectors)

    def detector_identities(self) -> tuple[tuple[str, str], ...]:
        """Return stable detector provenance ordered by detector id."""
        return tuple(
            (detector_id, self._detectors[detector_id].version)
            for detector_id in sorted(self._detectors)
        )

    def run_all(
        self,
        frames: Sequence[FrameAnalysis],
        video_info: VideoInfo,
        *,
        on_error: Callable[[str, str], None] | None = None,
    ) -> OccupancyTrack:
        """Run all registered detectors and return a merged OccupancyTrack.

        Detector exceptions are caught and logged; a failing detector produces
        no regions for that run (fail-safe: no false exclusions). When supplied,
        on_error receives the failed detector ID and exception description.
        Regions from
        all detectors are merged and sorted deterministically by
        (t_start, detector_id, rect) for stable track ordering.
        """
        all_regions: list[OccupancyRegion] = []
        for detector in self._detectors.values():
            try:
                regions = detector.detect(frames, video_info)
                all_regions.extend(regions)
            except Exception as exc:
                _log.warning(
                    "OccupancyDetector %r raised during detect(); "
                    "no regions produced for this run.",
                    detector.id,
                    exc_info=True,
                )
                if on_error is not None:
                    on_error(detector.id, f"{type(exc).__name__}: {exc}")
        all_regions = _deduplicate_source_text_regions(all_regions)
        # Deterministic sort: (t_start, detector_id, rect)
        all_regions.sort(key=lambda r: (r.t_start, r.detector_id, r.rect))
        return OccupancyTrack(
            schema_version=SCHEMA_VERSION,
            regions=tuple(all_regions),
        )


def _deduplicate_source_text_regions(
    regions: list[OccupancyRegion],
) -> list[OccupancyRegion]:
    """Drop only near-identical source-text evidence already protected elsewhere."""
    retained: list[OccupancyRegion] = []
    for region in regions:
        if region.kind != "source_text":
            retained.append(region)
            continue
        duplicate = any(
            other.kind != "source_text"
            and other.t_start <= region.t_end
            and other.t_end >= region.t_start
            and other.cls >= region.cls
            and other.confidence >= region.confidence - 0.10
            and _rect_iou(other.rect, region.rect) >= 0.70
            for other in regions
        )
        if not duplicate:
            retained.append(region)
    return retained


def _rect_iou(rect_a: tuple[float, ...], rect_b: tuple[float, ...]) -> float:
    ix0, iy0 = max(rect_a[0], rect_b[0]), max(rect_a[1], rect_b[1])
    ix1, iy1 = min(rect_a[2], rect_b[2]), min(rect_a[3], rect_b[3])
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (rect_a[2] - rect_a[0]) * (rect_a[3] - rect_a[1])
    area_b = (rect_b[2] - rect_b[0]) * (rect_b[3] - rect_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def build_default_registry() -> OccupancyDetectorRegistry:
    """Build the default production registry with validated detectors."""
    from .detectors.transient_card import TransientCardDetector
    from .detectors.persistent_overlay import PersistentOverlayDetector
    from .detectors.source_text import SourceTextRegionDetector

    registry = OccupancyDetectorRegistry()
    registry.register(TransientCardDetector())
    registry.register(PersistentOverlayDetector())
    registry.register(SourceTextRegionDetector())
    return registry
