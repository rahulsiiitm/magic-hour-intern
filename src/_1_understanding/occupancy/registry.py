"""OccupancyDetector protocol and OccupancyDetectorRegistry.

No detector logic lives here — only the contract and wiring. Detectors
receive already-sampled frame analyses from VisionAnalyzer (no second video
decode) and return time-bounded OccupancyRegion objects.
"""

from __future__ import annotations

import logging
from typing import Protocol, Sequence, runtime_checkable

from src.core.models import FrameAnalysis, VideoInfo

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
    ) -> OccupancyTrack:
        """Run all registered detectors and return a merged OccupancyTrack.

        Detector exceptions are caught and logged; a failing detector produces
        no regions for that run (fail-safe: no false exclusions). Regions from
        all detectors are merged and sorted deterministically by
        (t_start, detector_id, rect) for stable track ordering.
        """
        all_regions: list[OccupancyRegion] = []
        for detector in self._detectors.values():
            try:
                regions = detector.detect(frames, video_info)
                all_regions.extend(regions)
            except Exception:
                _log.warning(
                    "OccupancyDetector %r raised during detect(); "
                    "no regions produced for this run.",
                    detector.id,
                    exc_info=True,
                )
        # Deterministic sort: (t_start, detector_id, rect)
        all_regions.sort(key=lambda r: (r.t_start, r.detector_id, r.rect))
        return OccupancyTrack(
            schema_version=SCHEMA_VERSION,
            regions=tuple(all_regions),
        )


def build_default_registry() -> OccupancyDetectorRegistry:
    """Build the default production registry with all built-in detectors."""
    from .detectors.transient_card import TransientCardDetector
    from .detectors.persistent_overlay import PersistentOverlayDetector

    registry = OccupancyDetectorRegistry()
    registry.register(TransientCardDetector())
    registry.register(PersistentOverlayDetector())
    return registry
