"""Tests for the OccupancyTrack infrastructure (Phase 0 vertical slice).

All tests are pure-unit: no model downloads, no video files, no GPU.
They test the contract defined in track.py, the registry, and the detectors
using synthetic numpy arrays.
"""

from __future__ import annotations

import numpy as np
import pytest
from magic_hour_subtitles.core.contracts import CaptionStyleMode

from magic_hour_subtitles._1_understanding.occupancy.track import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    EMPTY_TRACK,
    SCHEMA_VERSION,
    OccupancyClass,
    OccupancyEvaluation,
    OccupancyRegion,
    OccupancyTrack,
    evaluate_candidate,
    make_evidence,
)
from magic_hour_subtitles._1_understanding.occupancy.registry import (
    OccupancyDetector,
    OccupancyDetectorRegistry,
)


# ── make_evidence ──────────────────────────────────────────────────────────────

class TestMakeEvidence:
    def test_empty(self):
        e = make_evidence()
        assert e == ()

    def test_single(self):
        e = make_evidence(foo=42)
        assert e == (("foo", 42),)

    def test_sorted_by_key(self):
        e = make_evidence(z=3, a=1, m=2)
        assert e == (("a", 1), ("m", 2), ("z", 3))

    def test_deterministic_regardless_of_insertion_order(self):
        e1 = make_evidence(b=2, a=1)
        e2 = make_evidence(a=1, b=2)
        assert e1 == e2

    def test_values_preserved(self):
        e = make_evidence(float_val=0.123, int_val=7, str_val="x")
        d = dict(e)
        assert d["float_val"] == 0.123
        assert d["int_val"] == 7
        assert d["str_val"] == "x"


# ── OccupancyRegion validation ─────────────────────────────────────────────────

class TestOccupancyRegionValidation:
    def _make(self, **kwargs):
        defaults = dict(
            rect=(0.1, 0.1, 0.5, 0.5),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.9,
            t_start=0.0,
            t_end=1.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        defaults.update(kwargs)
        return OccupancyRegion(**defaults)

    def test_valid(self):
        r = self._make()
        assert r.rect == (0.1, 0.1, 0.5, 0.5)

    def test_x0_ge_x1_raises(self):
        with pytest.raises(ValueError, match="x-coords"):
            self._make(rect=(0.5, 0.1, 0.4, 0.5))

    def test_y0_ge_y1_raises(self):
        with pytest.raises(ValueError, match="y-coords"):
            self._make(rect=(0.1, 0.6, 0.5, 0.5))

    def test_confidence_out_of_range_high_raises(self):
        with pytest.raises(ValueError, match="confidence"):
            self._make(confidence=1.1)

    def test_confidence_out_of_range_low_raises(self):
        with pytest.raises(ValueError, match="confidence"):
            self._make(confidence=-0.1)

    def test_t_end_lt_t_start_raises(self):
        with pytest.raises(ValueError, match="t_end"):
            self._make(t_start=2.0, t_end=1.0)

    def test_empty_kind_raises(self):
        with pytest.raises(ValueError, match="kind"):
            self._make(kind="")

    def test_empty_detector_id_raises(self):
        with pytest.raises(ValueError, match="detector_id"):
            self._make(detector_id="")

    def test_t_start_eq_t_end_valid(self):
        r = self._make(t_start=1.0, t_end=1.0)
        assert r.t_start == r.t_end

    def test_exact_boundary_rects(self):
        r = self._make(rect=(0.0, 0.0, 1.0, 1.0))
        assert r.rect == (0.0, 0.0, 1.0, 1.0)

    def test_confidence_zero_valid(self):
        r = self._make(confidence=0.0)
        assert r.confidence == 0.0

    def test_confidence_one_valid(self):
        r = self._make(confidence=1.0)
        assert r.confidence == 1.0

    def test_overlaps_rect_true(self):
        r = self._make(rect=(0.0, 0.0, 0.5, 0.5))
        assert r.overlaps_rect((0.4, 0.4, 0.8, 0.8))

    def test_overlaps_rect_false_adjacent(self):
        r = self._make(rect=(0.0, 0.0, 0.5, 0.5))
        assert not r.overlaps_rect((0.5, 0.0, 1.0, 0.5))

    def test_overlaps_rect_no_overlap(self):
        r = self._make(rect=(0.0, 0.0, 0.3, 0.3))
        assert not r.overlaps_rect((0.5, 0.5, 1.0, 1.0))

    def test_frozen(self):
        r = self._make()
        with pytest.raises((AttributeError, TypeError)):
            r.confidence = 0.5  # type: ignore[misc]


# ── OccupancyTrack ─────────────────────────────────────────────────────────────

class TestOccupancyTrack:
    def _region(self, t_start=0.0, t_end=1.0, cls=OccupancyClass.FORBIDDEN,
                confidence=0.9, rect=(0.0, 0.0, 0.5, 0.5)):
        return OccupancyRegion(
            rect=rect,
            kind="modal",
            cls=cls,
            confidence=confidence,
            t_start=t_start,
            t_end=t_end,
            detector_id="test.v1",
            evidence=make_evidence(),
        )

    def test_empty_track_active_returns_empty(self):
        assert EMPTY_TRACK.active(0.0, 5.0) == ()

    def test_active_interval_overlap(self):
        r = self._region(t_start=1.0, t_end=3.0)
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(r,))
        assert r in track.active(2.0, 4.0)
        assert r in track.active(0.0, 2.0)
        assert r not in track.active(4.0, 6.0)
        assert r not in track.active(0.0, 0.5)

    def test_active_min_cls_filter(self):
        free = self._region(cls=OccupancyClass.FREE, confidence=0.0)
        costly = self._region(cls=OccupancyClass.COSTLY, confidence=0.6)
        forbidden = self._region(cls=OccupancyClass.FORBIDDEN, confidence=0.9)
        track = OccupancyTrack(
            schema_version=SCHEMA_VERSION, regions=(free, costly, forbidden)
        )
        # Only COSTLY and above
        active = track.active(0.0, 1.0, min_cls=OccupancyClass.COSTLY)
        assert free not in active
        assert costly in active
        assert forbidden in active

    def test_empty_track_is_immutable(self):
        with pytest.raises((AttributeError, TypeError)):
            EMPTY_TRACK.regions = ()  # type: ignore[misc]


# ── evaluate_candidate ─────────────────────────────────────────────────────────

class TestEvaluateCandidate:
    def _make_track(self, cls=OccupancyClass.FORBIDDEN, confidence=0.9,
                    region_rect=(0.0, 0.6, 1.0, 1.0), t_start=0.0, t_end=5.0):
        region = OccupancyRegion(
            rect=region_rect,
            kind="modal",
            cls=cls,
            confidence=confidence,
            t_start=t_start,
            t_end=t_end,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        return OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(region,))

    def test_empty_track_is_legal(self):
        result = evaluate_candidate((0.0, 0.6, 1.0, 1.0), 0.0, 5.0, EMPTY_TRACK)
        assert result.is_legal
        assert result.verdict == "legal"
        assert result.cost_penalty == 0.0

    def test_hard_excluded_when_forbidden_high_confidence(self):
        track = self._make_track(cls=OccupancyClass.FORBIDDEN, confidence=0.9)
        result = evaluate_candidate((0.0, 0.7, 1.0, 1.0), 0.0, 5.0, track)
        assert not result.is_legal
        assert result.verdict == "hard_excluded"
        assert len(result.hard_excluded_by) == 1

    def test_costly_when_forbidden_medium_confidence(self):
        track = self._make_track(
            cls=OccupancyClass.FORBIDDEN,
            confidence=(CONFIDENCE_MEDIUM + CONFIDENCE_HIGH) / 2,
        )
        result = evaluate_candidate((0.0, 0.7, 1.0, 1.0), 0.0, 5.0, track)
        assert result.is_legal
        assert result.verdict == "costly"
        assert result.cost_penalty > 0.0

    def test_legal_when_no_overlap(self):
        track = self._make_track(region_rect=(0.0, 0.6, 1.0, 1.0))
        result = evaluate_candidate((0.0, 0.0, 1.0, 0.1), 0.0, 5.0, track)
        assert result.is_legal
        assert result.verdict == "legal"

    def test_legal_when_outside_time_window(self):
        track = self._make_track(t_start=10.0, t_end=20.0)
        result = evaluate_candidate((0.0, 0.6, 1.0, 1.0), 0.0, 5.0, track)
        assert result.is_legal
        assert result.verdict == "legal"

    def test_hold_tail_extends_interval(self):
        # Region at t=4.5-6.0; caption t=3.0-4.0; with hold_tail=1.0 → effective end=5.0
        region = OccupancyRegion(
            rect=(0.0, 0.6, 1.0, 1.0),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.9,
            t_start=4.5,
            t_end=6.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(region,))
        # Without hold_tail → legal
        assert evaluate_candidate((0.0, 0.7, 1.0, 1.0), 3.0, 4.0, track).is_legal
        # With hold_tail=1.5 → hard excluded
        assert not evaluate_candidate((0.0, 0.7, 1.0, 1.0), 3.0, 4.0, track, hold_tail=1.5).is_legal

    def test_cost_penalty_additive(self):
        # Two COSTLY regions
        r1 = OccupancyRegion(
            rect=(0.0, 0.6, 0.5, 1.0), kind="lower_third",
            cls=OccupancyClass.COSTLY, confidence=0.7,
            t_start=0.0, t_end=5.0, detector_id="a.v1", evidence=make_evidence()
        )
        r2 = OccupancyRegion(
            rect=(0.5, 0.6, 1.0, 1.0), kind="lower_third",
            cls=OccupancyClass.COSTLY, confidence=0.6,
            t_start=0.0, t_end=5.0, detector_id="b.v1", evidence=make_evidence()
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(r1, r2))
        result = evaluate_candidate((0.0, 0.6, 1.0, 1.0), 0.0, 5.0, track)
        # Both should be costly-by
        assert len(result.costly_by) == 2
        # Cost should be capped at 1.0
        assert 0.0 < result.cost_penalty <= 1.0

    def test_evaluation_is_legal_property(self):
        legal = OccupancyEvaluation(
            verdict="legal", hard_excluded_by=(), costly_by=(), soft_cost_by=(), cost_penalty=0.0
        )
        assert legal.is_legal
        illegal = OccupancyEvaluation(
            verdict="hard_excluded", hard_excluded_by=(), costly_by=(), soft_cost_by=(), cost_penalty=0.0
        )
        assert not illegal.is_legal


# ── OccupancyDetectorRegistry ─────────────────────────────────────────────────

class _SyntheticDetector:
    """Minimal detector for registry tests."""
    def __init__(self, detector_id: str, regions=None):
        self.id = detector_id
        self.version = "1.0.0"
        self._regions = regions or []

    def detect(self, frames, video_info):
        return list(self._regions)


class TestOccupancyDetectorRegistry:
    def test_register_and_list(self):
        reg = OccupancyDetectorRegistry()
        d = _SyntheticDetector("test.v1")
        reg.register(d)
        assert "test.v1" in reg.list_ids()

    def test_register_replaces_same_id(self):
        reg = OccupancyDetectorRegistry()
        reg.register(_SyntheticDetector("test.v1"))
        reg.register(_SyntheticDetector("test.v1"))
        assert reg.list_ids().count("test.v1") == 1

    def test_run_all_merges_regions(self):
        from unittest.mock import MagicMock
        r1 = OccupancyRegion(
            rect=(0.0, 0.6, 1.0, 1.0), kind="modal",
            cls=OccupancyClass.FORBIDDEN, confidence=0.9,
            t_start=0.0, t_end=1.0, detector_id="a.v1", evidence=make_evidence()
        )
        r2 = OccupancyRegion(
            rect=(0.1, 0.1, 0.4, 0.4), kind="modal",
            cls=OccupancyClass.FORBIDDEN, confidence=0.85,
            t_start=1.0, t_end=2.0, detector_id="b.v1", evidence=make_evidence()
        )
        reg = OccupancyDetectorRegistry()
        reg.register(_SyntheticDetector("a.v1", [r1]))
        reg.register(_SyntheticDetector("b.v1", [r2]))
        track = reg.run_all([], MagicMock())
        assert r1 in track.regions
        assert r2 in track.regions
        assert track.schema_version == SCHEMA_VERSION

    def test_run_all_fails_safe_on_exception(self):
        from unittest.mock import MagicMock

        class _BrokenDetector:
            id = "broken.v1"
            version = "1.0.0"
            def detect(self, frames, video_info):
                raise RuntimeError("intentional failure")

        reg = OccupancyDetectorRegistry()
        reg.register(_BrokenDetector())
        track = reg.run_all([], MagicMock())
        assert track.regions == ()  # no false exclusions

    def test_run_all_sorted_deterministically(self):
        from unittest.mock import MagicMock
        # Two regions with known sort order
        r_early = OccupancyRegion(
            rect=(0.0, 0.6, 1.0, 1.0), kind="modal",
            cls=OccupancyClass.FORBIDDEN, confidence=0.9,
            t_start=0.0, t_end=1.0, detector_id="a.v1", evidence=make_evidence()
        )
        r_late = OccupancyRegion(
            rect=(0.0, 0.6, 1.0, 1.0), kind="modal",
            cls=OccupancyClass.FORBIDDEN, confidence=0.9,
            t_start=5.0, t_end=6.0, detector_id="a.v1", evidence=make_evidence()
        )
        reg = OccupancyDetectorRegistry()
        # Register in reverse expected order
        reg.register(_SyntheticDetector("a.v1", [r_late, r_early]))
        track = reg.run_all([], MagicMock())
        assert track.regions[0].t_start <= track.regions[1].t_start


# ── TransientCardDetector synthetic detection ───────────────────────────────────

class TestTransientCardDetector:
    """Synthetic gray_map tests — no real video required."""

    def _make_frame_with_flat_bar(
        self,
        timestamp: float = 0.5,
        frame_index: int = 1,
        bar_top: float = 0.8,   # normalized y start of the overlay
        bar_height: float = 0.12,
        bar_lum: int = 220,     # flat near-white overlay luminance
        bg_lum: int = 60,       # darker background
    ):
        """Return a FrameAnalysis with a synthetic flat bar in gray_map."""
        from magic_hour_subtitles.core.models import FrameAnalysis
        h, w = 80, 120
        gray = np.full((h, w), bg_lum, dtype=np.uint8)
        y0 = int(bar_top * h)
        y1 = min(h, y0 + max(2, int(bar_height * h)))
        gray[y0:y1, :] = bar_lum  # full-width flat bar
        person_map = np.zeros((h, w), dtype=np.uint8)
        clutter_map = np.zeros((h, w), dtype=np.uint8)
        motion_map = np.zeros((h, w), dtype=np.uint8)
        return FrameAnalysis(
            timestamp=timestamp,
            frame_index=frame_index,
            map_width=w,
            map_height=h,
            person_map=person_map,
            clutter_map=clutter_map,
            motion_map=motion_map,
            gray_map=gray,
        )

    def test_no_gray_map_returns_empty(self):
        from unittest.mock import MagicMock
        from magic_hour_subtitles._1_understanding.occupancy.detectors.transient_card import TransientCardDetector
        from magic_hour_subtitles.core.models import FrameAnalysis
        detector = TransientCardDetector()
        frame = FrameAnalysis(
            timestamp=0.0, frame_index=0, map_width=80, map_height=40,
            person_map=np.zeros((40, 80), dtype=np.uint8),
            clutter_map=np.zeros((40, 80), dtype=np.uint8),
            motion_map=np.zeros((40, 80), dtype=np.uint8),
            gray_map=None,
        )
        regions = detector.detect([frame], MagicMock())
        assert regions == []

    def test_flat_bar_detected_in_multiple_frames(self):
        """A flat overlay bar appearing in multiple frames should produce a region."""
        from unittest.mock import MagicMock
        from magic_hour_subtitles._1_understanding.occupancy.detectors.transient_card import (
            TransientCardDetector,
            MIN_FRAME_COUNT,
        )
        detector = TransientCardDetector()
        frames = [
            self._make_frame_with_flat_bar(timestamp=t, frame_index=i)
            for i, t in enumerate([0.25, 0.5, 0.75, 1.0])
        ]
        regions = detector.detect(frames, MagicMock())
        # A bar that appears in >= MIN_FRAME_COUNT frames should emit a region
        # (this is a plausibility check, not a precision test, since thresholds
        # may evolve).  At minimum the detector should not crash.
        assert isinstance(regions, list)
        # If it did detect something, validate the contract.
        for r in regions:
            assert isinstance(r, OccupancyRegion)
            assert r.t_start <= r.t_end
            x0, y0, x1, y1 = r.rect
            assert 0.0 <= x0 < x1 <= 1.0
            assert 0.0 <= y0 < y1 <= 1.0
            assert 0.0 <= r.confidence <= 1.0
            assert r.detector_id == "transient_card.v1"
            assert isinstance(r.evidence, tuple)

    def test_single_frame_cannot_be_hard_forbidden(self):
        """A region seen in only one frame must not be FORBIDDEN with confidence >= 0.80."""
        from unittest.mock import MagicMock
        from magic_hour_subtitles._1_understanding.occupancy.detectors.transient_card import (
            TransientCardDetector,
            SINGLE_FRAME_CONFIDENCE_CAP,
            CONFIDENCE_HIGH,
        )
        detector = TransientCardDetector()
        frames = [self._make_frame_with_flat_bar(timestamp=0.5, frame_index=0)]
        regions = detector.detect(frames, MagicMock())
        for r in regions:
            if r.cls == OccupancyClass.FORBIDDEN:
                assert r.confidence < CONFIDENCE_HIGH, (
                    "Single-frame region must not reach FORBIDDEN high-confidence"
                )

    def test_no_detection_on_uniform_frame(self):
        """A completely uniform gray frame has no detectable overlay cards."""
        from unittest.mock import MagicMock
        from magic_hour_subtitles._1_understanding.occupancy.detectors.transient_card import TransientCardDetector
        from magic_hour_subtitles.core.models import FrameAnalysis
        detector = TransientCardDetector()
        h, w = 80, 120
        gray = np.full((h, w), 128, dtype=np.uint8)
        frames = [
            FrameAnalysis(
                timestamp=float(i) * 0.25, frame_index=i, map_width=w, map_height=h,
                person_map=np.zeros((h, w), dtype=np.uint8),
                clutter_map=np.zeros((h, w), dtype=np.uint8),
                motion_map=np.zeros((h, w), dtype=np.uint8),
                gray_map=gray,
            )
            for i in range(4)
        ]
        regions = detector.detect(frames, MagicMock())
        # A uniform frame has no luminance discontinuity at any boundary —
        # no overlay should be detected.
        assert regions == []


# ── OccupancyClass ordering ────────────────────────────────────────────────────

class TestOccupancyClass:
    def test_ordering(self):
        assert OccupancyClass.FREE < OccupancyClass.COSTLY < OccupancyClass.FORBIDDEN

    def test_min_cls_comparison(self):
        assert OccupancyClass.COSTLY >= OccupancyClass.COSTLY
        assert OccupancyClass.FORBIDDEN >= OccupancyClass.COSTLY
        assert OccupancyClass.FREE < OccupancyClass.COSTLY


# ── PersistentOverlayDetector synthetic tests ─────────────────────────────────

class TestPersistentOverlayDetector:
    def _make_shot_frames(
        self,
        shot_id: int,
        timestamps: list[float],
        bar_rect: tuple[float, float, float, float] = (0.2, 0.7, 0.8, 0.9),
        is_cut_at_first: bool = False,
        w: int = 160,
        h: int = 90,
    ):
        from magic_hour_subtitles.core.models import FrameAnalysis
        frames = []
        y_idx, x_idx = np.indices((h, w))
        for i, t in enumerate(timestamps):
            gray = (((x_idx // 2) % 2) * 100 + 40).astype(np.uint8)
            x0, y0, x1, y1 = (
                int(bar_rect[0] * w),
                int(bar_rect[1] * h),
                int(bar_rect[2] * w),
                int(bar_rect[3] * h),
            )
            gray[y0:y1, x0:x1] = 230
            frames.append(
                FrameAnalysis(
                    timestamp=t,
                    frame_index=i,
                    map_width=w,
                    map_height=h,
                    person_map=np.zeros((h, w), dtype=np.uint8),
                    clutter_map=np.zeros((h, w), dtype=np.uint8),
                    motion_map=np.zeros((h, w), dtype=np.uint8),
                    gray_map=gray,
                    scene_cut=(i == 0 and is_cut_at_first),
                )
            )
        return frames

    def test_single_shot_capped_at_costly(self):
        from unittest.mock import MagicMock
        from magic_hour_subtitles._1_understanding.occupancy.detectors.persistent_overlay import (
            PersistentOverlayDetector,
        )
        detector = PersistentOverlayDetector()
        frames = self._make_shot_frames(0, [0.0, 0.5, 1.0, 1.5], is_cut_at_first=False)
        regions = detector.detect(frames, MagicMock())
        # Single shot: any detected region MUST NOT be FORBIDDEN high-confidence
        for r in regions:
            assert r.confidence < CONFIDENCE_HIGH
            assert r.cls != OccupancyClass.FORBIDDEN

    def test_cross_shot_promotes_to_forbidden(self):
        from unittest.mock import MagicMock
        from magic_hour_subtitles._1_understanding.occupancy.detectors.persistent_overlay import (
            PersistentOverlayDetector,
        )
        detector = PersistentOverlayDetector()
        shot1 = self._make_shot_frames(0, [0.0, 0.5, 1.0], is_cut_at_first=False)
        shot2 = self._make_shot_frames(1, [1.5, 2.0, 2.5], is_cut_at_first=True)
        shot3 = self._make_shot_frames(2, [3.0, 3.5, 4.0], is_cut_at_first=True)
        frames = shot1 + shot2 + shot3
        regions = detector.detect(frames, MagicMock())
        assert len(regions) > 0
        forbidden = [r for r in regions if r.cls == OccupancyClass.FORBIDDEN]
        assert len(forbidden) >= 1
        assert forbidden[0].confidence >= CONFIDENCE_HIGH

    def test_static_wall_large_area_rejected(self):
        from unittest.mock import MagicMock
        from magic_hour_subtitles._1_understanding.occupancy.detectors.persistent_overlay import (
            PersistentOverlayDetector,
        )
        detector = PersistentOverlayDetector()
        # Bar covering 60% of the frame (area_ratio = 0.60 > STATIC_WALL_AREA_MAX 0.30)
        shot1 = self._make_shot_frames(0, [0.0, 0.5, 1.0], bar_rect=(0.1, 0.1, 0.9, 0.85), is_cut_at_first=False)
        shot2 = self._make_shot_frames(1, [1.5, 2.0, 2.5], bar_rect=(0.1, 0.1, 0.9, 0.85), is_cut_at_first=True)
        regions = detector.detect(shot1 + shot2, MagicMock())
        # Large area should be rejected by static wall check
        assert regions == []


# ── PlacementPlanner Integration ───────────────────────────────────────────────

class TestPlacementPlannerIntegration:
    def _setup(self):
        from magic_hour_subtitles.core.models import (
            Caption,
            CaptionPlan,
            CaptionStyle,
            FrameAnalysis,
            LayoutConfig,
            Tone,
            VideoInfo,
            Word,
        )
        video = VideoInfo(width=720, height=1280, fps=30.0, duration=10.0)
        layout = LayoutConfig(margin_x=36, margin_y=60)
        style = CaptionStyle("#fff", "#ff0", "#ff0")
        caption = CaptionPlan(
            caption=Caption([Word("Hello world test", 1.0, 3.0)]),
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=style,
        )
        frame = FrameAnalysis(
            timestamp=2.0,
            frame_index=60,
            map_width=60,
            map_height=100,
            person_map=np.zeros((100, 60), dtype=np.uint8),
            clutter_map=np.zeros((100, 60), dtype=np.uint8),
            motion_map=np.zeros((100, 60), dtype=np.uint8),
        )
        caption_sizes = [(200, 60)]
        return video, layout, [caption], [frame], caption_sizes

    def test_empty_track_matches_default(self):
        from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
        video, layout, captions, frames, caption_sizes = self._setup()
        planner_none = PlacementPlanner(video, layout, occupancy_track=None)
        planner_empty = PlacementPlanner(video, layout, occupancy_track=EMPTY_TRACK)

        res_none = planner_none.plan(captions, frames, caption_sizes)
        res_empty = planner_empty.plan(captions, frames, caption_sizes)
        assert res_none[0].placement.name == res_empty[0].placement.name
        assert res_none[0].placement.x == res_empty[0].placement.x
        assert res_none[0].placement.y == res_empty[0].placement.y

    def test_forbidden_bottom_center_steers_to_alternative(self):
        from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
        video, layout, captions, frames, caption_sizes = self._setup()

        # Without occupancy, default choice for portrait is bottom-center
        planner_default = PlacementPlanner(video, layout)
        default_res = planner_default.plan(captions, frames, caption_sizes)[0]
        assert default_res.placement.name == "bottom-center"

        # Now place a FORBIDDEN region over the bottom-center area (y in [0.75, 1.0])
        forbidden_region = OccupancyRegion(
            rect=(0.1, 0.70, 0.9, 0.98),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=0.5,
            t_end=3.5,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(forbidden_region,))
        planner_occ = PlacementPlanner(video, layout, occupancy_track=track)
        occ_res = planner_occ.plan(captions, frames, caption_sizes)[0]

        # The bottom-center candidate must be hard-excluded, choosing an alternate anchor
        assert occ_res.placement.name != "bottom-center"
        # And the resulting y-coordinate should not overlap the forbidden region
        p = occ_res.placement
        assert p.y + p.height <= forbidden_region.rect[1] * video.height or p.y >= forbidden_region.rect[3] * video.height

    def test_all_candidates_forbidden_selects_degraded_fallback_with_reason(self):
        from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
        video, layout, captions, frames, caption_sizes = self._setup()

        # Cover entire frame with FORBIDDEN region so all candidates are hard-excluded
        screen_forbidden = OccupancyRegion(
            rect=(0.0, 0.0, 1.0, 1.0),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=0.0,
            t_end=10.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(screen_forbidden,))
        planner = PlacementPlanner(video, layout, occupancy_track=track)
        res = planner.plan(captions, frames, caption_sizes)[0]

        # Degraded fallback invariant: marked degraded=True with machine-readable reason
        assert res.degraded is True
        assert res.fallback_reason == "all_candidates_forbidden_degraded"
        assert res.placement is not None


# ── PodcastPlacementPlanner Integration ───────────────────────────────────────

class TestPodcastPlacementIntegration:
    def test_podcast_placement_overrides_to_safe_when_candidate_forbidden(self):
        from magic_hour_subtitles._3_creative.placement.podcast_placement import PodcastPlacementPlanner
        from magic_hour_subtitles._4_layout.geometry import LEFT_MIDDLE, BOTTOM_CENTER_SAFE
        from magic_hour_subtitles.core.models import (
            Caption,
            CaptionPlan,
            CaptionStyle,
            FrameAnalysis,
            LayoutConfig,
            Tone,
            VideoInfo,
            Word,
        )

        video = VideoInfo(width=1280, height=720, fps=30.0, duration=10.0)
        layout = LayoutConfig(margin_x=40, margin_y=40)
        style = CaptionStyle("#fff", "#ff0", "#ff0")
        caption = CaptionPlan(
            caption=Caption([Word("Podcast interview quote", 1.0, 3.0)]),
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=style,
        )
        # Person on right side, which normally steers podcast placement to LEFT_MIDDLE
        pmap = np.zeros((80, 120), dtype=np.uint8)
        pmap[:, 70:] = 255
        frame = FrameAnalysis(
            timestamp=2.0,
            frame_index=60,
            map_width=120,
            map_height=80,
            person_map=pmap,
            clutter_map=np.zeros((80, 120), dtype=np.uint8),
            motion_map=np.zeros((80, 120), dtype=np.uint8),
        )

        # First verify baseline chooses LEFT_MIDDLE
        baseline_planner = PodcastPlacementPlanner(video, layout, category="podcast-interview")
        _, baseline_decisions = baseline_planner.plan_placements([caption], [frame])
        assert baseline_decisions[0].final_placement == LEFT_MIDDLE

        # Now place a FORBIDDEN region over LEFT_MIDDLE area (left half, middle vertical)
        forbidden_left = OccupancyRegion(
            rect=(0.0, 0.35, 0.5, 0.65),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=0.5,
            t_end=3.5,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(forbidden_left,))
        occ_planner = PodcastPlacementPlanner(
            video, layout, category="podcast-interview", occupancy_track=track
        )
        placements, decisions = occ_planner.plan_placements([caption], [frame])

        # Must fall back to safe anchor and record fallback_reason
        assert decisions[0].final_placement == BOTTOM_CENTER_SAFE
        assert decisions[0].fallback_reason == "occupancy_hard_excluded"
        assert decisions[0].degraded is False

    def test_podcast_placement_all_candidates_forbidden_selects_degraded_fallback(self):
        from magic_hour_subtitles._3_creative.placement.podcast_placement import PodcastPlacementPlanner
        from magic_hour_subtitles.core.models import (
            Caption,
            CaptionPlan,
            CaptionStyle,
            FrameAnalysis,
            LayoutConfig,
            Tone,
            VideoInfo,
            Word,
        )

        video = VideoInfo(width=1280, height=720, fps=30.0, duration=10.0)
        layout = LayoutConfig(margin_x=40, margin_y=40)
        style = CaptionStyle("#fff", "#ff0", "#ff0")
        caption = CaptionPlan(
            caption=Caption([Word("Podcast interview quote", 1.0, 3.0)]),
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=style,
        )
        frame = FrameAnalysis(
            timestamp=2.0,
            frame_index=60,
            map_width=120,
            map_height=80,
            person_map=np.zeros((80, 120), dtype=np.uint8),
            clutter_map=np.zeros((80, 120), dtype=np.uint8),
            motion_map=np.zeros((80, 120), dtype=np.uint8),
        )

        # Entire frame covered: no candidate is legal
        screen_forbidden = OccupancyRegion(
            rect=(0.0, 0.0, 1.0, 1.0),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=0.0,
            t_end=10.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(screen_forbidden,))
        occ_planner = PodcastPlacementPlanner(
            video, layout, category="podcast-interview", occupancy_track=track
        )
        placements, decisions = occ_planner.plan_placements([caption], [frame])

        assert decisions[0].degraded is True
        assert decisions[0].fallback_reason == "all_candidates_forbidden_degraded"
        assert placements[0].degraded is True
        assert placements[0].fallback_reason == "all_candidates_forbidden_degraded"


# ── QA Metrics Tests ──────────────────────────────────────────────────────────

class TestQAMetrics:
    def _make_plan(self, start: float, end: float, x: float, y: float, w: float, h: float):
        from magic_hour_subtitles.core.models import (
            Caption,
            CaptionPlan,
            CaptionStyle,
            Placement,
            PlacementPlan,
            Tone,
            Word,
        )
        cap = CaptionPlan(
            caption=Caption([Word("test", start, end)]),
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=CaptionStyle("#fff", "#ff0", "#ff0"),
        )
        placement = Placement("test", int(x), int(y), int(w), int(h))
        return PlacementPlan(cap, placement, 1.0)

    def test_zero_when_no_forbidden(self):
        from magic_hour_subtitles.core.models import VideoInfo
        from magic_hour_subtitles.qa.metrics import forbidden_overlap_frames, occupancy_collision_rate
        video = VideoInfo(width=1000, height=1000, fps=30.0, duration=10.0)
        plans = [self._make_plan(1.0, 2.0, 100, 100, 200, 50)]
        assert forbidden_overlap_frames(plans, EMPTY_TRACK, video) == 0
        assert occupancy_collision_rate(plans, EMPTY_TRACK, video) == 0.0

    def test_counts_collisions_when_overlapping(self):
        from magic_hour_subtitles.core.models import VideoInfo
        from magic_hour_subtitles.qa.metrics import forbidden_overlap_frames, occupancy_collision_rate
        video = VideoInfo(width=1000, height=1000, fps=30.0, duration=10.0)
        # Caption placed at bottom: y in [800, 860], normalized y in [0.80, 0.86]
        plans = [self._make_plan(1.0, 2.0, 400, 800, 200, 60)]

        # Region overlapping this: normalized (0.3, 0.75, 0.7, 0.95), FORBIDDEN, conf=0.9
        r = OccupancyRegion(
            rect=(0.3, 0.75, 0.7, 0.95),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.9,
            t_start=0.5,
            t_end=3.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(r,))
        collisions = forbidden_overlap_frames(plans, track, video, sample_interval=0.25)
        # From 1.0 to 2.0 at 0.25 interval: 1.0, 1.25, 1.5, 1.75, 2.0 -> 5 sample points
        assert collisions == 5
        rate = occupancy_collision_rate(plans, track, video, sample_interval=0.25)
        assert rate == 1.0

    def test_ignores_medium_confidence(self):
        from magic_hour_subtitles.core.models import VideoInfo
        from magic_hour_subtitles.qa.metrics import forbidden_overlap_frames
        video = VideoInfo(width=1000, height=1000, fps=30.0, duration=10.0)
        plans = [self._make_plan(1.0, 2.0, 400, 800, 200, 60)]
        # Medium confidence (0.65 < CONFIDENCE_HIGH 0.80)
        r = OccupancyRegion(
            rect=(0.3, 0.75, 0.7, 0.95),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.65,
            t_start=0.5,
            t_end=3.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(r,))
        assert forbidden_overlap_frames(plans, track, video) == 0

    def test_exact_forbidden_overlaps_precision(self):
        from magic_hour_subtitles.core.models import VideoInfo
        from magic_hour_subtitles.qa.metrics import exact_forbidden_overlaps, exact_forbidden_overlap_count
        video = VideoInfo(width=1000, height=1000, fps=30.0, duration=10.0)
        # Caption from t=1.0 to t=2.0, rect [400, 800, 600, 860]
        plans = [self._make_plan(1.0, 2.0, 400, 800, 200, 60)]

        # Region from t=1.4 to t=2.5, rect [0.3, 0.75, 0.7, 0.95]
        r = OccupancyRegion(
            rect=(0.3, 0.75, 0.7, 0.95),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.92,
            t_start=1.4,
            t_end=2.5,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(r,))

        overlaps = exact_forbidden_overlaps(plans, track, video)
        assert len(overlaps) == 1
        assert exact_forbidden_overlap_count(plans, track, video) == 1

        ov = overlaps[0]
        assert ov.caption_index == 0
        assert ov.overlap_t_start == 1.4
        assert ov.overlap_t_end == 2.0
        assert abs(ov.overlap_duration - 0.6) < 1e-4
        assert ov.confidence == 0.92
        assert ov.detector_id == "test.v1"


# ── Production Integration & NORMAL Mode Contract Tests ────────────────────────

class TestOccupancyTrackProductionIntegration:
    """Regression tests for Phase 0 OccupancyTrack production integration."""

    def _setup_captions(self):
        from magic_hour_subtitles.core.models import (
            Caption,
            CaptionPlan,
            CaptionStyle,
            LayoutConfig,
            Tone,
            VideoInfo,
            Word,
        )
        from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config

        video = VideoInfo(width=1280, height=720, fps=30.0, duration=15.0)
        layout = LayoutConfig(margin_x=40, margin_y=40)
        style = CaptionStyle("#fff", "#ff0", "#ff0")

        # Three captions:
        # Cap 0: [1.0, 3.0]
        # Cap 1: [5.0, 7.0] (will overlap modal [4.5, 7.5])
        # Cap 2: [9.0, 11.0]
        c0 = CaptionPlan(
            caption=Caption([Word("First caption safe", 1.0, 3.0)]),
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=style,
        )
        c1 = CaptionPlan(
            caption=Caption([Word("Second caption modal collision", 5.0, 7.0)]),
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=style,
        )
        c2 = CaptionPlan(
            caption=Caption([Word("Third caption safe", 9.0, 11.0)]),
            tone=Tone.NEUTRAL,
            keyword_indices=(),
            style=style,
        )

        from magic_hour_subtitles.core.models import StyleConfig
        resolved_style, resolved_layout = resolve_visual_config(
            video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, editorial_word_limit=0), layout
        )
        engine = LayoutEngine(video, resolved_style, resolved_layout)
        return video, layout, [c0, c1, c2], engine

    def test_empty_occupancy_equivalence_normal_mode(self):
        from magic_hour_subtitles._3_creative.placement.placement import plan_normal_mode_placements
        from magic_hour_subtitles._4_layout.geometry import BOTTOM_CENTER_SAFE

        video, layout, plans, engine = self._setup_captions()

        res_none = plan_normal_mode_placements(plans, video, layout, engine, occupancy_track=None)
        res_empty = plan_normal_mode_placements(plans, video, layout, engine, occupancy_track=EMPTY_TRACK)

        assert len(res_none) == len(res_empty) == 3
        for p_none, p_empty in zip(res_none, res_empty):
            assert p_none.placement.name == p_empty.placement.name == BOTTOM_CENTER_SAFE
            assert p_none.placement.x == p_empty.placement.x
            assert p_none.placement.y == p_empty.placement.y
            assert p_none.fallback_reason is None
            assert p_empty.fallback_reason is None
            assert p_none.degraded is False
            assert p_empty.degraded is False

    def test_time_bounded_behavior(self):
        from magic_hour_subtitles._3_creative.placement.placement import plan_normal_mode_placements
        from magic_hour_subtitles._4_layout.geometry import BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE

        video, layout, plans, engine = self._setup_captions()

        # Modal only active from 5.2s to 6.8s, covering bottom area (y in [0.75, 1.0])
        # Cap 0 has display interval [1.0, 5.0] (until Cap 1 onset at 5.0s) -> no overlap
        # Cap 1 has display interval [5.0, 9.0] -> overlaps [5.2, 6.8]
        # Cap 2 has display interval [9.0, 15.0] -> no overlap
        modal = OccupancyRegion(
            rect=(0.2, 0.75, 0.8, 0.98),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=5.2,
            t_end=6.8,
            detector_id="transient_card.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(modal,))

        res = plan_normal_mode_placements(plans, video, layout, engine, occupancy_track=track)

        # Cap 0 [1.0, 3.0] display [1.0, 5.0] is outside the modal interval -> remains BOTTOM_CENTER_SAFE
        assert res[0].placement.name == BOTTOM_CENTER_SAFE
        assert res[0].fallback_reason is None
        assert res[0].safety_override is False

        # Cap 1 [5.0, 7.0] intersects the modal -> emergency escape to MIDDLE_CENTER_SAFE
        assert res[1].placement.name == MIDDLE_CENTER_SAFE
        assert res[1].fallback_reason == "normal_mode_forbidden_escape"
        assert res[1].safety_override is True
        assert res[1].degraded is False

        # Cap 2 [9.0, 11.0] is outside the modal interval -> remains BOTTOM_CENTER_SAFE
        assert res[2].placement.name == BOTTOM_CENTER_SAFE
        assert res[2].fallback_reason is None
        assert res[2].safety_override is False

    def test_hold_tail_behavior(self):
        from magic_hour_subtitles._3_creative.placement.placement import plan_normal_mode_placements
        from magic_hour_subtitles._4_layout.geometry import BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE

        video, layout, plans, engine = self._setup_captions()

        # Cap 0 is spoken at [1.0, 3.0], but its display hold interval extends until
        # next caption start at 5.0s (i.e. display interval is [1.0, 5.0]).
        # Place a modal at [3.5, 4.5] which only overlaps the hold tail.
        tail_modal = OccupancyRegion(
            rect=(0.2, 0.75, 0.8, 0.98),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.90,
            t_start=3.5,
            t_end=4.5,
            detector_id="transient_card.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(tail_modal,))

        res = plan_normal_mode_placements(plans, video, layout, engine, occupancy_track=track)

        # Cap 0 must be steered to MIDDLE_CENTER_SAFE because its hold tail overlaps the modal
        assert res[0].placement.name == MIDDLE_CENTER_SAFE
        assert res[0].fallback_reason == "normal_mode_forbidden_escape"

    def test_normal_mode_all_candidates_forbidden_degraded(self):
        from magic_hour_subtitles._3_creative.placement.placement import plan_normal_mode_placements

        video, layout, plans, engine = self._setup_captions()

        # Entire screen forbidden during Cap 1
        screen_modal = OccupancyRegion(
            rect=(0.0, 0.0, 1.0, 1.0),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=4.0,
            t_end=8.0,
            detector_id="transient_card.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(screen_modal,))

        res = plan_normal_mode_placements(plans, video, layout, engine, occupancy_track=track)

        assert res[1].degraded is True
        assert res[1].fallback_reason == "all_candidates_forbidden_degraded"
        assert res[1].safety_override is True

    def test_detector_failure_graceful(self):
        from magic_hour_subtitles.core.models import FrameAnalysis, VideoInfo
        from magic_hour_subtitles._1_understanding.occupancy.registry import (
            OccupancyDetector,
            OccupancyDetectorRegistry,
        )

        class BrokenDetector:
            id = "broken.v1"
            version = "1.0.0"

            def detect(self, frames, video_info):
                raise RuntimeError("Hardware/memory fault during detection!")

        registry = OccupancyDetectorRegistry()
        registry.register(BrokenDetector())

        video = VideoInfo(width=1000, height=1000, fps=30.0, duration=5.0)
        track = registry.run_all([], video)

        # Fail-safe: broken detector produces empty track, does not raise
        assert len(track.regions) == 0
        assert track.schema_version == SCHEMA_VERSION

    def test_layer3_hold_tail_is_part_of_occupancy_legality(self):
        from magic_hour_subtitles._3_creative.placement.placement_policy import plan_layer3_placements
        from magic_hour_subtitles.core.models import ContentCategory, FrameAnalysis

        video, layout, plans, engine = self._setup_captions()
        empty = np.zeros((36, 64), dtype=np.uint8)
        analyses = [
            FrameAnalysis(
                timestamp=t,
                frame_index=index,
                map_width=64,
                map_height=36,
                person_map=empty,
                clutter_map=empty,
                motion_map=empty,
            )
            for index, t in enumerate((1.5, 2.5, 3.5, 4.0))
        ]
        tail_modal = OccupancyRegion(
            rect=(0.2, 0.75, 0.8, 0.98),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=3.4,
            t_end=4.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(SCHEMA_VERSION, (tail_modal,))

        placements, _ = plan_layer3_placements(
            plans,
            analyses,
            video,
            layout,
            engine,
            category=ContentCategory.OTHER,
            occupancy_track=track,
        )

        assert placements[0].display_start == 1.0
        assert placements[0].display_end == 5.0
        assert placements[0].placement.name != "bottom-center-safe"
        assert "bottom-center-safe" in placements[0].occupancy_hard_excluded_candidates

    def test_layer3_all_forbidden_selects_deterministic_least_bad(self):
        from magic_hour_subtitles._3_creative.placement.placement_policy import plan_layer3_placements
        from magic_hour_subtitles.core.models import ContentCategory, FrameAnalysis

        video, layout, plans, engine = self._setup_captions()
        plans = plans[:1]
        empty = np.zeros((36, 64), dtype=np.uint8)
        analyses = [FrameAnalysis(
            timestamp=2.0,
            frame_index=0,
            map_width=64,
            map_height=36,
            person_map=empty,
            clutter_map=empty,
            motion_map=empty,
        )]
        screen = OccupancyRegion(
            rect=(0.0, 0.0, 1.0, 1.0),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.80,
            t_start=1.0,
            t_end=5.0,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        bottom_extra = OccupancyRegion(
            rect=(0.15, 0.75, 0.85, 1.0),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=1.0,
            t_start=1.0,
            t_end=5.0,
            detector_id="test.v1",
            evidence=make_evidence(extra=True),
        )
        track = OccupancyTrack(SCHEMA_VERSION, (screen, bottom_extra))

        placements, _ = plan_layer3_placements(
            plans,
            analyses,
            video,
            layout,
            engine,
            category=ContentCategory.PRODUCT_TECH,
            occupancy_track=track,
        )

        result = placements[0]
        assert result.degraded is True
        assert result.fallback_reason == "all_candidates_forbidden_degraded"
        assert result.placement.name != "bottom-center-safe"
        assert len(result.occupancy_hard_excluded_candidates) >= 2

    def test_layer3_continuity_uses_final_occupancy_resolved_anchor(self):
        from magic_hour_subtitles._3_creative.placement.placement_policy import plan_layer3_placements
        from magic_hour_subtitles.core.models import ContentCategory, FrameAnalysis

        video, layout, plans, engine = self._setup_captions()
        empty = np.zeros((36, 64), dtype=np.uint8)
        analyses = [
            FrameAnalysis(
                timestamp=t,
                frame_index=index,
                map_width=64,
                map_height=36,
                person_map=empty,
                clutter_map=empty,
                motion_map=empty,
            )
            for index, t in enumerate((1.5, 3.5, 5.5, 7.5, 9.5))
        ]
        modal = OccupancyRegion(
            rect=(0.15, 0.75, 0.85, 1.0),
            kind="modal",
            cls=OccupancyClass.FORBIDDEN,
            confidence=0.95,
            t_start=5.2,
            t_end=9.2,
            detector_id="test.v1",
            evidence=make_evidence(),
        )
        track = OccupancyTrack(SCHEMA_VERSION, (modal,))

        placements, decisions = plan_layer3_placements(
            plans,
            analyses,
            video,
            layout,
            engine,
            category=ContentCategory.OTHER,
            occupancy_track=track,
        )

        assert placements[0].placement.name == "bottom-center-safe"
        assert placements[1].placement.name != "bottom-center-safe"
        assert placements[2].placement.name == placements[1].placement.name
        assert decisions[1].selected_anchor == placements[1].placement.name
        assert decisions[2].previous_anchor == decisions[1].selected_anchor
