from __future__ import annotations

from contextlib import nullcontext
from dataclasses import FrozenInstanceError, fields
from unittest.mock import patch

import numpy as np
import pytest

import magic_hour_subtitles._1_understanding.analysis_cache as analysis_cache_module
from magic_hour_subtitles._1_understanding.analysis_bundle import (
    ANALYSIS_BUNDLE_SCHEMA_VERSION,
    AnalysisBundle,
    build_analysis_bundle,
)
from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisCache, build_analysis_manifest
from magic_hour_subtitles._1_understanding.occupancy.track import EMPTY_TRACK, OccupancyClass, OccupancyRegion
from magic_hour_subtitles._1_understanding.occupancy.registry import OccupancyDetectorRegistry
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    FrameAnalysis,
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    SubtitleMode,
    VideoInfo,
    VisionConfig,
    Word,
)


def _frame() -> FrameAnalysis:
    empty = np.zeros((4, 6), dtype=np.uint8)
    return FrameAnalysis(
        timestamp=0.0,
        frame_index=0,
        map_width=6,
        map_height=4,
        person_map=empty,
        clutter_map=empty,
        motion_map=empty,
        gray_map=empty,
    )


def _cached_analyzer(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"analysis-bundle-fixture")
    video = VideoInfo(640, 360, 30.0, 2.0)
    config = VisionConfig()
    manifest = build_analysis_manifest(source, video, config)
    cache = AnalysisCache(tmp_path / "cache")
    cache.write(manifest, [_frame()], producer_device="cpu")
    VisionAnalyzer.clear_memory_cache()
    return source, video, config, manifest, VisionAnalyzer(config, analysis_cache=cache)


class _RecordingDetector:
    id = "z-recording.v1"
    version = "1.2.3"

    def __init__(self, detector_id=None, version=None) -> None:
        if detector_id is not None:
            self.id = detector_id
        if version is not None:
            self.version = version
        self.frames = None

    def detect(self, frames, video_info):
        self.frames = frames
        return ()


class _FailingRegistry:
    def __init__(self, stage: str) -> None:
        self.stage = stage

    def run_all(self, frames, video_info, *, on_error=None):
        if self.stage == "execution":
            raise RuntimeError("registry execution failed")
        return EMPTY_TRACK

    def detector_identities(self):
        if self.stage == "provenance":
            raise RuntimeError("detector provenance failed")
        return ()


def test_bundle_is_frozen_and_normalizes_tuple_evidence(tmp_path):
    _source, _video, _config, manifest, _analyzer = _cached_analyzer(tmp_path)
    bundle = AnalysisBundle(
        ANALYSIS_BUNDLE_SCHEMA_VERSION,
        manifest,
        [_frame()],
        EMPTY_TRACK,
        (("z", "2"), ("a", "1")),
    )

    assert isinstance(bundle.frame_analysis, tuple)
    assert bundle.occupancy_detectors == (("a", "1"), ("z", "2"))
    with pytest.raises(FrozenInstanceError):
        bundle.schema_version = "changed"


def test_builder_reuses_exact_manifest_hash_and_frames_for_occupancy(tmp_path):
    source, video, config, manifest, analyzer = _cached_analyzer(tmp_path)
    detector = _RecordingDetector()
    registry = OccupancyDetectorRegistry()
    registry.register(detector)

    with patch(
        "magic_hour_subtitles._1_understanding.analysis_cache._sha256_file",
        wraps=analysis_cache_module._sha256_file,
    ) as source_hash:
        result = build_analysis_bundle(
            source, video, config, analyzer=analyzer, registry=registry
        )

    assert sum(call.args[0] == source for call in source_hash.call_args_list) == 1
    assert result.bundle.frame_manifest is analyzer.analysis_manifest
    assert result.bundle.frame_manifest == manifest
    assert detector.frames is result.bundle.frame_analysis
    assert result.bundle.occupancy_track is EMPTY_TRACK or not result.bundle.occupancy_track.regions
    assert result.bundle.occupancy_detectors == ((detector.id, detector.version),)
    assert result.cache_diagnostics["source"] == "persistent"
    assert result.occupancy_error is None


@pytest.mark.parametrize("partial", [False, True])
def test_detector_failure_is_reported_and_not_counted_as_success(tmp_path, caplog, partial):
    source, video, config, _manifest, analyzer = _cached_analyzer(tmp_path)
    registry = OccupancyDetectorRegistry()
    failing = _RecordingDetector("failed.v1", "1")
    registry.register(failing)
    regions = ()
    if partial:
        healthy = _RecordingDetector("healthy.v1", "2")
        regions = (OccupancyRegion((.1, .1, .2, .2), "burned_text", OccupancyClass.FORBIDDEN,
                                   .9, 0, 1, healthy.id, ()),)
        healthy.detect = lambda frames, video_info: regions
        registry.register(healthy)
    with patch.object(failing, "detect", side_effect=RuntimeError("detector fixture failure")):
        result = build_analysis_bundle(source, video, config, analyzer=analyzer, registry=registry)
    assert result.occupancy_failures == (("failed.v1", "RuntimeError: detector fixture failure"),)
    assert "failed.v1" in result.occupancy_error
    assert "detector fixture failure" in caplog.text
    assert result.bundle.occupancy_detectors == ((("healthy.v1", "2"),) if partial else ())
    assert len(result.bundle.frame_analysis) == 1
    assert result.bundle.occupancy_track.regions == regions


@pytest.mark.parametrize("stage", ("setup", "execution", "provenance"))
def test_occupancy_failure_preserves_valid_vision_evidence(tmp_path, stage):
    source, video, config, manifest, analyzer = _cached_analyzer(tmp_path)
    registry = None if stage == "setup" else _FailingRegistry(stage)
    setup = (
        patch(
            "magic_hour_subtitles._1_understanding.analysis_bundle.build_default_registry",
            side_effect=RuntimeError("registry setup failed"),
        )
        if stage == "setup"
        else nullcontext()
    )

    with setup:
        result = build_analysis_bundle(
            source, video, config, analyzer=analyzer, registry=registry
        )

    assert result.bundle.frame_manifest is analyzer.analysis_manifest
    assert result.bundle.frame_manifest == manifest
    assert len(result.bundle.frame_analysis) == 1
    assert np.array_equal(result.bundle.frame_analysis[0].gray_map, _frame().gray_map)
    assert result.bundle.occupancy_track == EMPTY_TRACK
    assert result.bundle.occupancy_detectors == ()
    assert result.occupancy_error is not None
    assert "RuntimeError" in result.occupancy_error


def test_vision_failure_remains_fatal(tmp_path):
    source, video, config, _manifest, analyzer = _cached_analyzer(tmp_path)

    with patch.object(analyzer, "analyze", side_effect=RuntimeError("vision failed")):
        with pytest.raises(RuntimeError, match="vision failed"):
            build_analysis_bundle(source, video, config, analyzer=analyzer)


def test_empty_registry_and_runtime_metadata_contract(tmp_path):
    source, video, config, _manifest, analyzer = _cached_analyzer(tmp_path)
    result = build_analysis_bundle(
        source,
        video,
        config,
        analyzer=analyzer,
        registry=OccupancyDetectorRegistry(),
    )

    assert result.bundle.occupancy_track == EMPTY_TRACK
    assert result.bundle.occupancy_detectors == ()
    bundle_fields = {field.name for field in fields(AnalysisBundle)}
    assert not {
        "cache_diagnostics",
        "vision_analysis_seconds",
        "occupancy_detection_seconds",
        "device",
        "occupancy_error",
    } & bundle_fields


def test_registry_detector_identities_are_stable_and_versioned():
    registry = OccupancyDetectorRegistry()
    registry.register(_RecordingDetector("z-detector", "2.0.0"))
    registry.register(_RecordingDetector("a-detector", "1.0.0"))

    assert registry.detector_identities() == (
        ("a-detector", "1.0.0"),
        ("z-detector", "2.0.0"),
    )


def test_pipeline_diagnostics_expose_bundle_track_by_identity(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    video = VideoInfo(640, 360, 30.0, 1.0)
    config = VisionConfig()
    manifest = build_analysis_manifest(source, video, config)
    cache = AnalysisCache(tmp_path / "pipeline-cache")
    cache.write(manifest, [_frame()], producer_device="cpu")
    VisionAnalyzer.clear_memory_cache()
    diagnostics = []
    pipeline_config = PipelineConfig(
        input_video=source,
        output_video=tmp_path / "output.mp4",
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(),
        subtitle_mode=SubtitleMode.NORMAL,
        smart_placement=True,
        ai_creative=False,
        vision=config,
    )
    words = [Word("hello", 0.0, 0.5)]

    with patch("magic_hour_subtitles.pipeline.extract_audio"), patch(
        "magic_hour_subtitles.pipeline.transcribe", return_value=words
    ), patch("magic_hour_subtitles.pipeline.align_words", return_value=words), patch(
        "magic_hour_subtitles._1_understanding.vision.AnalysisCache", return_value=cache
    ), patch("magic_hour_subtitles.pipeline.compose"):
        from magic_hour_subtitles.pipeline import run_pipeline

        run_pipeline(
            pipeline_config,
            video_info=video,
            diagnostics_callback=diagnostics.append,
        )

    assert diagnostics[0].analysis_bundle is not None
    assert diagnostics[0].analysis_bundle.occupancy_track is diagnostics[0].occupancy_track
    assert diagnostics[0].analysis_bundle.frame_manifest == manifest
    assert diagnostics[0].analysis_cache["source"] == "persistent"
    assert diagnostics[0].occupancy["vision_cache_hit"] is True


@pytest.mark.parametrize("failure_mode", ["setup", "detector"])
def test_pipeline_preserves_vision_when_occupancy_fails(tmp_path, failure_mode):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    video = VideoInfo(640, 360, 30.0, 1.0)
    config = VisionConfig()
    manifest = build_analysis_manifest(source, video, config)
    cache = AnalysisCache(tmp_path / "pipeline-cache")
    cache.write(manifest, [_frame()], producer_device="cpu")
    VisionAnalyzer.clear_memory_cache()
    diagnostics = []
    pipeline_config = PipelineConfig(
        input_video=source,
        output_video=tmp_path / "output.mp4",
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(),
        subtitle_mode=SubtitleMode.NORMAL,
        smart_placement=True,
        ai_creative=False,
        vision=config,
    )
    words = [Word("hello", 0.0, 0.5)]

    registry = OccupancyDetectorRegistry()
    failing = _RecordingDetector("failed.v1", "1")
    registry.register(failing)
    registry_patch = (
        {"side_effect": RuntimeError("registry setup failed")}
        if failure_mode == "setup" else {"return_value": registry}
    )

    with patch("magic_hour_subtitles.pipeline.extract_audio"), patch(
        "magic_hour_subtitles.pipeline.transcribe", return_value=words
    ), patch("magic_hour_subtitles.pipeline.align_words", return_value=words), patch(
        "magic_hour_subtitles._1_understanding.vision.AnalysisCache", return_value=cache
    ), patch(
        "magic_hour_subtitles._1_understanding.analysis_bundle.build_default_registry",
        **registry_patch,
    ), patch.object(failing, "detect", side_effect=RuntimeError("detector fixture failure")), patch("magic_hour_subtitles.pipeline.compose"):
        from magic_hour_subtitles.pipeline import run_pipeline

        run_pipeline(
            pipeline_config,
            video_info=video,
            diagnostics_callback=diagnostics.append,
        )

    assert diagnostics[0].analysis_bundle is not None
    assert diagnostics[0].analysis_bundle.frame_manifest == manifest
    assert len(diagnostics[0].analysis_bundle.frame_analysis) == 1
    assert np.array_equal(
        diagnostics[0].analysis_bundle.frame_analysis[0].gray_map,
        _frame().gray_map,
    )
    assert diagnostics[0].analysis_bundle.occupancy_track == EMPTY_TRACK
    assert diagnostics[0].analysis_bundle.occupancy_detectors == ()
    assert diagnostics[0].occupancy["available"] is False
    assert diagnostics[0].occupancy["degraded"] is True
    if failure_mode == "setup":
        assert "registry setup failed" in diagnostics[0].occupancy["error"]
        assert diagnostics[0].occupancy["detector_failures"] == []
    else:
        assert "detector fixture failure" in diagnostics[0].occupancy["error"]
        assert diagnostics[0].occupancy["detector_failures"] == [
            {"detector_id": failing.id, "error": "RuntimeError: detector fixture failure"},
        ]
    assert diagnostics[0].analysis_cache["source"] == "persistent"
    assert diagnostics[0].placement_source != "fallback"
