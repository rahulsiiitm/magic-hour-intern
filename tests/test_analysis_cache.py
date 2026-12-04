from __future__ import annotations

import importlib.metadata
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from magic_hour_subtitles._1_understanding.analysis_cache import (
    AnalysisCache,
    build_analysis_manifest,
)
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from magic_hour_subtitles.core.models import (
    FrameAnalysis,
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    VideoInfo,
    VisionConfig,
)


def _frame() -> FrameAnalysis:
    base = np.arange(24, dtype=np.uint8).reshape(4, 6)
    return FrameAnalysis(
        timestamp=1.25,
        frame_index=38,
        map_width=6,
        map_height=4,
        person_map=base,
        clutter_map=base + 1,
        motion_map=base + 2,
        foreground_map=base + 3,
        foreground_type="mixed",
        person_confidence=0.875,
        scene_cut=True,
        face_map=base + 4,
        face_boxes=((0.1, 0.2, 0.3, 0.4),),
        product_map=base + 5,
        product_boxes=((0.5, 0.6, 0.7, 0.8),),
        gray_map=base + 6,
        # Read from the frame's full-size luma while sampling; the luma is not kept.
        text_blocks=(dict(rect=(0.1, 0.2, 0.30000000000000004, 0.4), component_count=7, line_count=1,
                          area_ratio=0.04, edge_density=0.123456789012345, aspect_ratio=2.5,
                          person_overlap=0.0),),
        lit_box=(0.0, 0.0625, 1.0, 0.9375),
    )


def _source_and_manifest(tmp_path, config: VisionConfig | None = None):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"representative-media-content")
    video = VideoInfo(1920, 1080, 30.0, 12.5)
    config = config or VisionConfig()
    return source, video, config, build_analysis_manifest(source, video, config)


def test_head_pose_correction_invalidates_previous_analyzer_cache(tmp_path, monkeypatch):
    from magic_hour_subtitles._1_understanding import analysis_cache
    source, video, config, current = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    with monkeypatch.context() as old:
        old.setattr(analysis_cache, "VISION_ANALYZER_VERSION", "vision-analyzer.v4")
        previous = build_analysis_manifest(source, video, config)
    cache.write(previous, [_frame()], producer_device="cpu")
    assert cache.load(previous).hit
    assert not cache.load(current).hit
    cache.write(current, [_frame()], producer_device="cpu")
    assert cache.load(current).hit


def test_frame_analysis_round_trip_preserves_all_evidence_and_gray_map(tmp_path):
    _source, _video, _config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    original = replace(_frame(),face_directions=(FaceDirectionEvidence((.1,.2,.3,.4),'right',.95),))

    written = cache.write(manifest, [original], producer_device="cpu")
    loaded = cache.load(manifest)

    assert written.error is None
    assert loaded.hit
    assert loaded.producer_device == "cpu"
    replay = loaded.frames[0]
    for field in (
        "person_map",
        "clutter_map",
        "motion_map",
        "foreground_map",
        "face_map",
        "product_map",
        "gray_map",
    ):
        assert np.array_equal(getattr(replay, field), getattr(original, field))
    assert replay.text_blocks == original.text_blocks
    assert isinstance(replay.text_blocks[0]["rect"], tuple)
    assert replay.lit_box == original.lit_box
    assert replay.timestamp == original.timestamp
    assert replay.frame_index == original.frame_index
    assert replay.foreground_type == original.foreground_type
    assert replay.person_confidence == original.person_confidence
    assert replay.scene_cut is original.scene_cut
    assert replay.face_boxes == original.face_boxes
    assert replay.face_directions == original.face_directions
    assert replay.product_boxes == original.product_boxes


def test_cache_hit_replays_float_evidence_bit_identically(tmp_path):
    _source, _video, _config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameChromaticEvidence
    # Values that need all 17 significant digits; a fresh analysis yields these.
    original = replace(
        _frame(),
        timestamp=4 / 30,
        person_confidence=2 / 3,
        face_boxes=((1 / 3, 1 / 7, 0.1 + 0.2, 2 / 9),),
        product_boxes=((1 / 11, 1 / 13, 5 / 17, 7 / 19),),
        face_directions=(FaceDirectionEvidence((1 / 3, 1 / 7, 0.3, 0.4), "left", 1 / 3),),
        chroma=FrameChromaticEvidence(100 / 3, 1 / 7, -1 / 9, 1e-17 + 1 / 3, ("#1A2B3C",)),
    )

    cache.write(manifest, [original], producer_device="cpu")
    replay = cache.load(manifest).frames[0]

    assert replay.timestamp == original.timestamp == 0.13333333333333333
    assert replay.person_confidence == original.person_confidence
    assert replay.face_boxes == original.face_boxes
    assert replay.product_boxes == original.product_boxes
    assert replay.face_directions == original.face_directions
    assert replay.chroma.mean_lightness == original.chroma.mean_lightness
    assert replay.chroma.mean_saturation == original.chroma.mean_saturation
    assert replay.chroma.warm_cool_score == original.chroma.warm_cool_score
    assert replay.chroma.colorfulness == original.chroma.colorfulness


def test_same_input_and_config_replays_without_vision_inference(tmp_path):
    source, video, config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    cache.write(manifest, [_frame()], producer_device="cpu")
    VisionAnalyzer.clear_memory_cache()

    analyzer = VisionAnalyzer(config, analysis_cache=cache)
    replay = analyzer.analyze(source, video)

    assert analyzer.cache_hit
    assert analyzer.elapsed_seconds == 0.0
    assert analyzer.analysis_cache_diagnostics["source"] == "persistent"
    assert np.array_equal(replay[0].gray_map, _frame().gray_map)


def test_cache_location_precedence_and_identity(tmp_path, monkeypatch):
    from magic_hour_subtitles._1_understanding.analysis_cache import DEFAULT_CACHE_DIR

    monkeypatch.delenv("MAGIC_HOUR_VISION_CACHE_DIR", raising=False)
    assert AnalysisCache().root == DEFAULT_CACHE_DIR
    monkeypatch.setenv("MAGIC_HOUR_VISION_CACHE_DIR", str(tmp_path / "environment"))
    assert AnalysisCache().root == tmp_path / "environment"
    assert VisionAnalyzer(VisionConfig()).analysis_cache.root == tmp_path / "environment"
    config = VisionConfig(cache_dir=tmp_path / "explicit")
    assert VisionAnalyzer(config).analysis_cache.root == tmp_path / "explicit"
    injected = AnalysisCache(tmp_path / "injected")
    assert VisionAnalyzer(config, analysis_cache=injected).analysis_cache is injected
    source, video, _, manifest = _source_and_manifest(tmp_path)
    assert build_analysis_manifest(source, video, config).key == manifest.key


def test_memory_clear_preserves_persistent_replay_and_alias_is_memory_only(tmp_path):
    source, video, config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    cache.write(manifest, [_frame()], producer_device="cpu")
    VisionAnalyzer._cache[("sentinel",)] = [_frame()]

    VisionAnalyzer.clear_memory_cache()

    assert not VisionAnalyzer._cache
    assert cache.data_path(manifest.key).is_file()
    analyzer = VisionAnalyzer(config, analysis_cache=cache)
    assert analyzer.analyze(source, video)
    assert analyzer.analysis_cache_diagnostics["source"] == "persistent"


def test_deliberate_persistent_purge_removes_only_owned_artifacts(tmp_path):
    _source, _video, _config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    cache.write(manifest, [_frame()], producer_device="cpu")
    unrelated = cache.root / "keep.txt"
    unrelated.write_text("unrelated", encoding="utf-8")

    assert cache.clear(manifest.key) == 2
    assert not cache.data_path(manifest.key).exists()
    assert not cache.manifest_path(manifest.key).exists()
    assert unrelated.is_file()


def test_missing_persistent_cache_purge_is_harmless(tmp_path):
    cache = AnalysisCache(tmp_path / "missing")

    assert cache.clear() == 0
    assert cache.clear("0" * 64) == 0


def test_manifest_runtime_identity_includes_installed_torch(tmp_path):
    _source, _video, _config, manifest = _source_and_manifest(tmp_path)

    assert dict(manifest.detector_versions)["torch"] == importlib.metadata.version("torch")


def test_manifest_records_the_installed_opencv_whatever_its_wheel_name(tmp_path):
    import cv2

    _source, _video, _config, manifest = _source_and_manifest(tmp_path)

    # opencv-python and -headless share the cv2 version; a cached face/text
    # analysis must invalidate when it changes.
    assert dict(manifest.detector_versions)["opencv"] == cv2.__version__


def test_bundled_face_model_identity_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    from magic_hour_subtitles.core.models import resolve_bundled_reference

    face_model = VisionConfig().face_model_path
    _source, _video, _config, from_root = _source_and_manifest(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    resolved = resolve_bundled_reference(face_model)
    assert resolved != face_model and Path(resolved).is_file()
    assert resolve_bundled_reference("not-a-bundled-model.pt") == "not-a-bundled-model.pt"
    assert _source_and_manifest(tmp_path)[3].model_identities == from_root.model_identities
    assert dict(from_root.model_identities)["face_detection"].startswith("sha256:")


def test_model_names_resolve_from_the_dedicated_models_folder(tmp_path, monkeypatch):
    from magic_hour_subtitles.core import models

    (tmp_path / "assets" / "models").mkdir(parents=True)
    weights = tmp_path / "assets" / "models" / "local-weights.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(models, "_REPOSITORY_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path / "assets")

    assert models.resolve_bundled_reference("local-weights.pt") == str(weights)


def test_speech_model_resolution_and_scratch_dir_env(tmp_path, monkeypatch):
    from magic_hour_subtitles.core import models
    import os
    import tempfile

    models_dir = tmp_path / "assets" / "models"
    models_dir.mkdir(parents=True)
    whisper_local = models_dir / "distil-large-v3"
    whisper_local.mkdir()
    monkeypatch.setattr(models, "_REPOSITORY_ROOT", tmp_path)

    assert models.resolve_bundled_reference("distil-large-v3") == str(whisper_local)

    custom_scratch = tmp_path / "custom_scratch"
    monkeypatch.setenv("MAGIC_HOUR_TMP_DIR", str(custom_scratch))
    tmp_base = os.environ.get("MAGIC_HOUR_TMP_DIR")
    if tmp_base and not Path(tmp_base).is_dir():
        Path(tmp_base).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="src_", dir=tmp_base) as td:
        assert Path(td).parent == custom_scratch


def test_changed_source_invalidates_cache_key(tmp_path):
    source, video, config, manifest = _source_and_manifest(tmp_path)
    source.write_bytes(b"changed-media-content")
    changed = build_analysis_manifest(source, video, config)
    assert changed.key != manifest.key
    assert AnalysisCache(tmp_path / "cache").load(changed).invalidation_reason == "not_found"


def test_same_content_at_another_path_reuses_identity(tmp_path):
    source, video, config, manifest = _source_and_manifest(tmp_path)
    copy = tmp_path / "renamed.mp4"
    copy.write_bytes(source.read_bytes())

    assert build_analysis_manifest(copy, video, config).key == manifest.key


def test_changed_analysis_fps_invalidates_but_style_does_not(tmp_path):
    source, video, config, manifest = _source_and_manifest(tmp_path)
    changed_fps = build_analysis_manifest(
        source, video, replace(config, analysis_fps=config.analysis_fps + 1.0)
    )
    assert changed_fps.key != manifest.key

    # Typography is not an input to Layer 1 cache identity.
    style_a = StyleConfig(font_path="Montserrat.ttf")
    style_b = replace(style_a, font_path="Inter.ttf")
    layout_a = LayoutConfig(position="bottom-center-safe")
    layout_b = replace(layout_a, position="middle-center-safe")
    assert style_a != style_b
    assert layout_a != layout_b
    pipeline_a = PipelineConfig(
        source, tmp_path / "a.mp4", style_a, layout_a, vision=config
    )
    pipeline_b = PipelineConfig(
        source, tmp_path / "b.mp4", style_b, layout_b, vision=config
    )
    assert build_analysis_manifest(source, video, pipeline_a.vision).key == manifest.key
    assert build_analysis_manifest(source, video, pipeline_b.vision).key == manifest.key
    assert build_analysis_manifest(
        source, video, replace(config, device="cpu", hysteresis=0.25)
    ).key == manifest.key


def test_corrupted_cache_is_a_graceful_miss_and_is_discarded(tmp_path):
    _source, _video, _config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    path = cache.data_path(manifest.key)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not-an-npz")

    loaded = cache.load(manifest)

    assert not loaded.hit
    assert loaded.invalidation_reason == "corrupt_cache"
    assert not path.exists()


def test_schema_mismatch_is_a_graceful_invalidation(tmp_path):
    _source, _video, _config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    cache.write(manifest, [_frame()], producer_device="cpu")
    path = cache.data_path(manifest.key)
    with np.load(path, allow_pickle=False) as payload:
        arrays = {name: np.array(payload[name], copy=True) for name in payload.files}
    metadata = json.loads(str(arrays["metadata"].item()))
    metadata["manifest"]["schema_version"] = "analysis-manifest.old"
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    with path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)

    loaded = cache.load(manifest)

    assert not loaded.hit
    assert loaded.invalidation_reason == "schema_version_mismatch"
    assert not path.exists()


def test_empty_analysis_round_trip_is_deterministic(tmp_path):
    _source, _video, _config, manifest = _source_and_manifest(tmp_path)
    cache = AnalysisCache(tmp_path / "cache")
    written = cache.write(manifest, [], producer_device="cpu")
    loaded = cache.load(manifest)

    assert written.error is None
    assert loaded.hit
    assert loaded.frames == ()
