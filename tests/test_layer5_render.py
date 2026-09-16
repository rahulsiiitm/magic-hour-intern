"""Unit tests for Layer 5: Rendering, Compositing, and Export."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from src._5_render import (
    SubtitleRenderer,
    compose,
    normalise_timeline,
    restore_foreground_pixels,
    validate_export_paths,
    validate_exported_video,
    validate_timeline_assets,
)
from src._5_render.compositor import (
    _compose_final,
    _compose_normal,
    _normalise_timeline,
    _write_concat_file,
)
from src.core.models import (
    RenderedWord,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)


class TestLayer5Exports:
    def test_layer5_direct_exports(self):
        assert callable(compose)
        assert callable(normalise_timeline)
        assert callable(restore_foreground_pixels)
        assert callable(validate_exported_video)
        assert SubtitleRenderer is not None

    def test_layer0_compatibility_shim(self):
        from src._0_media.compositor import (
            compose as shim_compose,
            normalise_timeline as shim_norm,
            restore_foreground_pixels as shim_restore,
        )
        assert shim_compose is compose
        assert shim_norm is normalise_timeline
        assert shim_restore is restore_foreground_pixels

    def test_legacy_root_alias(self):
        import src.compositor as legacy
        assert legacy.compose is compose
        assert legacy.normalise_timeline is normalise_timeline


class TestTimelineNormalisation:
    def test_clamps_to_video_duration(self):
        states = [
            SubtitleState([], start=1.0, end=15.0),
        ]
        norm = normalise_timeline(states, video_duration=10.0)
        assert len(norm) == 1
        assert norm[0].start == 1.0
        assert norm[0].end == 10.0

    def test_clamps_negative_start(self):
        states = [
            SubtitleState([], start=-2.0, end=3.0),
        ]
        norm = normalise_timeline(states, video_duration=10.0)
        assert len(norm) == 1
        assert norm[0].start == 0.0
        assert norm[0].end == 3.0

    def test_resolves_overlapping_states(self):
        states = [
            SubtitleState([], start=1.0, end=5.0),
            SubtitleState([], start=3.0, end=7.0),
        ]
        norm = normalise_timeline(states, video_duration=10.0)
        assert len(norm) == 2
        assert norm[0].start == 1.0
        assert norm[0].end == 3.0
        assert norm[1].start == 3.0
        assert norm[1].end == 7.0

    def test_removes_zero_or_inverted_duration(self):
        states = [
            SubtitleState([], start=4.0, end=4.0),
            SubtitleState([], start=5.0, end=2.0),
            SubtitleState([], start=1.0, end=3.0),
        ]
        norm = normalise_timeline(states, video_duration=10.0)
        assert len(norm) == 1
        assert norm[0].start == 1.0
        assert norm[0].end == 3.0

    def test_zero_duration_video_returns_empty(self):
        states = [SubtitleState([], start=0.0, end=5.0)]
        assert normalise_timeline(states, video_duration=0.0) == []


class TestRestoreForegroundPixels:
    def test_exact_alpha_blending(self):
        original = np.full((10, 10, 3), 200, dtype=np.uint8)
        captioned = np.full((10, 10, 3), 50, dtype=np.uint8)
        mask = np.full((10, 10), 255, dtype=np.uint8)  # 100% foreground -> keep original
        restored = restore_foreground_pixels(original, captioned, mask)
        assert np.array_equal(restored, original)

        mask_zero = np.zeros((10, 10), dtype=np.uint8)  # 0% foreground -> keep captioned
        restored_zero = restore_foreground_pixels(original, captioned, mask_zero)
        assert np.array_equal(restored_zero, captioned)

    def test_shape_mismatch_raises(self):
        original = np.zeros((10, 10, 3), dtype=np.uint8)
        captioned = np.zeros((12, 10, 3), dtype=np.uint8)
        mask = np.zeros((10, 10), dtype=np.uint8)
        with pytest.raises(ValueError, match="dimensions must match"):
            restore_foreground_pixels(original, captioned, mask)


class TestExportValidation:
    def test_validate_export_paths_same_raises(self, tmp_path):
        vid = tmp_path / "same.mp4"
        vid.touch()
        with pytest.raises(ValueError, match="must be different"):
            validate_export_paths(vid, vid)

    def test_validate_export_paths_missing_source_raises(self, tmp_path):
        source = tmp_path / "missing.mp4"
        target = tmp_path / "target.mp4"
        with pytest.raises(FileNotFoundError):
            validate_export_paths(source, target)

    def test_validate_export_paths_creates_parent_dir(self, tmp_path):
        source = tmp_path / "source.mp4"
        source.touch()
        target = tmp_path / "nested" / "dir" / "out.mp4"
        s, t = validate_export_paths(source, target)
        assert t.parent.exists()

    def test_validate_timeline_assets_mismatch(self, tmp_path):
        states = [SubtitleState([], 0.0, 1.0), SubtitleState([], 1.0, 2.0)]
        png1 = tmp_path / "state_000.png"
        png1.write_bytes(b"content")
        with pytest.raises(ValueError, match="count.*does not match"):
            validate_timeline_assets(states, [png1])

    def test_validate_exported_video_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            validate_exported_video(tmp_path / "non_existent.mp4")

    def test_validate_exported_video_empty_raises(self, tmp_path):
        empty = tmp_path / "empty.mp4"
        empty.touch()
        with pytest.raises(ValueError, match="zero bytes"):
            validate_exported_video(empty)


from src._3_creative.style.styles import get_bundled_font_path


class TestRendererDirect:
    def test_empty_words_returns_blank_canvas(self):
        video = VideoInfo(width=640, height=360, fps=30.0, duration=5.0)
        font_path = str(get_bundled_font_path("Montserrat/static/Montserrat-Bold.ttf"))
        style = StyleConfig(font_path=font_path, font_size=36)
        renderer = SubtitleRenderer(video, style)
        state = SubtitleState(rendered_words=[], start=0.0, end=1.0)
        img = renderer.render(state)
        assert img.size == (640, 360)
        assert img.mode == "RGBA"
        # Canvas should be entirely transparent
        assert img.getextrema() == ((0, 0), (0, 0), (0, 0), (0, 0))

    def test_renders_text_with_alpha(self):
        video = VideoInfo(width=640, height=360, fps=30.0, duration=5.0)
        font_path = str(get_bundled_font_path("Montserrat/static/Montserrat-Bold.ttf"))
        style = StyleConfig(font_path=font_path, font_size=36)
        renderer = SubtitleRenderer(video, style)
        words = [RenderedWord(text="Hello", x=320, y=180)]
        state = SubtitleState(rendered_words=words, start=0.0, end=1.0)
        img = renderer.render(state)
        assert img.size == (640, 360)
        assert img.mode == "RGBA"
        # Alpha channel must contain non-zero values
        extrema = img.getextrema()
        assert extrema[3][1] > 0
