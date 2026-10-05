from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from scripts.showcase.create_caption_comparison import (
    _fit_frame,
    _face_count,
    _lagged_correlation,
    _load_config,
    _manual_selections,
    _overlay_difference_score,
    _configured_observations,
    Alignment,
    VideoMetadata,
    determine_alignment,
    discover_outputs,
    format_timestamp,
    render_competitor_grid,
    system_label,
)


def test_output_discovery_is_dynamic_and_magic_hour_first(tmp_path: Path):
    for name in ("source.mp4", "submagic.mp4", "custom_vendor.mp4", "magic_hour.mp4", "veed.mp4", "opusclip.mp4"):
        (tmp_path / name).touch()
    assert [path.name for path in discover_outputs(tmp_path)] == [
        "magic_hour.mp4", "veed.mp4", "opusclip.mp4", "submagic.mp4", "custom_vendor.mp4",
    ]


def test_labels_and_timestamps_are_stable():
    assert system_label(Path("magic_hour.mp4")) == "MAGIC HOUR"
    assert system_label(Path("some-new-vendor.mp4")) == "SOME NEW VENDOR"
    assert format_timestamp(18.42) == "00:18.420"
    assert format_timestamp(18.42, filename=True) == "00-18-420"


def test_positive_alignment_lag_means_candidate_content_is_later():
    reference = np.zeros(200, dtype=np.float32)
    reference[30:36] = [1, 2, 4, 4, 2, 1]
    candidate = np.zeros(200, dtype=np.float32)
    candidate[45:51] = [1, 2, 4, 4, 2, 1]
    scores = [(_lagged_correlation(reference, candidate, lag), lag) for lag in range(-30, 31)]
    assert max(scores)[1] == 15


def test_letterbox_preserves_aspect_ratio_without_crop():
    frame = np.full((100, 200, 3), 255, np.uint8)
    result = _fit_frame(frame, 300, 300)
    assert result.shape == (300, 300, 3)
    white_pixels = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) == 255
    ys, xs = np.where(white_pixels)
    assert xs.min() == 0 and xs.max() == 299
    assert ys.min() == 75 and ys.max() == 224


def test_overlay_difference_detects_added_caption_but_not_letterboxing():
    source = np.full((90, 160, 3), 80, np.uint8)
    rendered = _fit_frame(source, 160, 200)
    assert _overlay_difference_score(source, rendered) == 0.0
    cv2.putText(rendered, "CAPTION", (34, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    assert (_overlay_difference_score(source, rendered) or 0) > 0.2


def test_yunet_face_detector_is_available_without_haar_fallback():
    blank = np.zeros((180, 320, 3), np.uint8)
    assert _face_count(blank) == 0


def test_audio_less_alignment_uses_measured_visual_offset():
    source_meta = VideoMetadata("source.mp4", 10.0, 30.0, 320, 180, 300, False)
    output_meta = VideoMetadata("vendor.mp4", 10.0, 30.0, 320, 180, 300, False)
    with patch("scripts.showcase.create_caption_comparison.align_visual", return_value=(0.12, 0.91)):
        result = determine_alignment(
            Path("source.mp4"), Path("vendor.mp4"), source_meta, output_meta,
        )
    assert result.offset_seconds == 0.12
    assert result.method == "visual_content_band_similarity"
    assert result.confidence == 0.91
    assert result.status == "warning"


def test_duration_mismatch_expands_alignment_search_window():
    source_meta = VideoMetadata("source.mp4", 119.645, 30.0, 320, 180, 3589, True)
    output_meta = VideoMetadata("vendor.mp4", 106.967, 30.0, 320, 180, 3209, True)
    with patch(
        "scripts.showcase.create_caption_comparison.align_audio",
        return_value=(-9.14, 0.916),
    ) as align_audio_mock:
        result = determine_alignment(
            Path("source.mp4"), Path("vendor.mp4"), source_meta, output_meta,
        )

    assert result.offset_seconds == -9.14
    assert result.method == "audio_envelope_cross_correlation"
    assert align_audio_mock.call_args.kwargs["max_offset_seconds"] == pytest.approx(13.678)


def test_manual_timestamp_validation_and_order():
    values = _manual_selections([4.2, 1.5], duration=5.0)
    assert [item["timestamp"] for item in values] == [4.2, 1.5]
    assert all(item["selection_reason"] == ["manual_override"] for item in values)
    with pytest.raises(ValueError, match="outside source duration"):
        _manual_selections([5.0], duration=5.0)


def test_config_validation(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"case": {"timestamps": [1.0]}}), encoding="utf-8")
    assert _load_config(path)["case"]["timestamps"] == [1.0]
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        _load_config(path)


def test_configured_observations_are_timestamp_exact_and_validated():
    configured = {"observations": {"4.2": ["Subject occupies the right side."]}}
    assert _configured_observations(configured, 4.2) == ["Subject occupies the right side."]
    assert _configured_observations(configured, 4.3) == []
    with pytest.raises(ValueError, match="list of non-empty strings"):
        _configured_observations({"observations": {"4.2": "not-a-list"}}, 4.2)


def test_competitor_grid_uses_explicit_stems_and_marks_missing(tmp_path: Path):
    veed = tmp_path / "veed.mp4"
    veed.touch()
    alignment = Alignment("VEED", 0.0, "test", 1.0, "aligned", 0.0, [])
    frame = np.full((180, 320, 3), 120, np.uint8)
    output = tmp_path / "grid.png"
    with patch("scripts.showcase.create_caption_comparison.read_frame", return_value=frame):
        render_competitor_grid("case", 1, 1, 1.0, [veed], {veed.name: alignment}, output)
    rendered = cv2.imread(str(output))
    assert rendered is not None
    assert rendered.shape[1] > 2000
