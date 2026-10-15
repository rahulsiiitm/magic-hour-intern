"""Export validation and media inspection helpers (Layer 5 Render / Export).

Provides pre-export validation, asset-timeline integrity checks, and post-export
video verification using media primitives from Layer 0.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from magic_hour_subtitles._0_media.ffmpeg import _popen_kwargs, get_ffmpeg_exe, get_video_info, get_video_stream_format
from magic_hour_subtitles.core.models import SubtitleState, VideoInfo

# Final exports must play on phones, browsers and social upload pipelines:
# 8-bit 4:2:0 H.264. High 4:4:4 / 10-bit profiles are rejected by many decoders.
PLAYABLE_VIDEO_CODEC = "h264"
PLAYABLE_PIXEL_FORMAT = "yuv420p"


def validate_export_paths(
    source_video: str | Path,
    output_path: str | Path,
) -> tuple[Path, Path]:
    """Validate source and target paths before rendering begins."""
    source = Path(source_video)
    target = Path(output_path)
    if not source.exists():
        raise FileNotFoundError(f"Source video file not found: {source}")
    if source.resolve() == target.resolve():
        raise ValueError("Input and output video paths must be different.")
    target.parent.mkdir(parents=True, exist_ok=True)
    return source, target


def validate_timeline_assets(
    states: list[SubtitleState],
    png_paths: list[Path],
) -> None:
    """Validate that rendered image assets correspond to timeline subtitle states.

    Does not assume states and pngs are identical unless both are provided;
    when both are non-empty, checks that every state has an associated render asset.
    """
    if not states and not png_paths:
        return
    if states and not png_paths:
        raise ValueError(
            f"Timeline contains {len(states)} subtitle states but no rendered PNGs were produced."
        )
    if png_paths and not states:
        raise ValueError(
            f"Produced {len(png_paths)} rendered PNGs but timeline state list is empty."
        )
    if len(states) != len(png_paths):
        raise ValueError(
            f"State count ({len(states)}) does not match rendered asset count ({len(png_paths)})."
        )
    for index, path in enumerate(png_paths):
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError(
                f"Rendered asset at index {index} is missing or empty: {path}"
            )


def check_has_audio(media_path: str | Path) -> bool:
    """Probe whether a media file contains at least one audio stream."""
    exe = get_ffmpeg_exe()
    result = subprocess.run(
        [exe, "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_popen_kwargs(),
    )
    stderr = result.stderr.decode(errors="ignore")
    return bool(re.search(r"Stream #\d+:\d+.*:\s*Audio:", stderr))


def validate_exported_video(
    output_path: str | Path,
    expected_info: VideoInfo | None = None,
    *,
    duration_tolerance: float = 1.0,
    require_audio: bool = False,
    require_playable_format: bool = True,
) -> VideoInfo:
    """Perform post-export validation on the rendered video file.

    Verifies:
      1. File exists on disk and has non-zero size.
      2. Valid media container parseable by FFmpeg.
      3. Dimensions match expected resolution.
      4. Duration is within tolerance of expected duration.
      5. Audio stream is present when required or expected.
      6. Video is broadly playable H.264 yuv420p (unless explicitly disabled
         for intermediate files).

    Returns the probed VideoInfo of the exported file.
    """
    out_file = Path(output_path)
    if not out_file.is_file():
        raise FileNotFoundError(f"Exported video not found at: {out_file}")
    if out_file.stat().st_size == 0:
        raise ValueError(f"Exported video file is zero bytes: {out_file}")

    actual_info = get_video_info(out_file)

    if expected_info is not None:
        if actual_info.width != expected_info.width or actual_info.height != expected_info.height:
            raise ValueError(
                f"Exported video resolution {actual_info.width}x{actual_info.height} "
                f"does not match expected {expected_info.width}x{expected_info.height}"
            )
        if expected_info.duration > 0:
            diff = abs(actual_info.duration - expected_info.duration)
            if diff > duration_tolerance:
                raise ValueError(
                    f"Exported video duration {actual_info.duration:.2f}s differs from "
                    f"expected {expected_info.duration:.2f}s by {diff:.2f}s "
                    f"(tolerance: {duration_tolerance:.2f}s)"
                )

    if require_audio:
        if not check_has_audio(out_file):
            raise ValueError(
                f"Exported video {out_file} has no audio stream, but audio was required."
            )

    if require_playable_format:
        stream = get_video_stream_format(out_file)
        if (stream.codec != PLAYABLE_VIDEO_CODEC or stream.pixel_format != PLAYABLE_PIXEL_FORMAT
                or "4:4:4" in (stream.profile or "") or "10" in (stream.profile or "")):
            raise ValueError(
                f"Exported video {out_file} is {stream.codec} "
                f"({stream.profile or 'unknown profile'}, {stream.pixel_format}); "
                f"final exports must be {PLAYABLE_VIDEO_CODEC} {PLAYABLE_PIXEL_FORMAT} "
                "for broad device playback."
            )

    return actual_info
