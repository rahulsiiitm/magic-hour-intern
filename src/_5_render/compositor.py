"""Video compositor -- stitches subtitle PNGs and overlays onto source (Layer 5 Render / Compositing / Export).

Pipeline:
  1. Render each SubtitleState as a transparent PNG via SubtitleRenderer.
  2. Write a concat demuxer file mapping each PNG to its display duration.
  3. FFmpeg creates an alpha-channel subtitle video from the concat list.
  4. FFmpeg overlays the subtitle video onto the source video (or composites
     behind subjects if depth-occlusion is enabled).

Architectural Audit Note:
Layer 5 dependencies on Layer 3:
1. `src._3_creative.placement.occlusion_policy` (MaskStabilizationStats, TemporalMaskProvider, iter_dense_masks):
   Required for foreground subject segmentation mask extraction during behind-subject compositing.
   Future refactor target: move mask rasterization contract to Layer 4/5 boundary.
2. `src._3_creative.style.style_resolver.resolve_style_behavior`:
   Used to query `allows_behind_subject` and `progressive_reveal` capability flags.
   Future refactor target: pre-resolve capability flags on StyleConfig/RenderPolicy.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable

from src._0_media.ffmpeg import run_ffmpeg
from src.core.models import (
    FrameAnalysis,
    OcclusionDecision,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)
from src._3_creative.placement.occlusion_policy import (
    MaskStabilizationStats,
    TemporalMaskProvider,
    iter_dense_masks,
)
from src._3_creative.style.style_resolver import resolve_style_behavior
from .export import validate_timeline_assets
from .renderer import SubtitleRenderer


def compose(
    source_video: str | Path,
    output_path: str | Path,
    states: list[SubtitleState],
    video_info: VideoInfo,
    style: StyleConfig,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    behind_subject: bool = False,
    frame_analyses: list[FrameAnalysis] | None = None,
    occlusion_decisions: list[OcclusionDecision] | None = None,
    mask_dilate: int = 2,
    mask_blur: int = 5,
    occlusion_diagnostics: bool = False,
) -> Path:
    """Render subtitle states and burn them onto the source video.

    Parameters
    ----------
    source_video:
        Path to the original video file.
    output_path:
        Destination path for the final subtitled video.
    states:
        Ordered list of subtitle states with timing.
    video_info:
        Metadata about the source video.
    style:
        Visual styling configuration.
    progress_callback:
        Optional ``(phase, current, total)`` callback for progress updates.
    """
    source_video = Path(source_video)
    output_path = Path(output_path)
    if source_video.resolve() == output_path.resolve():
        raise ValueError("Input and output video paths must be different.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    states = normalise_timeline(states, video_info.duration)
    style_behavior = resolve_style_behavior(style)
    renderer = SubtitleRenderer(video_info, style)

    with tempfile.TemporaryDirectory(prefix="src_") as tmp_dir, \
         tempfile.TemporaryDirectory(prefix=f".{output_path.stem}_", dir=output_path.parent) as staging_dir:
        tmp = Path(tmp_dir)
        staged_output = Path(staging_dir) / output_path.name

        # Render subtitle PNGs.
        _notify(progress_callback, "Rendering subtitle frames", 0, len(states))
        png_paths: list[Path] = []
        for i, state in enumerate(states):
            png_path = tmp / f"state_{i:05d}.png"
            renderer.render_to_file(state, png_path)
            png_paths.append(png_path)
            _notify(progress_callback, "Rendering subtitle frames", i + 1, len(states))

        if not png_paths:
            # No subtitles -- preserve the source when possible, otherwise
            # convert it so the requested output extension matches its data.
            if source_video.suffix.lower() == output_path.suffix.lower():
                import shutil
                shutil.copy2(str(source_video), str(staged_output))
            else:
                run_ffmpeg(
                    "-y",
                    "-i", str(source_video),
                    "-map", "0:v:0",
                    "-map", "0:a?",
                    "-c:v", "libx264",
                    "-preset", "medium",
                    "-crf", "18",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-map_metadata", "0",
                    str(staged_output),
                )
            staged_output.replace(output_path)
            return output_path

        # Validate asset integrity according to real compositor timeline contract
        validate_timeline_assets(states, png_paths)

        # Write the concat demuxer list.
        concat_path = tmp / "concat.txt"
        _write_concat_file(concat_path, states, png_paths, video_info.duration)

        # Create the subtitle overlay video (PNG codec with alpha).
        overlay_video = tmp / "subtitle_overlay.mkv"
        _notify(progress_callback, "Creating subtitle overlay", 0, 1)

        run_ffmpeg(
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_path),
            "-fps_mode", "vfr",
            "-c:v", "png",
            "-pix_fmt", "rgba",
            str(overlay_video),
        )
        _notify(progress_callback, "Creating subtitle overlay", 1, 1)

        # Final overlay, optionally restoring foreground person pixels.
        _notify(progress_callback, "Compositing final video", 0, 1)
        _compose_final(
            source_video,
            overlay_video,
            staged_output,
            tmp,
            video_info,
            behind_subject=behind_subject and style_behavior.allows_behind_subject,
            frame_analyses=frame_analyses or [],
            occlusion_decisions=occlusion_decisions or [],
            mask_dilate=mask_dilate,
            mask_blur=mask_blur,
            occlusion_diagnostics=occlusion_diagnostics,
            opening_fade_seconds=(
                max(0, style.opening_fade_duration_ms if style.opening_fade_duration_ms is not None else 600) / 1000.0
                if style_behavior.progressive_reveal and style.enable_animation else 0.0
            ),
            render_fps=(
                max(30, round(video_info.fps))
                if style_behavior.progressive_reveal
                else None
            ),
            output_fps=(
                video_info.fps
                if abs(video_info.fps - round(video_info.fps)) > 0.01
                else None
            ),
        )
        _notify(progress_callback, "Compositing final video", 1, 1)
        staged_output.replace(output_path)

    return output_path


def _compose_final(
    source_video: Path,
    overlay_video: Path,
    output_path: Path,
    temp_dir: Path,
    video_info: VideoInfo,
    *,
    behind_subject: bool,
    frame_analyses: list[FrameAnalysis],
    occlusion_decisions: list[OcclusionDecision],
    mask_dilate: int,
    mask_blur: int,
    occlusion_diagnostics: bool = False,
    opening_fade_seconds: float = 0.0,
    render_fps: float | None = None,
    output_fps: float | None = None,
) -> None:
    use_foreground = (
        behind_subject
        and bool(frame_analyses)
        and any(decision.enabled for decision in occlusion_decisions)
    )
    if use_foreground:
        try:
            _compose_behind_subject(
                source_video,
                overlay_video,
                output_path,
                temp_dir,
                video_info,
                frame_analyses,
                occlusion_decisions,
                mask_dilate,
                mask_blur,
                occlusion_diagnostics,
            )
            if occlusion_diagnostics:
                print("OCCLUSION FINAL: mode=behind-subject, fallback_reason=none")
            return
        except Exception as exc:
            print(
                "\nBehind-subject compositing unavailable; "
                f"using normal captions: {exc}"
            )
            if occlusion_diagnostics:
                print(f"OCCLUSION FINAL: mode=fallback, fallback_reason={exc}")
    if opening_fade_seconds > 0 or render_fps is not None:
        _compose_normal(
            source_video,
            overlay_video,
            output_path,
            opening_fade_seconds=opening_fade_seconds,
            render_fps=render_fps,
            output_fps=output_fps,
        )
    else:
        _compose_normal(source_video, overlay_video, output_path)


def _compose_normal(
    source_video: Path,
    overlay_video: Path,
    output_path: Path,
    *,
    opening_fade_seconds: float = 0.0,
    render_fps: float | None = None,
    output_fps: float | None = None,
) -> None:
    # Fade the source picture only. Caption onsets and the audio clock remain
    # untouched, and text can reveal over the opening just as in the reference.
    source = "[0:v:0]"
    preparation = ""
    filters = []
    if render_fps is not None:
        # Fill gaps in screen recordings before applying timed text. Resampling
        # after overlay can move a future subtitle frame back in time.
        filters.append(f"fps={render_fps:g}")
    if opening_fade_seconds > 0:
        filters.append(f"fade=t=in:st=0:d={opening_fade_seconds:.3f}")
    if filters:
        preparation = "[0:v:0]" + ",".join(filters) + "[prepared];"
        source = "[prepared]"
    run_ffmpeg(
        "-y",
        "-i", str(source_video),
        "-i", str(overlay_video),
        "-filter_complex",
        preparation + source + "[1:v:0]overlay=0:0:eof_action=pass:repeatlast=0[vout]",
        "-map", "[vout]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "192k",
        "-map_metadata", "0",
        *(
            ["-fps_mode", "cfr", "-r", f"{output_fps:g}"]
            if output_fps is not None
            else (
                ["-fps_mode", "cfr", "-r", f"{render_fps:g}"]
                if render_fps is not None
                else []
            )
        ),
        str(output_path),
    )


def _compose_behind_subject(
    source_video: Path,
    overlay_video: Path,
    output_path: Path,
    temp_dir: Path,
    video_info: VideoInfo,
    analyses: list[FrameAnalysis],
    decisions: list[OcclusionDecision],
    mask_dilate: int,
    mask_blur: int,
    occlusion_diagnostics: bool,
) -> None:
    from PIL import Image

    provider = TemporalMaskProvider(
        analyses,
        output_width=video_info.width,
        output_height=video_info.height,
        dilate=mask_dilate,
        blur=mask_blur,
    )
    mask_stats = MaskStabilizationStats()
    mask_fps, frame_count, masks = iter_dense_masks(
        provider,
        decisions,
        video_info,
        stats=mask_stats,
    )
    mask_dir = temp_dir / "foreground_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for frame_index, mask in enumerate(masks):
        Image.fromarray(mask, mode="L").save(
            mask_dir / f"mask_{frame_index:06d}.png",
            "PNG",
        )
    if occlusion_diagnostics:
        print(
            "\nOCCLUSION MASKS: "
            f"requested={mask_stats.requested_frames}, "
            f"available={mask_stats.available_frames}, "
            f"temporal_reused={mask_stats.reused_frames}, "
            f"normal_fallback={mask_stats.fallback_frames}, "
            f"malformed={mask_stats.malformed_frames}"
        )

    mask_video = temp_dir / "foreground_mask.mkv"
    run_ffmpeg(
        "-y",
        "-framerate", f"{mask_fps:.6f}",
        "-i", str(mask_dir / "mask_%06d.png"),
        "-frames:v", str(frame_count),
        "-c:v", "ffv1",
        "-pix_fmt", "gray",
        str(mask_video),
    )
    run_ffmpeg(
        "-y",
        "-i", str(source_video),
        "-i", str(overlay_video),
        "-i", str(mask_video),
        "-filter_complex",
        "[0:v:0]split=2[base][foreground];"
        "[base][1:v:0]overlay=0:0:eof_action=pass:repeatlast=0[captioned];"
        "[captioned]format=gbrp[captioned_rgb];"
        "[foreground]format=gbrp[foreground_rgb];"
        "[2:v:0]format=gbrp[mask_rgb];"
        "[captioned_rgb][foreground_rgb][mask_rgb]maskedmerge,"
        "format=yuv420p[vout]",
        "-map", "[vout]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "192k",
        "-map_metadata", "0",
        str(output_path),
    )


def restore_foreground_pixels(original, captioned, mask):
    """Reference alpha formulation used by the FFmpeg masked merge."""
    import numpy as np

    if original.shape != captioned.shape or original.shape[:2] != mask.shape[:2]:
        raise ValueError("Original, captioned frame, and mask dimensions must match.")
    alpha = mask.astype(np.float32) / 255.0
    if alpha.ndim == 2:
        alpha = alpha[:, :, None]
    restored = original.astype(np.float32) * alpha + captioned.astype(np.float32) * (
        1.0 - alpha
    )
    return np.rint(restored).clip(0, 255).astype(np.uint8)


def normalise_timeline(
    states: list[SubtitleState],
    video_duration: float,
) -> list[SubtitleState]:
    """Sort and clamp states into a non-overlapping absolute timeline."""
    if video_duration <= 0:
        return []

    ordered = sorted(states, key=lambda state: state.start)
    normalised: list[SubtitleState] = []

    for index, state in enumerate(ordered):
        start = max(0.0, state.start)
        end = min(video_duration, state.end)

        if index + 1 < len(ordered):
            next_start = max(0.0, ordered[index + 1].start)
            end = min(end, next_start)

        if end <= start:
            continue

        normalised.append(replace(state, start=start, end=end))

    return normalised


# Backward-compatible private name used by existing callers and tests.
_normalise_timeline = normalise_timeline


def _write_concat_file(
    concat_path: Path,
    states: list[SubtitleState],
    png_paths: list[Path],
    video_duration: float,
) -> None:
    """Build the FFmpeg concat demuxer input file.

    Each entry maps a PNG to a duration. Gaps between states (silence)
    are filled with the first state's blank frame (or a transparent frame
    rendered as state index 0 if the first state doesn't start at 0).
    """
    if not png_paths:
        return

    lines: list[str] = []

    blank_path = png_paths[0].parent / "blank.png"
    _ensure_blank(blank_path, png_paths[0])
    cursor = 0.0

    for state, png_path in zip(states, png_paths):
        gap = state.start - cursor
        if gap > 0:
            lines.append(f"file '{_escape_path(blank_path)}'")
            lines.append("option framerate 1000")
            lines.append(f"duration {gap:.6f}")

        duration = state.end - state.start
        lines.append(f"file '{_escape_path(png_path)}'")
        # PNG's default 25 FPS rounds concat timestamps to 40 ms. The MKV
        # overlay supports millisecond timestamps; retain sparse VFR states.
        lines.append("option framerate 1000")
        lines.append(f"duration {duration:.6f}")
        cursor = state.end

    # After the last subtitle, show blank for the remainder of the video
    remaining = video_duration - cursor
    if remaining > 0:
        lines.append(f"file '{_escape_path(blank_path)}'")
        lines.append("option framerate 1000")
        lines.append(f"duration {remaining:.6f}")

    # Concat demuxer requires a trailing entry without duration -- use blank
    lines.append(f"file '{_escape_path(blank_path)}'")
    lines.append("option framerate 1000")

    concat_path.write_text("\n".join(lines), encoding="utf-8")


def _render_blank(blank_path: Path, sample_png: Path) -> None:
    """Create a transparent blank PNG matching the video dimensions."""
    if blank_path.exists():
        return
    from PIL import Image
    # Read sample to get dimensions
    with Image.open(str(sample_png)) as sample:
        w, h = sample.size
    blank = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    blank.save(str(blank_path), "PNG")


def _ensure_blank(blank_path: Path, sample_png: Path) -> None:
    if not blank_path.exists():
        _render_blank(blank_path, sample_png)


def _escape_path(p: Path) -> str:
    """Escape single quotes in paths for the concat demuxer."""
    return str(p).replace("'", "'\\''")


def _notify(
    cb: Callable[[str, int, int], None] | None,
    phase: str,
    current: int,
    total: int,
) -> None:
    if cb is not None:
        cb(phase, current, total)
