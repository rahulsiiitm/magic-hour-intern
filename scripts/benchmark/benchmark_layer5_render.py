"""Benchmark for Layer 5: Rendering, Compositing, and Export.

Measures:
  1. Renderer-only throughput: SubtitleRenderer.render() frame latency (mean, p50, p95)
     and throughput (frames/sec) across representative caption states.
  2. Small end-to-end compositing & export path: compose() execution with real FFmpeg
     overlay generation and post-export verification (existence, resolution, duration,
     audio preservation).
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import get_bundled_font_path
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._5_render import (
    SubtitleRenderer,
    compose,
    validate_exported_video,
)
from magic_hour_subtitles.core.models import (
    FontRole,
    RenderedWord,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)


def benchmark_renderer_throughput(
    video_info: VideoInfo,
    style: StyleConfig,
    iterations: int = 150,
) -> dict[str, float]:
    """Benchmark raw SubtitleRenderer frame rendering performance."""
    renderer = SubtitleRenderer(video_info, style)

    # Construct representative subtitle states:
    # State 1: single short word
    state_short = SubtitleState(
        rendered_words=[RenderedWord(text="IMPACT", x=360, y=1000, font_role=FontRole.PRIMARY)],
        start=0.0,
        end=0.5,
    )
    # State 2: multi-word with highlight
    state_multi = SubtitleState(
        rendered_words=[
            RenderedWord(text="CREATIVE", x=240, y=1000, font_role=FontRole.PRIMARY),
            RenderedWord(text="MOTION", x=360, y=1000, font_role=FontRole.HIGHLIGHT, is_current=True),
            RenderedWord(text="DESIGN", x=480, y=1000, font_role=FontRole.PRIMARY),
        ],
        start=0.5,
        end=1.2,
    )
    # State 3: dense sentence
    state_dense = SubtitleState(
        rendered_words=[
            RenderedWord(text="EVERY", x=180, y=980, font_role=FontRole.PRIMARY),
            RenderedWord(text="FRAME", x=280, y=980, font_role=FontRole.PRIMARY),
            RenderedWord(text="TELLS", x=370, y=980, font_role=FontRole.PRIMARY),
            RenderedWord(text="A", x=440, y=980, font_role=FontRole.PRIMARY),
            RenderedWord(text="DYNAMIC", x=300, y=1040, font_role=FontRole.HIGHLIGHT, is_current=True),
            RenderedWord(text="STORY", x=430, y=1040, font_role=FontRole.PRIMARY),
        ],
        start=1.2,
        end=2.0,
    )

    states = [state_short, state_multi, state_dense]

    # Warmup
    for state in states:
        _ = renderer.render(state)

    latencies_ms: list[float] = []
    t_start = time.perf_counter()

    for i in range(iterations):
        state = states[i % len(states)]
        frame_start = time.perf_counter()
        img = renderer.render(state)
        frame_end = time.perf_counter()
        latencies_ms.append((frame_end - frame_start) * 1000.0)

    total_time_s = time.perf_counter() - t_start
    throughput_fps = iterations / total_time_s

    return {
        "iterations": float(iterations),
        "total_time_s": total_time_s,
        "throughput_fps": throughput_fps,
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "p50_latency_ms": float(np.percentile(latencies_ms, 50)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "min_latency_ms": float(np.min(latencies_ms)),
        "max_latency_ms": float(np.max(latencies_ms)),
    }


def benchmark_end_to_end_compositor(
    video_info: VideoInfo,
    style: StyleConfig,
) -> dict[str, float | str | bool]:
    """Benchmark end-to-end compose() export path with synthetic video and audio."""
    with tempfile.TemporaryDirectory(prefix="bmark_l5_") as tmp_dir:
        tmp = Path(tmp_dir)
        source_clip = tmp / "synthetic_source.mp4"
        output_clip = tmp / "composed_output.mp4"

        # 1. Create a 2.0s 720x1280 30fps clip with audio using FFmpeg lavfi
        run_ffmpeg(
            "-y",
            "-f", "lavfi", "-i", f"testsrc=duration={video_info.duration}:size={video_info.width}x{video_info.height}:rate={int(video_info.fps)}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={video_info.duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(source_clip),
        )

        # 2. Build representative subtitle states
        states = [
            SubtitleState(
                rendered_words=[
                    RenderedWord(text="HELLO", x=300, y=950, font_role=FontRole.PRIMARY),
                    RenderedWord(text="WORLD", x=440, y=950, font_role=FontRole.HIGHLIGHT, is_current=True),
                ],
                start=0.2,
                end=1.1,
            ),
            SubtitleState(
                rendered_words=[
                    RenderedWord(text="LAYER", x=320, y=950, font_role=FontRole.PRIMARY),
                    RenderedWord(text="FIVE", x=420, y=950, font_role=FontRole.HIGHLIGHT, is_current=True),
                ],
                start=1.2,
                end=1.9,
            ),
        ]

        # 3. Time compose() execution
        t0 = time.perf_counter()
        result_path = compose(
            source_video=source_clip,
            output_path=output_clip,
            states=states,
            video_info=video_info,
            style=style,
        )
        elapsed_s = time.perf_counter() - t0

        # 4. Post-export validation using media primitives
        validated_info = validate_exported_video(
            result_path,
            expected_info=video_info,
            duration_tolerance=0.5,
            require_audio=True,
        )

        file_size_kb = result_path.stat().st_size / 1024.0
        realtime_factor = video_info.duration / elapsed_s

        return {
            "elapsed_s": elapsed_s,
            "realtime_factor": realtime_factor,
            "file_size_kb": file_size_kb,
            "output_resolution": f"{validated_info.width}x{validated_info.height}",
            "output_duration": validated_info.duration,
            "audio_preserved": True,
            "validation_passed": True,
        }


def main():
    print("=================================================================")
    print("   LAYER 5: RENDERING, COMPOSITING & EXPORT BENCHMARK           ")
    print("=================================================================\n")

    video_info = VideoInfo(width=720, height=1280, fps=30.0, duration=2.0)
    font_path = str(get_bundled_font_path("Montserrat/static/Montserrat-Bold.ttf"))
    style = StyleConfig(
        font_path=font_path,
        font_size=42,
        outline_width=4,
        shadow_offset=3,
        shadow_alpha=160,
        caption_style_mode=CaptionStyleMode.DYNAMIC,
    )

    # 1. Renderer throughput
    print("[1/2] Benchmarking SubtitleRenderer throughput (150 frames)...")
    render_stats = benchmark_renderer_throughput(video_info, style, iterations=150)
    print(f"  -> Total Frames:     {int(render_stats['iterations'])}")
    print(f"  -> Total Time:       {render_stats['total_time_s']:.3f} s")
    print(f"  -> Throughput:       {render_stats['throughput_fps']:.1f} fps")
    print(f"  -> Mean Latency:     {render_stats['mean_latency_ms']:.2f} ms / frame")
    print(f"  -> Median (P50):     {render_stats['p50_latency_ms']:.2f} ms / frame")
    print(f"  -> P95 Latency:      {render_stats['p95_latency_ms']:.2f} ms / frame")
    print(f"  -> Min / Max:        {render_stats['min_latency_ms']:.2f} ms / {render_stats['max_latency_ms']:.2f} ms\n")

    # 2. End-to-end compositing & export
    print("[2/2] Benchmarking End-to-End compose() and export validation...")
    comp_stats = benchmark_end_to_end_compositor(video_info, style)
    print(f"  -> Export Time:      {comp_stats['elapsed_s']:.3f} s")
    print(f"  -> Realtime Factor:  {comp_stats['realtime_factor']:.2f}x")
    print(f"  -> Output File Size: {comp_stats['file_size_kb']:.1f} KB")
    print(f"  -> Output Format:    {comp_stats['output_resolution']} @ {comp_stats['output_duration']:.2f}s")
    print(f"  -> Audio Preserved:  {comp_stats['audio_preserved']}")
    print(f"  -> Post-Export Check:PASSED\n")

    print("=================================================================")
    print("   ALL BENCHMARKS & VALIDATIONS COMPLETED SUCCESSFULLY!         ")
    print("=================================================================")


if __name__ == "__main__":
    main()
