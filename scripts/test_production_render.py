"""Genuine end-to-end production pipeline render validation.

Runs the real pipeline with genuine ASR transcription, Layer 3 creative styling,
Layer 4 layout resolution, Layer 5 rendering/compositing, and Layer 5 post-export validation.
"""

from __future__ import annotations

import time
from pathlib import Path

from src._0_media.ffmpeg import get_video_info, run_ffmpeg
from src._5_render.export import validate_exported_video
from src.core.models import LayoutConfig, PipelineConfig, StyleConfig
from src.pipeline import run_pipeline


def main():
    print("=================================================================")
    print("   GENUINE END-TO-END PRODUCTION PIPELINE RENDER TEST           ")
    print("=================================================================\n")

    input_source = Path("benchmarks/reports/media/v3_montserrat_before_roboto/tom_holland_social_anxiety_01.mp4")
    if not input_source.exists():
        raise FileNotFoundError(f"Source video fixture not found: {input_source}")

    out_dir = Path("outputs/production_render_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    test_input = out_dir / "input_subclip.mp4"
    test_output = out_dir / "output_production.mp4"

    # 1. Create a 5.0 second subclip with speech and audio
    print("[1/3] Preparing 5-second real production subclip from fixture...")
    run_ffmpeg(
        "-y",
        "-ss", "0.0",
        "-t", "5.0",
        "-i", str(input_source),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-c:a", "aac",
        "-b:a", "128k",
        str(test_input),
    )
    src_info = get_video_info(test_input)
    print(f"  -> Input subclip ready: {src_info.width}x{src_info.height} @ {src_info.fps:.2f}fps, {src_info.duration:.2f}s\n")

    # 2. Configure and run genuine production pipeline
    print("[2/3] Running full production pipeline (Speech -> Creative -> Layout -> Layer 5 Render)...")
    config = PipelineConfig(
        input_video=str(test_input),
        output_video=str(test_output),
        style=StyleConfig(style_v3=True),
        layout=LayoutConfig(position="bottom-center-safe"),
        whisper_model="tiny",
        caption_diagnostics=True,
    )

    t0 = time.perf_counter()
    result_path = run_pipeline(config, video_info=src_info)
    elapsed = time.perf_counter() - t0

    print(f"\n[3/3] Pipeline completed in {elapsed:.2f}s! Validating exported artifact...")

    # 3. Validate exported video with Layer 5 export primitives
    validated = validate_exported_video(
        result_path,
        expected_info=src_info,
        duration_tolerance=1.0,
        require_audio=True,
    )

    size_mb = result_path.stat().st_size / (1024.0 * 1024.0)
    print(f"  -> File Exists:        {result_path.exists()}")
    print(f"  -> File Size:          {size_mb:.2f} MB")
    print(f"  -> Dimensions:         {validated.width}x{validated.height}")
    print(f"  -> Duration:           {validated.duration:.2f}s")
    print(f"  -> Audio Stream:       Confirmed Present")
    print(f"  -> Post-Export Check:  PASSED")

    print("\n=================================================================")
    print("   END-TO-END PRODUCTION PIPELINE RENDER SUCCESSFUL!             ")
    print("=================================================================")


if __name__ == "__main__":
    main()
