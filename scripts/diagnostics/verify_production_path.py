"""Full production-path verification using the configured large-v3-turbo CUDA path.

Traces pipeline progress stages and records measured stage runtime, peak VRAM, classification,
caption count, placement archetype, fallbacks, and export validation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import torch

from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._5_render.export import check_has_audio, validate_exported_video
from magic_hour_subtitles.core.models import (
    LayoutConfig,
    PipelineConfig,
    PipelineDiagnostics,
    StyleConfig,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/production_verification"))
    args = parser.parse_args(argv)
    print("=" * 70)
    print("   GENUINE PRODUCTION-PATH VERIFICATION (large-v3-turbo CUDA FP16)  ")
    print("=" * 70 + "\n")

    input_source = args.input
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "production.mp4"

    video_info = get_video_info(input_source)
    print(f"Input Video: {input_source}")
    print(f"Resolution: {video_info.width}x{video_info.height} @ {video_info.fps:.2f} fps")
    print(f"Duration: {video_info.duration:.2f}s")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        torch.cuda.reset_peak_memory_stats()

    # Per-layer timings
    timestamps: dict[str, float] = {}
    stage_log: list[tuple[str, float]] = []

    peak_vram_bytes = 0

    def progress_callback(stage: str, current: int, total: int):
        nonlocal peak_vram_bytes
        now = time.perf_counter()
        stage_log.append((stage, now))
        if torch.cuda.is_available():
            free, total_mem = torch.cuda.mem_get_info()
            used = total_mem - free
            if used > peak_vram_bytes:
                peak_vram_bytes = used
        if stage not in timestamps:
            timestamps[stage] = now
            print(f"  [STAGE START] {stage:<35} at {now - t_start:.3f}s")

    captured_diagnostics: list[PipelineDiagnostics] = []

    def diag_callback(d: PipelineDiagnostics):
        captured_diagnostics.append(d)

    config = PipelineConfig(
        input_video=str(input_source),
        output_video=str(out_video),
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(position="bottom-center-safe"),
        whisper_model="large-v3-turbo",
        whisper_device="cuda",
        whisper_compute_type="float16",
        auto_classify_content=True,
        smart_placement=True,
        dynamic_captions=True,
        caption_diagnostics=True,
    )

    print("\nExecuting Production Pipeline...")
    t_start = time.perf_counter()
    result_path = run_pipeline(
        config,
        video_info=video_info,
        progress_callback=progress_callback,
        diagnostics_callback=diag_callback,
    )
    t_end = time.perf_counter()
    total_runtime = t_end - t_start

    # Peak VRAM
    peak_vram_mb = peak_vram_bytes / (1024 * 1024) if peak_vram_bytes > 0 else 0.0

    # Post-export validation (Layer 5)
    actual_info = validate_exported_video(result_path, video_info, require_audio=check_has_audio(input_source), duration_tolerance=.5)
    export_val = {
        "is_valid": True,
        "duration_valid": abs(actual_info.duration - video_info.duration) <= 0.5,
        "resolution_valid": (actual_info.width == video_info.width and actual_info.height == video_info.height),
        "has_audio": check_has_audio(result_path),
        "exported_width": actual_info.width,
        "exported_height": actual_info.height,
        "exported_duration": round(actual_info.duration, 2),
    }

    d = captured_diagnostics[0] if captured_diagnostics else None
    if d is None:
        raise RuntimeError("Pipeline completed without diagnostics")
    # Attribute each interval to its latest observed stage, without inventing
    # separate layer timings for stages that combine multiple responsibilities.
    stage_seconds = {}
    marks = [("Startup", t_start), *stage_log, ("Complete", t_end)]
    for (stage, begin), (_, end) in zip(marks, marks[1:]):
        stage_seconds[stage] = stage_seconds.get(stage, 0.) + max(0., end-begin)

    print("\n" + "=" * 70)
    print("   PRODUCTION-PATH VERIFICATION RESULTS")
    print("=" * 70)
    print(f"Output File:           {result_path}")
    print(f"Output Size:           {out_video.stat().st_size:,} bytes")
    print(f"Total Runtime:         {total_runtime:.2f}s")
    print(f"Peak VRAM:             {peak_vram_mb:.1f} MB")
    print(f"Export Valid:          {export_val['is_valid']}")
    print(f"Duration Match:        {export_val['duration_valid']} (src: {video_info.duration:.2f}s, out: {export_val['exported_duration']:.2f}s)")
    print(f"Resolution Match:      {export_val['resolution_valid']} ({export_val['exported_width']}x{export_val['exported_height']})")
    print(f"Audio Stream Present:       {export_val['has_audio']}")
    print("-" * 70)

    if d:
        print(f"Semantic Category:     {d.semantic_category}")
        print(f"Layout Category:       {d.layout_category}")
        print(f"Category Source:       {d.content_category_source}")
        print(f"Content Style Profile: {d.content_style_profile.primary_format.value if d.content_style_profile else 'None'}")
        print(f"Total Words:           {len(d.words)}")
        print(f"Total Captions:        {len(d.caption_plans)}")
        print(f"Placement Source:      {d.placement_source}")
        print(f"Placement Policy:      {d.placement_policy}")
        print(f"Placement Fallback:    {d.placement_fallback_reason or 'None (Optimal placement applied)'}")
        print(f"Occlusion Decisions:   {len(d.occlusion_decisions)}")
        print(f"Subtitle States:       {len(d.subtitle_states)}")
        print(f"Renderer Version:      {d.renderer_mode}")

    print("-" * 70)
    print("Measured intervals by pipeline progress stage:")
    for stage, seconds in stage_seconds.items():
        print(f"  {stage}: {seconds:.2f}s")
    print("=" * 70 + "\n")

    summary_data = {
        "output_video": str(result_path),
        "total_runtime_seconds": round(total_runtime, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "export_validation": export_val,
        "classification": {
            "semantic_category": str(d.semantic_category) if d else None,
            "layout_category": str(d.layout_category) if d else None,
            "category_source": d.content_category_source if d else None,
        },
        "captions": {
            "word_count": len(d.words) if d else 0,
            "caption_count": len(d.caption_plans) if d else 0,
            "subtitle_states": len(d.subtitle_states) if d else 0,
        },
        "placement": {
            "source": d.placement_source if d else None,
            "policy": d.placement_policy if d else None,
            "fallback_reason": d.placement_fallback_reason if d else None,
        },
        "stage_runtime_seconds": {stage: round(seconds, 3) for stage, seconds in stage_seconds.items()},
    }
    summary_path = out_dir / "production_verification_summary.json"
    summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    print(f"Saved structured summary to: {summary_path}")


if __name__ == "__main__":
    main()
