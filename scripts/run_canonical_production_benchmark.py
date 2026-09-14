"""Canonical Production Benchmark Pass Runner.

Executes the frozen canonical production configuration across 6 representative real videos:
1. product / tech: asus_product_tech.mp4
2. podcast / interview: podcast_interview_01.webm
3. talking head / educational: talking_head_explainer_01.webm
4. social entertainment: social_reaction_01.webm
5. cinematic / story: talking_head_personal_story_01.webm
6. difficult edge case: tom_holland_social_anxiety_01.mp4

Also runs a literal bare CLI invocation on social_reaction_01.webm to verify
the real default entry point outside mocked regression tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Reconfigure stdout/stderr for Windows console UTF-8 safety
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles.ffmpeg import get_video_info, run_ffmpeg
from magic_hour_subtitles.models import LayoutConfig, PipelineConfig, PipelineDiagnostics, StyleConfig
from magic_hour_subtitles.pipeline import run_pipeline

OUTPUT_DIR = REPO_ROOT / "outputs" / "canonical_benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = OUTPUT_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARK_VIDEOS = [
    {
        "key": "product_tech",
        "name": "asus_product_tech.mp4",
        "path": REPO_ROOT / "benchmarks" / "inputs" / "asus_product_tech.mp4",
        "genre": "product / tech",
        "notes": "Vertical 9:16 portrait, single speaker demonstrating dual-screen laptop",
    },
    {
        "key": "podcast_interview",
        "name": "podcast_interview_01.webm",
        "path": REPO_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "podcast_interview_01.webm",
        "genre": "podcast / interview",
        "notes": "Landscape 16:9 two-speaker podcast interview, turn-taking speech",
    },
    {
        "key": "talking_head_explainer",
        "name": "talking_head_explainer_01.webm",
        "path": REPO_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "talking_head_explainer_01.webm",
        "genre": "talking head / educational",
        "notes": "Vertical talking head educational/explainer content with motion",
    },
    {
        "key": "social_reaction",
        "name": "social_reaction_01.webm",
        "path": REPO_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "social_reaction_01.webm",
        "genre": "social entertainment",
        "notes": "High-energy reaction video with expressive pauses and laughter",
    },
    {
        "key": "cinematic_story",
        "name": "talking_head_personal_story_01.webm",
        "path": REPO_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "talking_head_personal_story_01.webm",
        "genre": "cinematic / story",
        "notes": "1080p widescreen cinematic narrative, deliberate pacing and lighting",
    },
    {
        "key": "tom_holland_edge_case",
        "name": "tom_holland_social_anxiety_01.mp4",
        "path": REPO_ROOT / "benchmarks" / "inputs" / "tom_holland_social_anxiety_01.mp4",
        "genre": "difficult edge case",
        "notes": "Non-standard 1886x1060 @ 25.9fps, fast British colloquial speech, scene cuts",
    },
]


class TimingProgressCallback:
    """Lightweight stage timer tracking major pipeline phases."""

    def __init__(self):
        self.stage_starts: dict[str, float] = {}
        self.stage_durations: dict[str, float] = {}
        self.total_start = time.perf_counter()

    def __call__(self, phase: str, current: int, total: int) -> None:
        now = time.perf_counter()
        if phase not in self.stage_starts:
            self.stage_starts[phase] = now

        if current >= total and total > 0:
            start = self.stage_starts.get(phase, now)
            self.stage_durations[phase] = round(now - start, 2)
            print(f"  [{phase}] completed in {self.stage_durations[phase]:.2f}s")
        elif current == 0 and total == 1:
            print(f"  [{phase}] started...")


def extract_sample_frames(video_path: Path, output_prefix: str, timestamps: list[float]) -> list[str]:
    """Extract sample frames at specific timestamps using ffmpeg."""
    extracted = []
    for ts in timestamps:
        frame_name = f"{output_prefix}_{ts:.1f}s.jpg"
        out_frame = FRAMES_DIR / frame_name
        cmd = [
            "-ss", f"{ts:.2f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            "-y", str(out_frame),
        ]
        try:
            run_ffmpeg(cmd, timeout=30)
            if out_frame.exists() and out_frame.stat().st_size > 0:
                extracted.append(str(out_frame))
        except Exception as e:
            print(f"Warning: could not extract frame at {ts}s: {e}")
    return extracted


def run_bare_cli_test(input_video: Path) -> dict[str, Any]:
    """Execute a literal bare CLI invocation to verify real default entry point."""
    output_video = OUTPUT_DIR / f"bare_cli_{input_video.stem}.mp4"
    if output_video.exists():
        output_video.unlink()

    cmd = [
        sys.executable,
        "-m", "magic_hour_subtitles",
        str(input_video),
        "-o", str(output_video),
    ]
    print(f"\n==================================================================")
    print(f"RUNNING BARE CLI INVOCATION: {' '.join(cmd)}")
    print(f"==================================================================")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - t0

    success = (proc.returncode == 0) and output_video.exists() and output_video.stat().st_size > 0
    info_out = None
    if success:
        try:
            info_out = get_video_info(output_video)
        except Exception:
            pass

    return {
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "elapsed_seconds": round(elapsed, 2),
        "stdout_tail": proc.stdout[-1500:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-1500:] if proc.stderr else "",
        "output_exists": output_video.exists(),
        "output_size_bytes": output_video.stat().st_size if output_video.exists() else 0,
        "output_resolution": f"{info_out.width}x{info_out.height}" if info_out else None,
        "output_fps": round(info_out.fps, 2) if info_out else None,
        "output_duration": round(info_out.duration, 2) if info_out else None,
    }


def run_benchmark_video(video_meta: dict[str, Any]) -> dict[str, Any]:
    """Run one video through canonical production configuration and record full diagnostics."""
    key = video_meta["key"]
    input_path = video_meta["path"]
    output_path = OUTPUT_DIR / f"{key}_canonical.mp4"

    print(f"\n==================================================================")
    print(f"BENCHMARK: {video_meta['name']} ({video_meta['genre']})")
    print(f"Path: {input_path}")
    print(f"Notes: {video_meta['notes']}")
    print(f"==================================================================")

    info_in = get_video_info(input_path)
    is_portrait = info_in.height > info_in.width
    ar_label = "9:16 portrait" if is_portrait else "16:9 landscape"

    print(f"Input: {info_in.width}x{info_in.height} ({ar_label}) @ {info_in.fps:.2f}fps, {info_in.duration:.2f}s")

    timer_cb = TimingProgressCallback()
    captured_diagnostics: list[PipelineDiagnostics] = []

    config = PipelineConfig(
        input_video=input_path,
        output_video=output_path,
        style=StyleConfig(style_v3=True),
        layout=LayoutConfig(position="bottom-center-safe"),
        style_v3=True,
        dynamic_captions=True,
        auto_classify_content=True,
        ai_creative=True,
        ai_vision=True,
        caption_diagnostics=True,
        export_srt=True,
    )

    t_start = time.perf_counter()
    run_pipeline(
        config,
        video_info=info_in,
        progress_callback=timer_cb,
        diagnostics_callback=captured_diagnostics.append,
    )
    total_elapsed = round(time.perf_counter() - t_start, 2)

    diag = captured_diagnostics[0] if captured_diagnostics else None

    # Output integrity verification
    out_exists = output_path.exists() and output_path.stat().st_size > 0
    info_out = get_video_info(output_path) if out_exists else None
    integrity_ok = False
    if info_out:
        integrity_ok = (
            info_out.width == info_in.width
            and info_out.height == info_in.height
            and abs(info_out.fps - info_in.fps) < 0.2
            and abs(info_out.duration - info_in.duration) < 0.8
        )

    # Inspect anchors used
    anchors_used = sorted({p.placement.name for p in diag.placement_plans}) if diag else []
    forbidden_violations = [a for a in anchors_used if a in ("top", "upper", "top-center", "top-left", "top-right")]

    # Sample timestamps for visual inspection
    timestamps = []
    if diag and diag.caption_plans:
        total_plans = len(diag.caption_plans)
        indices = [
            0,
            total_plans // 4,
            total_plans // 2,
            min(total_plans - 1, (3 * total_plans) // 4),
        ]
        timestamps = sorted({
            round((diag.caption_plans[i].caption.start + diag.caption_plans[i].caption.end) / 2, 1)
            for i in indices
        })
    elif info_in.duration > 4:
        timestamps = [2.0, round(info_in.duration / 2, 1), round(info_in.duration - 2.0, 1)]

    sample_frames = extract_sample_frames(output_path, key, timestamps) if out_exists else []

    # Creative planning info
    creative_info = diag.creative_diagnostics.get("contextual", {}) if diag else {}
    creative_status = creative_info.get("status", "unknown")
    val_applied = creative_info.get("validation", {}).get("applied", [])
    if isinstance(val_applied, list) and (val_applied or "validation" in creative_info):
        creative_accepted = len(val_applied)
    elif "applied_count" in creative_info:
        creative_accepted = creative_info["applied_count"]
    else:
        creative_accepted = len(creative_info.get("treatments", [])) if "treatments" in creative_info else 0
    creative_error = creative_info.get("error")

    # Font pair
    normal_font = Path(diag.resolved_style.font_path).name if diag and diag.resolved_style.font_path else "default"
    hero_font = Path(diag.resolved_style.editorial_font_path).name if diag and diag.resolved_style.editorial_font_path else normal_font

    result = {
        "key": key,
        "name": video_meta["name"],
        "genre": video_meta["genre"],
        "notes": video_meta["notes"],
        "input_resolution": f"{info_in.width}x{info_in.height}",
        "aspect_ratio": ar_label,
        "duration_seconds": round(info_in.duration, 2),
        "fps": round(info_in.fps, 2),
        "total_runtime_seconds": total_elapsed,
        "stage_timings": timer_cb.stage_durations,
        "classification": {
            "transcript_category": diag.transcript_classification.genre.value if diag and diag.transcript_classification else None,
            "transcript_confidence": round(diag.transcript_classification.confidence, 3) if diag and diag.transcript_classification else None,
            "visual_category": diag.visual_classification.genre.value if diag and diag.visual_classification else None,
            "visual_confidence": round(diag.visual_classification.confidence, 3) if diag and diag.visual_classification else None,
            "final_category": diag.content_classification.category.value if diag and diag.content_classification else None,
            "final_confidence": round(diag.content_classification.confidence, 3) if diag and diag.content_classification else None,
        },
        "styling": {
            "style_profile": diag.style_profile.style_family.value if diag and diag.style_profile else None,
            "normal_font": normal_font,
            "hero_font": hero_font,
            "caption_style_preset": diag.caption_style_preset,
            "composition_policy": diag.composition_policy,
        },
        "creative_planning": {
            "enabled": config.ai_creative,
            "status": creative_status,
            "accepted_treatments": creative_accepted,
            "error_or_fallback_reason": creative_error,
            "elapsed_seconds": creative_info.get("elapsed_seconds"),
        },
        "placement": {
            "anchors_used": anchors_used,
            "forbidden_placement_violations": forbidden_violations,
            "placement_source": diag.placement_source if diag else None,
            "smart_placement_auto_enabled": diag.smart_placement_auto_enabled if diag else False,
        },
        "caption_stats": {
            "word_count": len(diag.words) if diag else 0,
            "caption_count": len(diag.caption_plans) if diag else 0,
            "state_count": len(diag.subtitle_states) if diag else 0,
        },
        "output_integrity": {
            "output_exists": out_exists,
            "output_size_bytes": output_path.stat().st_size if out_exists else 0,
            "output_resolution": f"{info_out.width}x{info_out.height}" if info_out else None,
            "output_fps": round(info_out.fps, 2) if info_out else None,
            "output_duration": round(info_out.duration, 2) if info_out else None,
            "integrity_passed": integrity_ok,
        },
        "sample_frames": sample_frames,
    }

    print(f"\n--- COMPLETED {key} in {total_elapsed:.1f}s ---")
    print(f"Category: {result['classification']['final_category']} (conf={result['classification']['final_confidence']})")
    print(f"Style: {result['styling']['style_profile']} | Fonts: {normal_font} / {hero_font}")
    print(f"Creative: {creative_status} (err: {creative_error})")
    print(f"Placement: {anchors_used} (violations: {len(forbidden_violations)})")
    print(f"Output Integrity: {'PASSED' if integrity_ok else 'FAILED'}")
    return result


def main_benchmark():
    print("==================================================================")
    print("STARTING CANONICAL PRODUCTION BENCHMARK PASS")
    print("Configuration: deterministic V3 baseline -> Creative Planning V2 overlay -> strict validation/fallback -> V3 renderer")
    print("==================================================================")

    results = []

    # 1. Bare CLI test on social_reaction_01.webm
    bare_cli_input = BENCHMARK_VIDEOS[3]["path"]
    bare_cli_res = run_bare_cli_test(bare_cli_input)

    # 2. Canonical production runs on all 6 videos
    for video_meta in BENCHMARK_VIDEOS:
        try:
            res = run_benchmark_video(video_meta)
            results.append(res)
        except Exception as exc:
            print(f"\nERROR RUNNING {video_meta['key']}: {exc}")
            import traceback
            traceback.print_exc()
            results.append({
                "key": video_meta["key"],
                "name": video_meta["name"],
                "error": str(exc),
            })

    # Save complete summary JSON
    summary_path = OUTPUT_DIR / "benchmark_summary.json"
    summary_data = {
        "benchmark_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bare_cli_test": bare_cli_res,
        "benchmark_runs": results,
    }
    summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    print(f"\nAll benchmark results saved to {summary_path}")


if __name__ == "__main__":
    main_benchmark()
