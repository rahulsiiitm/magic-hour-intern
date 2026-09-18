"""Render actual captioned videos and side-by-side comparisons for Podcast Placement V2.

Renders:
1. tom_holland_social_anxiety_01.mp4 (Speaker-Relative V2 + Montserrat/Allura vs Fixed Bottom)
2. smriti_mandhana_emotions_interview_clip.mp4 (Speaker-Relative V2 + Montserrat/Allura vs Fixed Bottom)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

import cv2
import numpy as np

from src._0_media import get_video_info
from src._0_media.ffmpeg import run_ffmpeg
from src.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FrameAnalysis,
    LayoutConfig,
    StyleConfig,
    Tone,
    VideoInfo,
    VisionConfig,
    Word,
)
from src._1_understanding.vision import VisionAnalyzer
from src._2_speech.caption_chunker import chunk_words
from src._3_creative.placement.podcast_placement import (
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
)
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.typography.typography import resolve_font_pair
from src._4_layout.layout import LayoutEngine
from src._5_render.compositor import compose


CACHE_DIR = Path(".cache/vision_analyses")


def get_cached_vision_analyses(video_path: Path, video_info: VideoInfo, fps: float = 2.0) -> list[FrameAnalysis]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = f"{video_path.stem}_{video_info.width}x{video_info.height}_{fps}fps.pkl"
    cache_file = CACHE_DIR / cache_key

    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass

    print(f"Running vision analysis on {video_path.name} at {fps} fps...")
    analyzer = VisionAnalyzer(VisionConfig(analysis_fps=fps, face_detection=True))
    analyses = analyzer.analyze(str(video_path), video_info)

    try:
        with open(cache_file, "wb") as f:
            pickle.dump(analyses, f)
    except Exception:
        pass

    return analyses


def create_side_by_side_video(
    left_path: Path,
    right_path: Path,
    output_path: Path,
    left_label: str = "Fixed Bottom-Center",
    right_label: str = "Speaker-Relative V2",
) -> None:
    """Create a side-by-side comparison video with audio from the left video."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    left_box_w = max(200, len(left_label) * 13 + 30)
    right_box_w = max(200, len(right_label) * 13 + 30)
    
    filter_graph = (
        f"[0:v]scale=-2:720,setsar=1,"
        f"drawbox=x=16:y=16:w={left_box_w}:h=42:color=black@0.65:t=fill,"
        f"drawtext=text='{left_label}':x=26:y=24:fontsize=22:fontcolor=white[left];"
        f"[1:v]scale=-2:720,setsar=1,"
        f"drawbox=x=16:y=16:w={right_box_w}:h=42:color=black@0.65:t=fill,"
        f"drawtext=text='{right_label}':x=26:y=24:fontsize=22:fontcolor=white[right];"
        f"[left][right]hstack=inputs=2:shortest=1[video]"
    )
    
    print(f"Rendering comparison side-by-side to {output_path.name}...")
    run_ffmpeg(
        "-y",
        "-i", str(left_path),
        "-i", str(right_path),
        "-filter_complex", filter_graph,
        "-map", "[video]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-crf", "20",
        "-preset", "fast",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(output_path),
    )
    print(f"Finished side-by-side: {output_path}")


def render_podcast_clip(
    video_path: Path,
    words_file: Path,
    output_dir: Path,
    *,
    force: bool = False,
    render_comparison: bool = True,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video_info = get_video_info(str(video_path))
    print(f"\n=======================================================")
    print(f"Processing: {video_path.name} ({video_info.width}x{video_info.height}, {video_info.duration:.1f}s)")
    print(f"=======================================================")

    # 1. Load words
    with open(words_file, "r") as f:
        raw_words = json.load(f)
    words = [Word(w["text"], float(w["start"]), float(w["end"])) for w in raw_words]
    print(f"Loaded {len(words)} aligned words from {words_file.name}")

    # 2. Chunk words into natural captions
    captions = chunk_words(words)
    print(f"Chunked into {len(captions)} conversational captions")

    # 3. Analyze captions (sentiment, tone, hero word emphasis)
    plans = analyze_captions(captions)

    # 4. Configure Podcast Typography Contract (Montserrat SemiBold + Allura)
    resolved = resolve_font_pair("podcast_editorial")
    style = StyleConfig(
        font_path=str(resolved.primary_font.path),
        editorial_font_path=str(resolved.highlight_font.path),
        font_pair="podcast_editorial",
        font_size=46,
        outline_width=0,
        outline_alpha=0,
        editorial_scale=1.45,
        editorial_word_limit=2,
        style_v3=True,
        shadow_alpha=210,
        shadow_blur=round(46 * 0.08, 2),
        shadow_offset=0,
    )
    layout = LayoutConfig(margin_x=80, margin_y=60)
    engine = LayoutEngine(video_info, style, layout)

    # 5. Vision analyses
    analyses = get_cached_vision_analyses(video_path, video_info, fps=2.0)
    print(f"Retrieved {len(analyses)} vision analyses frames")

    # 6. Plan Placements: Baseline (Fixed Bottom-Center)
    baseline_planner = PodcastPlacementPlanner(video_info, layout, category="baseline")
    baseline_placements, baseline_decisions = baseline_planner.plan_placements(plans, analyses, engine)
    baseline_states = engine.build_dynamic_states(plans, baseline_placements)

    baseline_video_path = output_dir / f"{video_path.stem}_fixed_bottom.mp4"
    if force or not baseline_video_path.exists():
        print(f"Compositing baseline (fixed bottom) video -> {baseline_video_path.name}...")
        t0 = time.perf_counter()
        compose(video_path, baseline_video_path, baseline_states, video_info, style)
        print(f"Rendered baseline video in {time.perf_counter() - t0:.1f}s")
    else:
        print(f"Baseline video already exists: {baseline_video_path.name}")

    # 7. Plan Placements: Speaker-Relative V2
    v2_planner = PodcastPlacementPlanner(
        video_info,
        layout,
        stability=PodcastStabilityConfig(enable_v2=True),
    )
    v2_placements, v2_decisions = v2_planner.plan_placements(plans, analyses, engine)
    v2_states = engine.build_dynamic_states(plans, v2_placements)

    v2_video_path = output_dir / f"{video_path.stem}_podcast_v2.mp4"
    if force or not v2_video_path.exists():
        print(f"Compositing V2 (speaker-relative) video -> {v2_video_path.name}...")
        t0 = time.perf_counter()
        compose(video_path, v2_video_path, v2_states, video_info, style)
        print(f"Rendered V2 video in {time.perf_counter() - t0:.1f}s")
    else:
        print(f"V2 video already exists: {v2_video_path.name}")

    # 8. Render Side-by-Side Comparison
    comparison_path = output_dir / f"{video_path.stem}_v2_vs_fixed_comparison.mp4"
    if render_comparison and (force or not comparison_path.exists()):
        create_side_by_side_video(
            baseline_video_path,
            v2_video_path,
            comparison_path,
            left_label="Fixed Bottom-Center (Baseline)",
            right_label="Speaker-Relative V2 (Montserrat + Allura)",
        )

    # Print summary of decisions
    dist = {}
    for d in v2_decisions:
        dist[d.final_placement] = dist.get(d.final_placement, 0) + 1
    print(f"V2 Placements for {video_path.name}: {dist}")

    return {
        "fixed_bottom": baseline_video_path,
        "podcast_v2": v2_video_path,
        "comparison": comparison_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Render Podcast Placement V2 Demonstration Videos")
    parser.add_argument("--tom-holland", action="store_true", default=True, help="Render Tom Holland clip")
    parser.add_argument("--smriti", action="store_true", default=True, help="Render Smriti Mandhana clip")
    parser.add_argument("--force", action="store_true", default=False, help="Force re-rendering of existing videos")
    parser.add_argument("--output-dir", type=str, default="outputs/podcast_placement_v2")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)

    results = {}
    if args.tom_holland:
        tom_video = Path("assets/inputs/tom_holland_social_anxiety_01.mp4")
        tom_words = Path("tests/fixtures/tom_holland_words.json")
        if tom_video.exists() and tom_words.exists():
            results["tom_holland"] = render_podcast_clip(tom_video, tom_words, out_dir, force=args.force)

    if args.smriti:
        smriti_video = Path("assets/inputs/smriti_mandhana_emotions_interview_clip.mp4")
        smriti_words = Path(".cache/smriti_words.json")
        if smriti_video.exists() and smriti_words.exists():
            results["smriti"] = render_podcast_clip(smriti_video, smriti_words, out_dir, force=args.force)
        else:
            print(f"Skipping Smriti Mandhana clip: words file {smriti_words} not found yet.")

    print("\nAll requested renders complete!")
    for name, paths in results.items():
        print(f"\n{name}:")
        for k, p in paths.items():
            print(f"  {k}: {p}")


if __name__ == "__main__":
    main()
