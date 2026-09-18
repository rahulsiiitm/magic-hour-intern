"""MVP Showcase Runner: Multi-Genre Subtitle Design System.

Demonstrates end-to-end genre-specific typography pairings, distinct placement policies,
and tailored subtitle styling across diverse benchmark videos from assets/inputs/.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import sys
import time

import cv2
import numpy as np

from src._0_media import extract_audio, get_video_info
from src._0_media.ffmpeg import run_ffmpeg
from src.core.contracts import (
    BOTTOM_CENTER_SAFE,
    ContentCategory,
)
from src.core.models import (
    Caption,
    CaptionPlan,
    FrameAnalysis,
    LayoutConfig,
    StyleConfig,
    VideoInfo,
    VisionConfig,
    Word,
)
from src._1_understanding.vision import VisionAnalyzer
from src._2_speech.caption_chunker import chunk_words
from src._2_speech.transcription import transcribe
from src._3_creative.placement.placement_policy import plan_layer3_placements
from src._3_creative.placement.podcast_placement import (
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
)
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.style.genre_registry import (
    detect_video_genre,
    get_genre_design,
    resolve_genre_design,
)
from src._4_layout.layout import LayoutEngine
from src._5_render.compositor import compose


CACHE_DIR = Path(".cache")


def get_cached_vision_analyses(video_path: Path, video_info: VideoInfo, fps: float = 2.0) -> list[FrameAnalysis]:
    cache_dir = CACHE_DIR / "vision_analyses"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = f"{video_path.stem}_{video_info.width}x{video_info.height}_{fps}fps.pkl"
    cache_file = cache_dir / cache_key

    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass

    print(f"  [Vision] Analyzing {video_path.name} at {fps} fps...")
    analyzer = VisionAnalyzer(VisionConfig(analysis_fps=fps, face_detection=True))
    analyses = analyzer.analyze(str(video_path), video_info)

    try:
        with open(cache_file, "wb") as f:
            pickle.dump(analyses, f)
    except Exception:
        pass

    return analyses


def get_or_transcribe_words(video_path: Path) -> list[Word]:
    """Retrieve cached word alignments or run local faster-whisper transcription."""
    words_cache = CACHE_DIR / "words" / f"{video_path.stem}_words.json"
    words_cache.parent.mkdir(parents=True, exist_ok=True)

    # Check tests/fixtures first
    fixture = Path(f"tests/fixtures/{video_path.stem}_words.json")
    if fixture.exists():
        with open(fixture, "r") as f:
            raw = json.load(f)
        return [Word(w["text"], float(w["start"]), float(w["end"])) for w in raw]

    if words_cache.exists():
        with open(words_cache, "r") as f:
            raw = json.load(f)
        return [Word(w["text"], float(w["start"]), float(w["end"])) for w in raw]

    print(f"  [Audio] Extracting and transcribing speech for {video_path.name}...")
    audio_path = CACHE_DIR / "audio" / f"{video_path.stem}.mp3"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    extract_audio(str(video_path), str(audio_path))

    words = transcribe(str(audio_path), language="en")
    with open(words_cache, "w") as f:
        json.dump([{"text": w.text, "start": w.start, "end": w.end} for w in words], f, indent=2)

    return words


def create_side_by_side_video(
    left_path: Path,
    right_path: Path,
    output_path: Path,
    left_label: str = "Fixed Bottom (Baseline)",
    right_label: str = "Genre Design MVP",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    left_box_w = max(220, len(left_label) * 12 + 40)
    right_box_w = max(220, len(right_label) * 12 + 40)

    filter_graph = (
        f"[0:v]scale=-2:720,setsar=1,"
        f"drawbox=x=16:y=16:w={left_box_w}:h=42:color=black@0.65:t=fill,"
        f"drawtext=text='{left_label}':x=26:y=24:fontsize=20:fontcolor=white[left];"
        f"[1:v]scale=-2:720,setsar=1,"
        f"drawbox=x=16:y=16:w={right_box_w}:h=42:color=black@0.65:t=fill,"
        f"drawtext=text='{right_label}':x=26:y=24:fontsize=20:fontcolor=white[right];"
        f"[left][right]hstack=inputs=2:shortest=1[video]"
    )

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


def extract_preview_frames(
    video_path: Path,
    output_dir: Path,
    timestamps: list[float],
    prefix: str = "preview",
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    saved = []
    for t in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if ret:
            out_file = output_dir / f"{prefix}_{int(t * 10)}s.jpg"
            cv2.imwrite(str(out_file), frame)
            saved.append(out_file)
    cap.release()
    return saved


def run_genre_showcase(
    video_path: Path,
    category: ContentCategory | str | None = None,
    output_dir: Path = Path("outputs/mvp_showcase"),
    *,
    render: bool = True,
    render_comparison: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video_info = get_video_info(str(video_path))
    is_portrait = video_info.height > video_info.width

    # 1. Detect or apply category
    if category is None:
        resolved_category = detect_video_genre(video_path)
    elif isinstance(category, str):
        resolved_category = ContentCategory(category) if category in [c.value for c in ContentCategory] else detect_video_genre(video_path)
    else:
        resolved_category = category

    # 2. Resolve genre design system
    style, layout, design_config = resolve_genre_design(resolved_category, is_portrait=is_portrait)
    engine = LayoutEngine(video_info, style, layout)

    print(f"\n=======================================================")
    print(f"Showcase: {video_path.name} ({video_info.width}x{video_info.height}, {video_info.duration:.1f}s)")
    print(f"Genre: {design_config.name} [{resolved_category.value}]")
    print(f"Typography: {design_config.font_pair_key}")
    print(f"Placement Policy: {design_config.placement_archetype}")
    print(f"Subtitle Style: {design_config.preset_name.value} (uppercase={design_config.uppercase})")
    print(f"=======================================================")

    # 3. Load words & chunk captions
    words = get_or_transcribe_words(video_path)
    if not words:
        # Fallback probe if no speech
        words = [Word("Experience", 1.0, 2.0), Word("Precision", 2.0, 3.0), Word("Engineering", 3.0, 4.2)]
    captions = chunk_words(words, portrait=is_portrait)
    plans = analyze_captions(captions)
    print(f"  Generated {len(plans)} caption plans across {video_info.duration:.1f}s")

    # 4. Visual analyses
    analyses = get_cached_vision_analyses(video_path, video_info, fps=2.0)

    # 5. Plan Placements
    t0 = time.perf_counter()
    if resolved_category == ContentCategory.PODCAST_INTERVIEW:
        # High-accuracy lip motion speaker relative placement
        planner = PodcastPlacementPlanner(video_info, layout, stability=PodcastStabilityConfig(enable_v2=True))
        placement_plans, decisions = planner.plan_placements(plans, analyses, engine)
        placement_names = [d.final_placement for d in decisions]
    else:
        # Layer 3 multi-genre placement
        placement_plans, decisions = plan_layer3_placements(
            plans,
            analyses,
            video_info,
            layout,
            placement_engine=engine,
            category=resolved_category,
        )
        placement_names = [d.selected_anchor for d in decisions]

    planning_ms = (time.perf_counter() - t0) * 1000.0

    # Summary of distribution
    dist = {}
    for p in placement_names:
        dist[p] = dist.get(p, 0) + 1
    print(f"  Placement Distribution: {dist} (Planned in {planning_ms:.1f}ms)")

    # 6. Build dynamic states
    states = engine.build_dynamic_states(plans, placement_plans)

    # 7. Render Video
    results = {
        "video_name": video_path.name,
        "genre": resolved_category.value,
        "design": asdict(design_config),
        "total_captions": len(plans),
        "placement_distribution": dist,
        "planning_ms": round(planning_ms, 2),
    }

    if render:
        mvp_video_path = output_dir / f"{video_path.stem}_{resolved_category.value}_mvp.mp4"
        print(f"  [Render] Compositing MVP video -> {mvp_video_path.name}...")
        t_render = time.perf_counter()
        compose(video_path, mvp_video_path, states, video_info, style)
        print(f"  [Render] Completed in {time.perf_counter() - t_render:.1f}s")
        results["mvp_video"] = str(mvp_video_path)

        if render_comparison:
            # Render baseline fixed bottom
            base_planner = PodcastPlacementPlanner(video_info, layout, category="baseline")
            base_placements, _ = base_planner.plan_placements(plans, analyses, engine)
            base_states = engine.build_dynamic_states(plans, base_placements)
            base_video_path = output_dir / f"{video_path.stem}_fixed_baseline.mp4"

            if not base_video_path.exists():
                print(f"  [Render] Compositing Baseline video -> {base_video_path.name}...")
                compose(video_path, base_video_path, base_states, video_info, style)

            comp_video_path = output_dir / f"{video_path.stem}_{resolved_category.value}_comparison.mp4"
            print(f"  [Render] Creating Side-by-Side Comparison -> {comp_video_path.name}...")
            create_side_by_side_video(
                base_video_path,
                mvp_video_path,
                comp_video_path,
                left_label="Fixed Bottom Baseline",
                right_label=f"{design_config.name} (MVP)",
            )
            results["comparison_video"] = str(comp_video_path)

            # Extract sample preview frames
            duration = video_info.duration
            sample_ts = [min(duration - 1.0, max(1.0, duration * factor)) for factor in (0.25, 0.50, 0.75)]
            previews = extract_preview_frames(comp_video_path, output_dir / "previews", sample_ts, prefix=f"{video_path.stem}_comp")
            results["previews"] = [str(p) for p in previews]

    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-Genre Subtitle Design System MVP Showcase")
    parser.add_argument("--video", type=str, default=None, help="Path to video in assets/inputs/")
    parser.add_argument("--genre", type=str, default=None, help="Explicit genre override")
    parser.add_argument("--all", action="store_true", help="Run showcase across all top genre videos")
    parser.add_argument("--no-render", action="store_true", help="Run placement and style planning only")
    parser.add_argument("--output-dir", type=str, default="outputs/mvp_showcase")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_videos = []
    if args.video:
        test_videos.append((Path(args.video), args.genre))
    elif args.all or not args.video:
        # Default representative suite across core genres from assets/inputs/
        test_videos = [
            (Path("assets/inputs/asus_product_tech.mp4"), ContentCategory.PRODUCT_TECH),
            (Path("assets/inputs/how_to_speak_better_clip.mp4"), ContentCategory.EDUCATIONAL_TUTORIAL),
            (Path("assets/inputs/you_are_not_lazy_motivation_clip.mp4"), ContentCategory.SOCIAL_ENTERTAINMENT),
            (Path("assets/inputs/dying_father_promise_story_clip.mp4"), ContentCategory.CINEMATIC_STORY),
            (Path("assets/inputs/tom_holland_social_anxiety_01.mp4"), ContentCategory.PODCAST_INTERVIEW),
        ]

    showcase_results = []
    for vid_path, genre in test_videos:
        if not vid_path.exists():
            print(f"Warning: video file {vid_path} not found, skipping.")
            continue
        res = run_genre_showcase(
            vid_path,
            category=genre,
            output_dir=out_dir,
            render=not args.no_render,
            render_comparison=not args.no_render,
        )
        showcase_results.append(res)

    summary_file = out_dir / "mvp_showcase_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(showcase_results, f, indent=2)
    print(f"\nMVP Showcase execution complete! Summary saved to {summary_file}")


if __name__ == "__main__":
    main()
