"""Evaluate baseline metadata and write engineering comparison reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magic_hour_subtitles.ffmpeg import run_ffmpeg
from scripts.benchmark_utils import (
    calculate_metrics,
    commit_staged_media,
    load_manifest,
    render_summary,
    render_video_report,
    repository_root,
    select_videos,
    staged_media_path,
    write_text_atomic,
)


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_manifest.json"


def create_comparison_video(
    baseline: Path,
    veed: Path,
    output: Path,
    *,
    left_label: str = "Magic Hour",
    right_label: str = "Veed",
) -> None:
    """Create an optional labelled side-by-side video with baseline audio only."""
    output.parent.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        "[0:v]scale=-2:720,setsar=1,"
        f"drawbox=x=12:y=12:w={max(190, len(left_label) * 14)}:h=38:color=black@0.55:t=fill,"
        f"drawtext=text='{left_label}':x=24:y=20:fontsize=20:fontcolor=white[left];"
        "[1:v]scale=-2:720,setsar=1,"
        "drawbox=x=12:y=12:w=90:h=38:color=black@0.55:t=fill,"
        f"drawtext=text='{right_label}':x=24:y=20:fontsize=20:fontcolor=white[right];"
        "[left][right]hstack=inputs=2:shortest=1[video]"
    )
    run_ffmpeg(
        "-y", "-i", str(baseline), "-i", str(veed),
        "-filter_complex", filter_graph,
        "-map", "[video]", "-map", "0:a?",
        "-c:v", "libx264", "-crf", "20", "-preset", "medium",
        # The left MP4 already contains encoded audio. Preserve its timing
        # instead of introducing another AAC priming delay in the comparison.
        "-c:a", "copy", "-shortest", str(output),
    )


def evaluate(
    manifest_path: Path,
    *,
    comparison_videos: bool = False,
    selected_ids: set[str] | None = None,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> int:
    if sum((style_v1, style_v2, style_v3)) > 1:
        raise ValueError("Choose only one of --style-v1, --style-v2 and --style-v3.")
    videos = select_videos(load_manifest(manifest_path), selected_ids)
    root = repository_root(manifest_path)
    benchmark_dir = root / "benchmarks"
    reports_dir = benchmark_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    subfolder = "style_v3_outputs" if style_v3 else ("style_v2_outputs" if style_v2 else ("style_v1_outputs" if style_v1 else "baseline_outputs"))
    metadata_suffix = "_style_v3.json" if style_v3 else ("_style_v2.json" if style_v2 else ("_style_v1.json" if style_v1 else "_baseline.json"))
    report_suffix = "_style_v3.md" if style_v3 else ("_style_v2.md" if style_v2 else ("_style_v1.md" if style_v1 else ".md"))
    comp_suffix = "_style_v3_comparison.mp4" if style_v3 else ("_style_v2_comparison.mp4" if style_v2 else ("_style_v1_comparison.mp4" if style_v1 else "_comparison.mp4"))
    left_label = "MAGIC HOUR STYLE V3" if style_v3 else ("MAGIC HOUR STYLE V2" if style_v2 else ("Magic Hour V1" if style_v1 else "Magic Hour"))

    for video in videos:
        metadata_path = benchmark_dir / "metadata" / f"{video['id']}{metadata_suffix}"
        if not metadata_path.is_file():
            print(
                f"WARNING: skipping {video['id']}; metadata not found: "
                f"{metadata_path}"
            )
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid metadata {metadata_path}: {exc}") from exc
        baseline = benchmark_dir / subfolder / f"{video['id']}.mp4"
        veed = benchmark_dir / "veed_outputs" / f"{video['id']}.mp4"
        veed_available = veed.is_file()
        if not veed_available:
            print(
                f"WARNING: Veed output not found for {video['id']}: {veed}. "
                "The report will still be generated."
            )
        report = render_video_report(video, metadata, veed_available=veed_available)
        report_path = reports_dir / f"{video['id']}{report_suffix}"
        write_text_atomic(report_path, report)
        summary_rows.append({
            "id": video["id"],
            "category": video["category"],
            "metrics": calculate_metrics(metadata),
            "veed_available": veed_available,
        })
        print(f"Report: {report_path}")

        if comparison_videos:
            if not baseline.is_file():
                print(f"WARNING: comparison skipped; left MP4 missing: {baseline}")
            elif not veed_available:
                print(f"WARNING: comparison skipped; Veed MP4 missing: {veed}")
            else:
                comparison = reports_dir / "media" / f"{video['id']}{comp_suffix}"
                staged_comparison = staged_media_path(comparison)
                try:
                    create_comparison_video(
                        baseline, veed, staged_comparison, left_label=left_label,
                        **({"right_label": "VEED"} if style_v3 else {}),
                    )
                    commit_staged_media(staged_comparison, comparison)
                except Exception as exc:
                    raise RuntimeError(
                        f"Comparison video failed for '{video['id']}'. Existing "
                        f"comparison output was preserved. Check FFmpeg availability "
                        f"and both MP4 files. Cause: {exc}"
                    ) from exc
                finally:
                    staged_comparison.unlink(missing_ok=True)
                print(f"Comparison video: {comparison}")

    if not summary_rows:
        print("No reports generated. Generate metadata first.")
        return 1
    summary_filename = "summary_style_v3.md" if style_v3 else ("summary_style_v2.md" if style_v2 else ("summary_style_v1.md" if style_v1 else "summary.md"))
    summary_path = reports_dir / summary_filename
    write_text_atomic(summary_path, render_summary(summary_rows))
    print(f"Summary: {summary_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--comparison-videos",
        action="store_true",
        help="Also create side-by-side MP4s when both rendered outputs exist.",
    )
    styles = parser.add_mutually_exclusive_group()
    styles.add_argument("--style-v3", action="store_true",
                        help="Use MAGIC_HOUR_STYLE_V3 (script typography and cumulative reveal).")
    styles.add_argument("--style-v2", action="store_true",
                        help="Use MAGIC_HOUR_STYLE_V2 (conventional compositing).")
    styles.add_argument(
        "--style-v1",
        action="store_true",
        help="Evaluate Magic Hour Style V1 outputs instead of baseline.",
    )
    parser.add_argument(
        "--video-id",
        action="append",
        dest="video_ids",
        help="Evaluate only this manifest id; repeat for multiple videos.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return evaluate(
            args.manifest.resolve(),
            comparison_videos=args.comparison_videos,
            selected_ids=set(args.video_ids or []) or None,
            style_v1=args.style_v1,
            style_v2=args.style_v2,
            style_v3=args.style_v3,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
