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
    load_manifest,
    render_summary,
    render_video_report,
    repository_root,
)


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_manifest.json"


def create_comparison_video(baseline: Path, veed: Path, output: Path) -> None:
    """Create an optional labelled side-by-side video with baseline audio only."""
    output.parent.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        "[0:v]scale=-2:720,setsar=1,"
        "drawbox=x=12:y=12:w=170:h=38:color=black@0.55:t=fill,"
        "drawtext=text='Magic Hour':x=24:y=20:fontsize=20:fontcolor=white[left];"
        "[1:v]scale=-2:720,setsar=1,"
        "drawbox=x=12:y=12:w=90:h=38:color=black@0.55:t=fill,"
        "drawtext=text='Veed':x=24:y=20:fontsize=20:fontcolor=white[right];"
        "[left][right]hstack=inputs=2:shortest=1[video]"
    )
    run_ffmpeg(
        "-y", "-i", str(baseline), "-i", str(veed),
        "-filter_complex", filter_graph,
        "-map", "[video]", "-map", "0:a?",
        "-c:v", "libx264", "-crf", "20", "-preset", "medium",
        "-c:a", "aac", "-shortest", str(output),
    )


def evaluate(
    manifest_path: Path,
    *,
    comparison_videos: bool = False,
    selected_ids: set[str] | None = None,
) -> int:
    videos = load_manifest(manifest_path)
    root = repository_root(manifest_path)
    benchmark_dir = root / "benchmarks"
    reports_dir = benchmark_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for video in videos:
        if selected_ids and video["id"] not in selected_ids:
            continue
        metadata_path = benchmark_dir / "metadata" / f"{video['id']}_baseline.json"
        if not metadata_path.is_file():
            print(
                f"WARNING: skipping {video['id']}; baseline metadata not found: "
                f"{metadata_path}"
            )
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid baseline metadata {metadata_path}: {exc}") from exc
        baseline = benchmark_dir / "baseline_outputs" / f"{video['id']}.mp4"
        veed = benchmark_dir / "veed_outputs" / f"{video['id']}.mp4"
        veed_available = veed.is_file()
        if not veed_available:
            print(
                f"WARNING: Veed output not found for {video['id']}: {veed}. "
                "The baseline report will still be generated."
            )
        report = render_video_report(video, metadata, veed_available=veed_available)
        report_path = reports_dir / f"{video['id']}.md"
        report_path.write_text(report, encoding="utf-8")
        summary_rows.append({
            "id": video["id"],
            "category": video["category"],
            "metrics": calculate_metrics(metadata),
            "veed_available": veed_available,
        })
        print(f"Report: {report_path}")

        if comparison_videos:
            if not baseline.is_file():
                print(f"WARNING: comparison skipped; baseline MP4 missing: {baseline}")
            elif not veed_available:
                print(f"WARNING: comparison skipped; Veed MP4 missing: {veed}")
            else:
                comparison = reports_dir / "media" / f"{video['id']}_comparison.mp4"
                create_comparison_video(baseline, veed, comparison)
                print(f"Comparison video: {comparison}")

    if selected_ids:
        known = {video["id"] for video in videos}
        unknown = sorted(selected_ids - known)
        if unknown:
            raise ValueError(f"Unknown benchmark video id(s): {', '.join(unknown)}")
    if not summary_rows:
        print("No reports generated. Generate baseline metadata first.")
        return 1
    summary_path = reports_dir / "summary.md"
    summary_path.write_text(render_summary(summary_rows), encoding="utf-8")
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
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
