"""Generate current-pipeline outputs and structured metadata for benchmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magic_hour_subtitles.ffmpeg import get_video_info
from magic_hour_subtitles.models import (
    LayoutConfig,
    PipelineConfig,
    PipelineDiagnostics,
    StyleConfig,
    VideoInfo,
)
from magic_hour_subtitles.pipeline import run_pipeline
from scripts.benchmark_utils import (
    diagnostics_to_metadata,
    load_manifest,
    repository_root,
    resolve_manifest_input,
    write_json,
)


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_manifest.json"


def build_config(input_path: Path, output_path: Path) -> tuple[PipelineConfig, VideoInfo]:
    """Build the same primary dynamic configuration documented in README.md."""
    video_info = get_video_info(input_path)
    package_dir = Path(__file__).resolve().parents[1] / "magic_hour_subtitles"
    font_path = package_dir / "fonts" / "Montserrat-ExtraBold.ttf"
    if not font_path.is_file():
        raise FileNotFoundError(f"Bundled benchmark font not found: {font_path}")
    style = StyleConfig(
        font_path=str(font_path),
        font_size=max(1, int(video_info.height * 0.05)),
        font_color="#FFFFFF",
        highlight_color="#FFD700",
        outline_color="#000000",
        outline_width=5,
        shadow_color="#000000",
        shadow_offset=2,
    )
    layout = LayoutConfig(
        mode="karaoke",
        max_lines=3,
        position="lower",
        margin_x=int(video_info.width * 0.10),
        margin_y=int(video_info.height * 0.05),
    )
    return PipelineConfig(
        input_video=input_path,
        output_video=output_path,
        style=style,
        layout=layout,
        dynamic_captions=True,
        smart_placement=True,
        behind_subject=True,
    ), video_info


def generate(manifest_path: Path, selected_ids: set[str] | None = None) -> int:
    videos = load_manifest(manifest_path)
    root = repository_root(manifest_path)
    output_dir = root / "benchmarks" / "baseline_outputs"
    metadata_dir = root / "benchmarks" / "metadata"
    generated = 0

    for video in videos:
        if selected_ids and video["id"] not in selected_ids:
            continue
        input_path = resolve_manifest_input(manifest_path, video["input"])
        if not input_path.is_file():
            print(f"WARNING: skipping {video['id']}; input video not found: {input_path}")
            continue
        output_path = output_dir / f"{video['id']}.mp4"
        metadata_path = metadata_dir / f"{video['id']}_baseline.json"
        print(f"Generating baseline for {video['id']}: {input_path}")
        captured: list[PipelineDiagnostics] = []
        config, video_info = build_config(input_path, output_path)
        run_pipeline(
            config,
            video_info=video_info,
            diagnostics_callback=captured.append,
        )
        if not captured:
            raise RuntimeError(f"Pipeline did not return diagnostics for {video['id']}.")
        write_json(metadata_path, diagnostics_to_metadata(video, config, captured[0]))
        print(f"  video:    {output_path}")
        print(f"  metadata: {metadata_path}")
        generated += 1

    if selected_ids:
        known = {video["id"] for video in videos}
        unknown = sorted(selected_ids - known)
        if unknown:
            raise ValueError(f"Unknown benchmark video id(s): {', '.join(unknown)}")
    if generated == 0:
        print("No baselines generated. Add available input videos to the manifest.")
        return 1
    print(f"Generated {generated} baseline(s).")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--video-id",
        action="append",
        dest="video_ids",
        help="Generate only this manifest id; repeat for multiple videos.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return generate(args.manifest.resolve(), set(args.video_ids or []) or None)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
