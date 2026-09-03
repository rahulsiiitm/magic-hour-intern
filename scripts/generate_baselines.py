"""Generate current-pipeline outputs and structured metadata for benchmarks."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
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
    commit_staged_media,
    load_manifest,
    repository_root,
    resolve_manifest_input,
    select_videos,
    staged_media_path,
    write_json,
)


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_manifest.json"


def build_config(
    input_path: Path,
    output_path: Path,
    *,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> tuple[PipelineConfig, VideoInfo]:
    """Build the same primary dynamic configuration documented in README.md."""
    video_info = get_video_info(input_path)
    package_dir = Path(__file__).resolve().parents[1] / "magic_hour_subtitles"
    font_path = package_dir / "fonts" / "Montserrat-ExtraBold.ttf"
    if not font_path.is_file():
        raise FileNotFoundError(f"Bundled benchmark font not found: {font_path}")
    style = StyleConfig(
        font_path=str(font_path),
        font_size=0 if style_v3 else max(1, int(video_info.height * 0.05)),
        font_color="#FFFFFF",
        highlight_color="#FFD700",
        outline_color="#000000",
        outline_width=5,
        shadow_color="#000000",
        shadow_offset=2,
        style_v1=style_v1,
        style_v2=style_v2,
        style_v3=style_v3,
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
        behind_subject=not (style_v2 or style_v3),
        style_v1=style_v1,
        style_v2=style_v2,
        style_v3=style_v3,
    ), video_info


def generate(
    manifest_path: Path,
    selected_ids: set[str] | None = None,
    *,
    dry_run: bool = False,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> int:
    if sum((style_v1, style_v2, style_v3)) > 1:
        raise ValueError("Choose only one of --style-v1, --style-v2 and --style-v3.")
    videos = select_videos(load_manifest(manifest_path), selected_ids)
    root = repository_root(manifest_path)
    subfolder = "style_v3_outputs" if style_v3 else ("style_v2_outputs" if style_v2 else ("style_v1_outputs" if style_v1 else "baseline_outputs"))
    output_dir = root / "benchmarks" / subfolder
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = root / "benchmarks" / "metadata"
    metadata_suffix = "_style_v3.json" if style_v3 else ("_style_v2.json" if style_v2 else ("_style_v1.json" if style_v1 else "_baseline.json"))
    generated = 0

    missing = 0
    for video in videos:
        input_path = resolve_manifest_input(manifest_path, video["input"])
        output_path = output_dir / f"{video['id']}.mp4"
        metadata_path = metadata_dir / f"{video['id']}{metadata_suffix}"
        if not input_path.is_file():
            print(
                f"WARNING: {video['id']}: input video not found: {input_path}. "
                "Add the file or correct its manifest path."
            )
            missing += 1
            continue
        if dry_run:
            prefix = "[DRY RUN STYLE V3]" if style_v3 else ("[DRY RUN STYLE V2]" if style_v2 else ("[DRY RUN STYLE V1]" if style_v1 else "[DRY RUN]"))
            print(f"{prefix} {video['id']}")
            print(f"  input:    {input_path}")
            print(f"  video:    {output_path}")
            print(f"  metadata: {metadata_path}")
            generated += 1
            continue

        label = "Style V3 output" if style_v3 else ("Style V2 output" if style_v2 else ("Style V1 output" if style_v1 else "baseline"))
        print(f"Generating {label} for {video['id']}: {input_path}")
        captured: list[PipelineDiagnostics] = []
        staged_output = staged_media_path(output_path)
        last_phase = ""
        phase_starts: dict[str, float] = {}
        phase_seconds: dict[str, float] = {}
        state_count = 0

        def progress(phase: str, current: int, total: int) -> None:
            nonlocal last_phase, state_count
            if current == 0:
                phase_starts[phase] = time.perf_counter()
            if current == total and phase in phase_starts:
                phase_seconds[phase] = time.perf_counter() - phase_starts[phase]
            if phase == "Rendering subtitle frames":
                state_count = total
            if phase != last_phase:
                print(f"  {phase}", flush=True)
                last_phase = phase

        try:
            try:
                config, video_info = build_config(
                    input_path, staged_output, style_v1=style_v1, style_v2=style_v2, style_v3=style_v3
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Cannot prepare benchmark '{video['id']}'. FFmpeg may be "
                    f"missing or unable to read the input video: {exc}"
                ) from exc
            run_pipeline(
                config,
                video_info=video_info,
                diagnostics_callback=captured.append,
                progress_callback=progress,
            )
            if not captured:
                raise RuntimeError("Pipeline completed without benchmark diagnostics.")
            metadata_config = replace(config, output_video=output_path)
            metadata = diagnostics_to_metadata(
                video, metadata_config, captured[0]
            )
            metadata["performance"] = {"subtitle_states": state_count, "phase_seconds": phase_seconds}
            commit_staged_media(staged_output, output_path)
            write_json(metadata_path, metadata)
        except Exception as exc:
            raise RuntimeError(
                f"Pipeline failed for '{video['id']}'. Existing successful "
                f"outputs were preserved. Cause: {exc}"
            ) from exc
        finally:
            staged_output.unlink(missing_ok=True)
        print(f"  video:    {output_path}")
        print(f"  metadata: {metadata_path}")
        generated += 1

    if dry_run:
        print(
            f"Dry run complete: {generated} video(s) would be processed; "
            f"{missing} input file(s) missing. No models were loaded and no "
            "benchmark artifacts were written."
        )
        return 0
    if generated == 0:
        print("No outputs generated. Add available input videos to the manifest.")
        return 1
    print(f"Generated {generated} output(s).")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print planned work without loading models or writing files.",
    )
    styles = parser.add_mutually_exclusive_group()
    styles.add_argument("--style-v3", action="store_true",
                        help="Use MAGIC_HOUR_STYLE_V3 (script typography and cumulative reveal).")
    styles.add_argument("--style-v2", action="store_true",
                        help="Use MAGIC_HOUR_STYLE_V2 (conventional compositing).")
    styles.add_argument(
        "--style-v1",
        action="store_true",
        help="Generate MAGIC_HOUR_STYLE_V1 outputs to benchmarks/style_v1_outputs/.",
    )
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
        return generate(
            args.manifest.resolve(),
            set(args.video_ids or []) or None,
            dry_run=args.dry_run,
            style_v1=args.style_v1,
            style_v2=args.style_v2,
            style_v3=args.style_v3,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
