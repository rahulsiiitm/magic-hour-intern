"""Evaluation-only comparison of restrained V3 subtitle glow variants."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable
from unittest.mock import patch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import magic_hour_subtitles.pipeline as pipeline_module
from magic_hour_subtitles._4_layout.layout import BOTTOM_CENTER_SAFE
from magic_hour_subtitles.core.models import PipelineConfig, StyleConfig, VideoInfo
from magic_hour_subtitles._3_creative.style.style_resolver import CaptionStyleMode, select_caption_style_mode
from scripts.benchmark.utils import write_json, write_text_atomic
from scripts.benchmark.evaluate_benchmarks import create_comparison_video
from scripts.benchmark.evaluate_caption_visuals import VisualSample, discover_manifest
from scripts.benchmark.generate_reference_outputs import build_config as build_baseline_config


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "benchmarks" / "manifests" / "visual" / "classification.json"
DEFAULT_OUTPUT_ROOT = ROOT / ".tmp" / "glow_readability_evaluation"
DEFAULT_VIDEO_IDS = (
    "asus-product-tech",
    "minecraft-collapse-gameplay",
    "animated-relationship-short",
)


@dataclass(frozen=True)
class GlowVariant:
    name: str
    label: str
    white_glow_alpha: int
    white_glow_highlight_alpha: int
    white_glow_blur_ratio: float
    production_baseline: bool = False


GLOW_VARIANTS = {
    "baseline": GlowVariant(
        "baseline", "Current production", 55, 75, 0.08,
        production_baseline=True,
    ),
    "glow-a": GlowVariant(
        "glow-a", "Glow A - subtle/crisp", 65, 85, 0.06,
    ),
    "glow-b": GlowVariant(
        "glow-b", "Glow B - moderate", 75, 95, 0.08,
    ),
}
DEFAULT_VARIANTS = tuple(GLOW_VARIANTS)


def resolve_glow_variant(name: str) -> GlowVariant:
    """Resolve one deterministic variant or reject it before rendering."""
    try:
        return GLOW_VARIANTS[name]
    except KeyError as exc:
        choices = ", ".join(GLOW_VARIANTS)
        raise ValueError(f"unknown glow variant: {name}; choose from {choices}") from exc


def apply_glow_variant(style: StyleConfig, name: str) -> StyleConfig:
    """Return an evaluation style without mutating the production baseline."""
    variant = resolve_glow_variant(name)
    if variant.production_baseline:
        return style
    if select_caption_style_mode(style) is not CaptionStyleMode.DYNAMIC:
        raise ValueError("glow readability variants require the V3 renderer")
    return replace(
        style,
        white_glow_enabled=True,
        white_glow_alpha=variant.white_glow_alpha,
        white_glow_highlight_alpha=variant.white_glow_highlight_alpha,
        white_glow_blur_ratio=variant.white_glow_blur_ratio,
    )


def build_evaluation_config(
    sample: VisualSample,
    output_path: Path,
) -> tuple[PipelineConfig, VideoInfo]:
    """Build current V3 rendering with fixed bottom-center placement."""
    config, video_info = build_baseline_config(
        sample.input_path,
        output_path,
        style_v3=True,
    )
    return replace(
        config,
        output_video=output_path,
        layout=replace(config.layout, position=BOTTOM_CENTER_SAFE),
        layout_position_is_manual=True,
        smart_placement=False,
        smart_placement_is_manual=False,
        behind_subject=False,
        content_category=None,
        auto_classify_content=False,
        caption_diagnostics=True,
    ), video_info


def make_variant_compositor(
    original_compose: Callable[..., Path],
    variant_name: str,
    applied_styles: list[StyleConfig],
) -> Callable[..., Path]:
    """Wrap composition only for the duration of one evaluation render."""
    resolve_glow_variant(variant_name)

    def compose_with_variant(*args: Any, **kwargs: Any) -> Path:
        if "style" not in kwargs:
            raise RuntimeError("evaluation compositor requires a resolved style")
        style = apply_glow_variant(kwargs["style"], variant_name)
        applied_styles.append(style)
        return original_compose(*args, **{**kwargs, "style": style})

    return compose_with_variant


def render_variants(
    sample: VisualSample,
    sample_root: Path,
    variant_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Run the pipeline once, then compose every variant from identical states."""
    variants = tuple(resolve_glow_variant(name) for name in variant_names)
    output_paths = {
        variant.name: sample_root / f"{variant.name}.mp4"
        for variant in variants
    }
    config, video_info = build_evaluation_config(
        sample,
        output_paths[variants[0].name],
    )
    applied_styles: dict[str, StyleConfig] = {}
    compose_failures: dict[str, Exception] = {}
    diagnostics = []
    console = io.StringIO()
    original_compose = pipeline_module.compose
    started = perf_counter()

    def compose_all_variants(*args: Any, **kwargs: Any) -> Path:
        for variant in variants:
            captured: list[StyleConfig] = []
            compositor = make_variant_compositor(
                original_compose,
                variant.name,
                captured,
            )
            try:
                compositor(
                    *args,
                    **{
                        **kwargs,
                        "output_path": output_paths[variant.name],
                    },
                )
                if len(captured) != 1:
                    raise RuntimeError("evaluation compositor did not capture one style")
                applied_styles[variant.name] = captured[0]
            except Exception as exc:
                compose_failures[variant.name] = exc
        if len(compose_failures) == len(variants):
            raise RuntimeError("all glow variant compositions failed")
        return output_paths[variants[0].name]

    with patch.object(
        pipeline_module,
        "compose",
        new=compose_all_variants,
    ), redirect_stdout(console):
        pipeline_module.run_pipeline(
            config,
            video_info=video_info,
            diagnostics_callback=diagnostics.append,
        )
    elapsed = perf_counter() - started
    records = []
    for variant in variants:
        output_path = output_paths[variant.name]
        if variant.name in compose_failures:
            records.append(failed_record(
                sample,
                output_path,
                variant.name,
                compose_failures[variant.name],
            ))
            continue
        style = applied_styles.get(variant.name)
        if style is None or not output_path.is_file():
            records.append(failed_record(
                sample,
                output_path,
                variant.name,
                RuntimeError("variant output was not completed"),
            ))
            continue
        records.append({
            "video_id": sample.id,
            "input_video": str(sample.input_path),
            "variant": variant.name,
            "variant_label": variant.label,
            "output_video": str(output_path),
            "status": "success",
            "shared_pipeline_seconds": elapsed,
            "placement": BOTTOM_CENTER_SAFE,
            "auto_classify_content": config.auto_classify_content,
            "glow": {
                "enabled": style.white_glow_enabled,
                "alpha": style.white_glow_alpha,
                "highlight_alpha": style.white_glow_highlight_alpha,
                "blur_ratio": style.white_glow_blur_ratio,
                "blur_pixels": round(style.font_size * style.white_glow_blur_ratio, 2),
            },
            "preserved_style": {
                "font_path": style.font_path,
                "font_size": style.font_size,
                "font_color": style.font_color,
                "outline_color": style.outline_color,
                "outline_width": style.outline_width,
                "shadow_color": style.shadow_color,
                "shadow_offset": style.shadow_offset,
                "shadow_blur": style.shadow_blur,
                "shadow_alpha": style.shadow_alpha,
            },
            "diagnostics_emitted": len(diagnostics),
        })
    return records


def failed_record(
    sample: VisualSample,
    output_path: Path,
    variant_name: str,
    error: Exception,
) -> dict[str, Any]:
    return {
        "video_id": sample.id,
        "input_video": str(sample.input_path),
        "variant": variant_name,
        "output_video": str(output_path),
        "status": "failed",
        "error": f"{type(error).__name__}: {error}",
    }


def _review_sheet(records: list[dict[str, Any]]) -> str:
    output = io.StringIO(newline="")
    fields = (
        "video_id", "variant", "output_video", "status", "alpha",
        "highlight_alpha", "blur_ratio", "readability_bright_1_5",
        "readability_motion_1_5", "readability_dark_1_5", "artifacting_1_5",
        "reviewer_notes",
    )
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for record in records:
        glow = record.get("glow", {})
        writer.writerow({
            "video_id": record["video_id"],
            "variant": record["variant"],
            "output_video": record["output_video"],
            "status": record["status"],
            "alpha": glow.get("alpha", ""),
            "highlight_alpha": glow.get("highlight_alpha", ""),
            "blur_ratio": glow.get("blur_ratio", ""),
            "readability_bright_1_5": "",
            "readability_motion_1_5": "",
            "readability_dark_1_5": "",
            "artifacting_1_5": "",
            "reviewer_notes": "",
        })
    return output.getvalue()


def run_evaluation(
    samples: tuple[VisualSample, ...],
    output_root: Path,
    *,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    comparisons: bool = True,
) -> list[dict[str, Any]]:
    """Render selected variants and produce baseline-to-candidate comparisons."""
    resolved_variants = tuple(resolve_glow_variant(name) for name in variants)
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    comparison_records: list[dict[str, Any]] = []
    for sample in samples:
        sample_root = output_root / sample.id
        sample_root.mkdir(parents=True, exist_ok=True)
        if sample.input_path.is_file():
            try:
                sample_records = render_variants(
                    sample,
                    sample_root,
                    tuple(variant.name for variant in resolved_variants),
                )
            except Exception as exc:
                sample_records = [
                    failed_record(
                        sample,
                        sample_root / f"{variant.name}.mp4",
                        variant.name,
                        exc,
                    )
                    for variant in resolved_variants
                ]
        else:
            error = FileNotFoundError(f"input video not found: {sample.input_path}")
            sample_records = [
                failed_record(
                    sample,
                    sample_root / f"{variant.name}.mp4",
                    variant.name,
                    error,
                )
                for variant in resolved_variants
            ]
        records.extend(sample_records)
        by_variant = {record["variant"]: record for record in sample_records}

        if comparisons and by_variant.get("baseline", {}).get("status") == "success":
            for variant in resolved_variants:
                if variant.production_baseline:
                    continue
                candidate = by_variant.get(variant.name, {})
                comparison_path = sample_root / f"comparison-baseline-vs-{variant.name}.mp4"
                if candidate.get("status") != "success":
                    comparison_records.append({
                        "video_id": sample.id,
                        "candidate": variant.name,
                        "output_video": str(comparison_path),
                        "status": "skipped",
                        "reason": "candidate render failed",
                    })
                    continue
                try:
                    create_comparison_video(
                        Path(by_variant["baseline"]["output_video"]),
                        Path(candidate["output_video"]),
                        comparison_path,
                        left_label="Current baseline",
                        right_label=variant.label,
                    )
                    comparison_records.append({
                        "video_id": sample.id,
                        "candidate": variant.name,
                        "output_video": str(comparison_path),
                        "status": "success",
                    })
                except Exception as exc:
                    comparison_records.append({
                        "video_id": sample.id,
                        "candidate": variant.name,
                        "output_video": str(comparison_path),
                        "status": "skipped",
                        "reason": f"{type(exc).__name__}: {exc}",
                    })

    write_text_atomic(output_root / "review_sheet.csv", _review_sheet(records))
    write_json(output_root / "run_summary.json", {
        "schema_version": 1,
        "evaluation_only": True,
        "production_code_modified": False,
        "fixed_placement": BOTTOM_CENTER_SAFE,
        "variants": [asdict(variant) for variant in resolved_variants],
        "video_ids": [sample.id for sample in samples],
        "render_count": len(records),
        "successful_render_count": sum(record["status"] == "success" for record in records),
        "failed_render_count": sum(record["status"] == "failed" for record in records),
        "comparisons": comparison_records,
        "renders": records,
    })
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--video-id", action="append", dest="video_ids")
    parser.add_argument(
        "--variant",
        action="append",
        choices=tuple(GLOW_VARIANTS),
        dest="variants",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--no-comparisons", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def run_isolated_samples(
    args: argparse.Namespace,
    samples: tuple[VisualSample, ...],
    variants: tuple[str, ...],
) -> int:
    """Run one video per process so alignment-model memory is fully released."""
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    all_succeeded = True
    for sample in samples:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--manifest",
            str(args.manifest),
            "--video-id",
            sample.id,
            "--output-root",
            str(output_root),
        ]
        for variant in variants:
            command.extend(("--variant", variant))
        if args.no_comparisons:
            command.append("--no-comparisons")
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            all_succeeded = False
            continue
        summary = json.loads(
            (output_root / "run_summary.json").read_text(encoding="utf-8")
        )
        records.extend(summary["renders"])
        comparisons.extend(summary["comparisons"])

    resolved_variants = tuple(resolve_glow_variant(name) for name in variants)
    write_text_atomic(output_root / "review_sheet.csv", _review_sheet(records))
    write_json(output_root / "run_summary.json", {
        "schema_version": 1,
        "evaluation_only": True,
        "production_code_modified": False,
        "execution_isolation": "one video per subprocess",
        "fixed_placement": BOTTOM_CENTER_SAFE,
        "variants": [asdict(variant) for variant in resolved_variants],
        "video_ids": [sample.id for sample in samples],
        "render_count": len(records),
        "successful_render_count": sum(record["status"] == "success" for record in records),
        "failed_render_count": sum(record["status"] == "failed" for record in records),
        "comparisons": comparisons,
        "renders": records,
    })
    successes = sum(record["status"] == "success" for record in records)
    print(
        f"Glow evaluation complete: {successes}/{len(samples) * len(variants)} "
        f"renders succeeded. Artifacts: {output_root}"
    )
    return 0 if all_succeeded and successes == len(samples) * len(variants) else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected_ids = set(args.video_ids or DEFAULT_VIDEO_IDS)
    variants = tuple(args.variants or DEFAULT_VARIANTS)
    try:
        samples = discover_manifest(args.manifest, selected_ids=selected_ids)
        if args.dry_run:
            for sample in samples:
                for variant in variants:
                    resolve_glow_variant(variant)
                    print(f"{sample.id}: {variant} -> {args.output_root / sample.id / (variant + '.mp4')}")
            return 0
        if len(samples) > 1 and not args.worker:
            return run_isolated_samples(args, samples, variants)
        records = run_evaluation(
            samples,
            args.output_root,
            variants=variants,
            comparisons=not args.no_comparisons,
        )
        successes = sum(record["status"] == "success" for record in records)
        print(
            f"Glow evaluation complete: {successes}/{len(records)} renders succeeded. "
            f"Artifacts: {args.output_root.resolve()}"
        )
        return 0 if successes == len(records) else 1
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
