"""Render consistent, human-reviewed visual subtitle evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from magic_hour_subtitles.core.models import PipelineConfig, PipelineDiagnostics
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._3_creative.placement.placement import resolve_placement_preference
from magic_hour_subtitles._3_creative.style.style_profiles import (
    ContentCategory,
    resolve_caption_behavior_policy,
)
from magic_hour_subtitles._3_creative.style.style_resolver import (
    CaptionStyleMode,
    renderer_mode_identifier,
    resolve_style_behavior,
    select_caption_style_mode,
)
from scripts.benchmark.utils import (
    calculate_metrics,
    diagnostics_to_metadata,
    write_json,
    write_text_atomic,
)
from scripts.benchmark.evaluate_benchmarks import create_comparison_video
from scripts.benchmark.generate_reference_outputs import build_config as build_baseline_config


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "benchmarks" / "manifests" / "visual" / "classification.json"
DEFAULT_OUTPUT_ROOT = ROOT / "benchmarks" / "visual_style_evaluation"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
CONFIGURATIONS = (
    "control",
    "category-policy",
    "smart-placement",
    "behind-subject",
)
DEFAULT_CONFIGURATIONS = ("control", "category-policy")
STYLE_VERSIONS = tuple(mode.value for mode in CaptionStyleMode)


@dataclass(frozen=True)
class VisualSample:
    id: str
    input_path: Path
    expected_category: ContentCategory | None = None
    split: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class RenderSpec:
    sample: VisualSample
    configuration: str
    output_path: Path
    forced_category: ContentCategory | None = None
    style_preview: bool = False


def stable_video_id(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-_").lower()
    if not result:
        raise ValueError("video id must contain a letter or number")
    return result


def discover_single(path: Path, *, video_id: str | None = None) -> tuple[VisualSample, ...]:
    path = path.resolve()
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"unsupported video extension: {path.suffix or '<none>'}")
    return (VisualSample(stable_video_id(video_id or path.stem), path),)


def discover_directory(path: Path) -> tuple[VisualSample, ...]:
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"video directory not found: {path}")
    videos = sorted(
        (item for item in path.iterdir() if item.is_file() and item.suffix.lower() in VIDEO_SUFFIXES),
        key=lambda item: (item.name.casefold(), str(item)),
    )
    samples = tuple(VisualSample(stable_video_id(item.stem), item.resolve()) for item in videos)
    ids = [sample.id for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("directory contains videos whose filenames resolve to duplicate ids")
    return samples


def _resolve_manifest_video(manifest: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    candidates = (
        manifest.parent / path,
        ROOT / path,
        manifest.parent.parent / path,
    )
    return next((candidate.resolve() for candidate in candidates if candidate.is_file()),
                candidates[0].resolve())


def discover_manifest(
    path: Path,
    *,
    selected_ids: set[str] | None = None,
) -> tuple[VisualSample, ...]:
    """Load either existing manifest shape and always seal final-holdout."""
    path = path.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload.get("samples"), list):
        raw_items = payload["samples"]
        path_key = "video"
        category_key = "expected_category"
    elif isinstance(payload.get("videos"), list):
        raw_items = payload["videos"]
        path_key = "input"
        category_key = "category"
    else:
        raise ValueError("manifest must contain a samples or videos list")

    known_ids: set[str] = set()
    sealed_ids: set[str] = set()
    samples: list[VisualSample] = []
    for raw in raw_items:
        sample_id = stable_video_id(str(raw.get("id", "")))
        if sample_id in known_ids:
            raise ValueError(f"duplicate visual evaluation id: {sample_id}")
        known_ids.add(sample_id)
        split = raw.get("split")
        if split == "final-holdout":
            sealed_ids.add(sample_id)
            continue
        raw_category = raw.get(category_key)
        try:
            expected_category = ContentCategory(raw_category) if raw_category else None
        except ValueError:
            expected_category = None
        samples.append(VisualSample(
            id=sample_id,
            input_path=_resolve_manifest_video(path, str(raw[path_key])),
            expected_category=expected_category,
            split=str(split) if split is not None else None,
            notes=str(raw.get("notes", "")),
        ))

    if selected_ids:
        normalized = {stable_video_id(value) for value in selected_ids}
        requested_sealed = normalized & sealed_ids
        if requested_sealed:
            raise ValueError(
                "final-holdout visual rendering is sealed: "
                + ", ".join(sorted(requested_sealed))
            )
        unknown = normalized - known_ids
        if unknown:
            raise ValueError("unknown manifest id(s): " + ", ".join(sorted(unknown)))
        samples = [sample for sample in samples if sample.id in normalized]
    return tuple(samples)


def plan_renders(
    samples: Iterable[VisualSample],
    output_root: Path,
    *,
    configurations: tuple[str, ...] = DEFAULT_CONFIGURATIONS,
    forced_category: ContentCategory | None = None,
    force_manifest_categories: bool = False,
    preview_categories: tuple[ContentCategory, ...] = (),
) -> tuple[RenderSpec, ...]:
    specs: list[RenderSpec] = []
    for sample in samples:
        sample_root = output_root.resolve() / sample.id
        sample_category = (
            forced_category
            if forced_category is not None
            else sample.expected_category if force_manifest_categories else None
        )
        for configuration in configurations:
            if configuration not in CONFIGURATIONS:
                raise ValueError(f"unknown visual configuration: {configuration}")
            specs.append(RenderSpec(
                sample,
                configuration,
                sample_root / f"{configuration}.mp4",
                sample_category,
            ))
        for category in preview_categories:
            specs.append(RenderSpec(
                sample,
                f"preview-{category.value}",
                sample_root / f"preview-{category.value}.mp4",
                category,
                style_preview=True,
            ))
    return tuple(specs)


def _style_flags(version: CaptionStyleMode) -> dict[str, bool]:
    return {
        "style_v1": version is CaptionStyleMode.EDITORIAL,
        "style_v2": version is CaptionStyleMode.POLISHED,
        "style_v3": version is CaptionStyleMode.DYNAMIC,
    }


def build_evaluation_config(spec: RenderSpec, style_version: CaptionStyleMode) -> tuple[PipelineConfig, Any]:
    flags = _style_flags(style_version)
    config, video_info = build_baseline_config(
        spec.sample.input_path,
        spec.output_path,
        **flags,
    )
    is_control = spec.configuration == "control"
    explicit_smart = spec.configuration == "smart-placement"
    behind_subject = spec.configuration == "behind-subject"
    forced_category = None if is_control else spec.forced_category
    return replace(
        config,
        output_video=spec.output_path,
        content_category=forced_category,
        auto_classify_content=(not is_control and forced_category is None),
        smart_placement=explicit_smart,
        smart_placement_is_manual=explicit_smart,
        behind_subject=behind_subject,
        caption_diagnostics=True,
    ), video_info


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _parse_occlusion_runtime(console_text: str) -> dict[str, Any]:
    match = re.search(
        r"OCCLUSION MASKS: requested=(\d+), available=(\d+), "
        r"temporal_reused=(\d+), normal_fallback=(\d+), malformed=(\d+)",
        console_text,
    )
    values = {
        "requested_mask_frames": 0,
        "available_mask_frames": 0,
        "temporal_mask_reuse_count": 0,
        "occlusion_frame_fallback_count": 0,
        "malformed_mask_count": 0,
    }
    if match:
        values.update(dict(zip(values, (int(value) for value in match.groups()))))
    final = re.search(r"OCCLUSION FINAL: mode=([^,\s]+)", console_text)
    values["final_occlusion_mode"] = final.group(1) if final else "normal"
    return values


def serialize_diagnostics(
    spec: RenderSpec,
    config: PipelineConfig,
    diagnostics: PipelineDiagnostics,
    console_text: str,
) -> dict[str, Any]:
    effective_category = (
        diagnostics.content_classification.category
        if diagnostics.content_classification is not None
        else config.content_category
    )
    policy = diagnostics.caption_behavior_policy
    preference = (
        resolve_placement_preference(
            policy,
            base_hysteresis=config.vision.hysteresis,
        )
        if policy is not None
        else None
    )
    metadata = diagnostics_to_metadata(
        {
            "id": spec.sample.id,
            "category": (
                spec.sample.expected_category.value
                if spec.sample.expected_category is not None
                else "unspecified"
            ),
            "notes": spec.sample.notes,
        },
        config,
        diagnostics,
    )
    base_metrics = calculate_metrics(metadata)
    placements = list(diagnostics.placement_plans)
    placement_switches = sum(
        previous.placement.name != current.placement.name
        for previous, current in zip(placements, placements[1:])
    )
    out_of_frame = sum(
        placement.placement.x < 0
        or placement.placement.y < 0
        or placement.placement.x + placement.placement.width > diagnostics.video_info.width
        or placement.placement.y + placement.placement.height > diagnostics.video_info.height
        for placement in placements
    )
    margin_violations = sum(
        placement.placement.x < diagnostics.resolved_layout.margin_x
        or placement.placement.y < diagnostics.resolved_layout.margin_y
        or placement.placement.x + placement.placement.width
        > diagnostics.video_info.width - diagnostics.resolved_layout.margin_x
        or placement.placement.y + placement.placement.height
        > diagnostics.video_info.height - diagnostics.resolved_layout.margin_y
        for placement in placements
    )
    runtime = _parse_occlusion_runtime(console_text)
    eligible_occlusions = sum(decision.enabled for decision in diagnostics.occlusion_decisions)
    used_occlusions = (
        eligible_occlusions
        if runtime["final_occlusion_mode"] == "behind-subject"
        else 0
    )
    fallback_captions = (
        len(diagnostics.caption_plans)
        if diagnostics.placement_source == "fallback"
        and (config.smart_placement or diagnostics.smart_placement_auto_enabled)
        else 0
    )
    return {
        "schema_version": 1,
        "video_id": spec.sample.id,
        "input_video": str(spec.sample.input_path),
        "output_video": str(spec.output_path),
        "split": spec.sample.split,
        "configuration": spec.configuration,
        "style_preview": spec.style_preview,
        "expected_category": (
            spec.sample.expected_category.value
            if spec.sample.expected_category is not None else None
        ),
        "forced_category": spec.forced_category.value if spec.forced_category else None,
        "effective_category": effective_category.value if effective_category else None,
        "category_mode": "control" if spec.configuration == "control" else (
            "forced" if spec.forced_category is not None else "automatic"
        ),
        "behavior_policy": _json_value(asdict(policy)) if policy else None,
        "placement_preference": _json_value(asdict(preference)) if preference else None,
        "style_version": renderer_mode_identifier(
            select_caption_style_mode(diagnostics.resolved_style)
        ),
        "manual_overrides": {
            "content_category": spec.forced_category.value if spec.forced_category else None,
            "smart_placement": True if spec.configuration == "smart-placement" else None,
            "behind_subject": True if spec.configuration == "behind-subject" else None,
        },
        "objective_statistics": {
            **base_metrics,
            "placement_decision_count": len(placements),
            "placement_switch_count": placement_switches,
            "switches_per_caption_group": (
                placement_switches / len(diagnostics.caption_plans)
                if diagnostics.caption_plans else 0.0
            ),
            "previous_anchor_retention_count": sum(
                placement.anchor_retained for placement in placements
            ),
            "safe_fallback_caption_count": fallback_captions,
            "safe_fallback_rate": (
                fallback_captions / len(diagnostics.caption_plans)
                if diagnostics.caption_plans else 0.0
            ),
            "out_of_frame_placement_count": out_of_frame,
            "safe_margin_violation_count": margin_violations,
            "behind_subject_decision_count": len(diagnostics.occlusion_decisions),
            "behind_subject_eligible_caption_count": eligible_occlusions,
            "behind_subject_actually_used_count": used_occlusions,
            **runtime,
        },
        "placement": {
            "source": diagnostics.placement_source,
            "preferred_regions": list(diagnostics.preferred_placement_regions),
            "smart_enabled": bool(
                config.smart_placement or diagnostics.smart_placement_auto_enabled
            ),
            "smart_auto_enabled": diagnostics.smart_placement_auto_enabled,
            "smart_explicit": spec.configuration == "smart-placement",
            "fallback_reason": diagnostics.placement_fallback_reason or None,
        },
        "occlusion": {
            "requested": config.behind_subject,
            "eligible_caption_count": eligible_occlusions,
            "actually_used_count": used_occlusions,
            "fallback_count": runtime["occlusion_frame_fallback_count"],
            "final_mode": runtime["final_occlusion_mode"],
        },
        "captions": metadata["captions"],
        "final_render_status": "success",
        "error": None,
    }


def failed_render_record(spec: RenderSpec, error: Exception) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "video_id": spec.sample.id,
        "input_video": str(spec.sample.input_path),
        "output_video": str(spec.output_path),
        "split": spec.sample.split,
        "configuration": spec.configuration,
        "style_preview": spec.style_preview,
        "expected_category": (
            spec.sample.expected_category.value
            if spec.sample.expected_category is not None else None
        ),
        "forced_category": spec.forced_category.value if spec.forced_category else None,
        "effective_category": None,
        "category_mode": "control" if spec.configuration == "control" else (
            "forced" if spec.forced_category else "automatic"
        ),
        "behavior_policy": None,
        "placement_preference": None,
        "objective_statistics": {},
        "placement": {},
        "occlusion": {},
        "final_render_status": "failed",
        "error": f"{type(error).__name__}: {error}",
    }


REVIEW_FIELDS = (
    "video_id",
    "expected_or_forced_category",
    "configuration",
    "style_preview",
    "output_path",
    "render_status",
    "placement_switches",
    "switches_per_caption_group",
    "fallback_events",
    "behind_subject_used",
    "reviewer_readability_1_5",
    "reviewer_placement_1_5",
    "reviewer_style_fit_1_5",
    "reviewer_animation_1_5",
    "reviewer_notes",
)


def review_row(record: dict[str, Any]) -> dict[str, Any]:
    metrics = record.get("objective_statistics", {})
    category = record.get("forced_category") or record.get("expected_category") or ""
    return {
        "video_id": record["video_id"],
        "expected_or_forced_category": category,
        "configuration": record["configuration"],
        "style_preview": record["style_preview"],
        "output_path": record["output_video"],
        "render_status": record["final_render_status"],
        "placement_switches": metrics.get("placement_switch_count", ""),
        "switches_per_caption_group": metrics.get("switches_per_caption_group", ""),
        "fallback_events": (
            metrics.get("safe_fallback_caption_count", 0)
            + metrics.get("occlusion_frame_fallback_count", 0)
            if metrics else ""
        ),
        "behind_subject_used": metrics.get("behind_subject_actually_used_count", ""),
        "reviewer_readability_1_5": "",
        "reviewer_placement_1_5": "",
        "reviewer_style_fit_1_5": "",
        "reviewer_animation_1_5": "",
        "reviewer_notes": "",
    }


def write_review_sheet(path: Path, records: Iterable[dict[str, Any]]) -> None:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=REVIEW_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(review_row(record) for record in records)
    write_text_atomic(path, output.getvalue())


def render_category_policy_summary() -> str:
    availability = ", ".join(
        renderer_mode_identifier(version)
        for version in CaptionStyleMode
        if resolve_style_behavior(**_style_flags(version)).allows_behind_subject
    )
    lines = [
        "# Caption category policy reference",
        "",
        "Generated from the current CaptionBehaviorPolicy and PlacementPreference objects.",
        "",
        "| Category | Motion | Keyword emphasis | Editorial | Stability | Preferred regions | Auto smart | Behind-subject | Fallback |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for category in ContentCategory:
        policy = resolve_caption_behavior_policy(category)
        preference = resolve_placement_preference(policy)
        lines.append(
            f"| {category.value} | {policy.motion_intensity.value} | "
            f"{policy.keyword_emphasis.value} | {policy.editorial_allowance.value} | "
            f"{preference.stability.value} | {', '.join(preference.preferred_regions)} | "
            f"{'yes' if preference.auto_smart_placement else 'no'} | "
            f"explicit-only; compatible: {availability} | {preference.safe_fallback.value} |"
        )
    lines.extend([
        "",
        "## Human review scale",
        "",
        "Use 1 (poor), 2 (weak), 3 (acceptable), 4 (good), or 5 (excellent).",
        "Leave a score blank until a human has watched the complete render.",
        "Style-preview rows are artificial assignments and must not be used as accuracy evidence.",
        "",
    ])
    return "\n".join(lines)


def _comparison_pairs(records: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    successful = {
        record["configuration"]: record
        for record in records
        if record["final_render_status"] == "success" and not record["style_preview"]
    }
    pairs = []
    if "control" in successful and "category-policy" in successful:
        pairs.append(("control", "category-policy", "comparison.mp4"))
    if "category-policy" in successful and "smart-placement" in successful:
        pairs.append((
            "category-policy", "smart-placement",
            "comparison-category-vs-smart.mp4",
        ))
    return pairs


def run_evaluation(
    samples: tuple[VisualSample, ...],
    output_root: Path,
    *,
    configurations: tuple[str, ...] = DEFAULT_CONFIGURATIONS,
    style_version: CaptionStyleMode = CaptionStyleMode.DYNAMIC,
    forced_category: ContentCategory | None = None,
    force_manifest_categories: bool = False,
    preview_categories: tuple[ContentCategory, ...] = (),
    comparisons: bool = True,
) -> list[dict[str, Any]]:
    if "behind-subject" in configurations and style_version not in {
        CaptionStyleMode.CLASSIC, CaptionStyleMode.EDITORIAL,
    }:
        raise ValueError("behind-subject evaluation requires --style baseline or v1")
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    specs = plan_renders(
        samples,
        output_root,
        configurations=configurations,
        forced_category=forced_category,
        force_manifest_categories=force_manifest_categories,
        preview_categories=preview_categories,
    )
    records: list[dict[str, Any]] = []
    by_video: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        spec.output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not spec.sample.input_path.is_file():
                raise FileNotFoundError(f"input video not found: {spec.sample.input_path}")
            config, video_info = build_evaluation_config(spec, style_version)
            captured: list[PipelineDiagnostics] = []
            console = io.StringIO()
            with redirect_stdout(console):
                run_pipeline(
                    config,
                    video_info=video_info,
                    diagnostics_callback=captured.append,
                )
            if not captured:
                raise RuntimeError("pipeline completed without diagnostics")
            record = serialize_diagnostics(spec, config, captured[0], console.getvalue())
        except Exception as exc:
            record = failed_render_record(spec, exc)
        records.append(record)
        by_video.setdefault(spec.sample.id, []).append(record)

    for sample in samples:
        sample_records = by_video.get(sample.id, [])
        comparisons_status = []
        if comparisons:
            for left, right, filename in _comparison_pairs(sample_records):
                left_record = next(item for item in sample_records if item["configuration"] == left)
                right_record = next(item for item in sample_records if item["configuration"] == right)
                output = output_root / sample.id / filename
                try:
                    create_comparison_video(
                        Path(left_record["output_video"]),
                        Path(right_record["output_video"]),
                        output,
                        left_label=left,
                        right_label=right,
                    )
                    comparisons_status.append({"output": str(output), "status": "success"})
                except Exception as exc:
                    comparisons_status.append({
                        "output": str(output),
                        "status": "skipped",
                        "reason": f"{type(exc).__name__}: {exc}",
                    })
        write_json(output_root / sample.id / "diagnostics.json", {
            "schema_version": 1,
            "video_id": sample.id,
            "renders": sample_records,
            "comparisons": comparisons_status,
        })

    write_review_sheet(output_root / "review_sheet.csv", records)
    write_text_atomic(
        output_root / "category_policy_summary.md",
        render_category_policy_summary(),
    )
    write_json(output_root / "run_summary.json", {
        "schema_version": 1,
        "style_version": renderer_mode_identifier(style_version),
        "sample_count": len(samples),
        "render_count": len(records),
        "successful_render_count": sum(
            record["final_render_status"] == "success" for record in records
        ),
        "failed_render_count": sum(
            record["final_render_status"] == "failed" for record in records
        ),
        "configurations": list(configurations),
        "preview_categories": [category.value for category in preview_categories],
    })
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Evaluate one video.")
    source.add_argument("--directory", type=Path, help="Evaluate videos directly inside a directory.")
    source.add_argument("--manifest", type=Path, help="Evaluate non-sealed manifest entries.")
    parser.add_argument("--video-id", action="append", dest="video_ids")
    force = parser.add_mutually_exclusive_group()
    force.add_argument("--force-category", choices=[item.value for item in ContentCategory])
    force.add_argument("--force-manifest-categories", action="store_true")
    parser.add_argument(
        "--preview-categories", nargs="+", default=[],
        choices=[item.value for item in ContentCategory],
    )
    parser.add_argument(
        "--configuration", action="append", choices=CONFIGURATIONS,
        dest="configurations",
    )
    parser.add_argument("--style", choices=STYLE_VERSIONS, default=CaptionStyleMode.DYNAMIC.value)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--no-comparisons", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.input and args.video_ids and len(args.video_ids) > 1:
        parser.error("a single input accepts at most one --video-id")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.input:
            samples = discover_single(
                args.input,
                video_id=args.video_ids[0] if args.video_ids else None,
            )
        elif args.directory:
            samples = discover_directory(args.directory)
        else:
            samples = discover_manifest(
                args.manifest or DEFAULT_MANIFEST,
                selected_ids=set(args.video_ids or []) or None,
            )
        configurations = tuple(args.configurations or DEFAULT_CONFIGURATIONS)
        forced = ContentCategory(args.force_category) if args.force_category else None
        previews = tuple(ContentCategory(value) for value in args.preview_categories)
        specs = plan_renders(
            samples,
            args.output_root,
            configurations=configurations,
            forced_category=forced,
            force_manifest_categories=args.force_manifest_categories,
            preview_categories=previews,
        )
        if args.dry_run:
            for spec in specs:
                print(f"{spec.sample.id}: {spec.configuration} -> {spec.output_path}")
            print(f"Dry run: {len(samples)} video(s), {len(specs)} render(s)")
            return 0
        records = run_evaluation(
            samples,
            args.output_root,
            configurations=configurations,
            style_version=CaptionStyleMode(args.style),
            forced_category=forced,
            force_manifest_categories=args.force_manifest_categories,
            preview_categories=previews,
            comparisons=not args.no_comparisons,
        )
        successes = sum(record["final_render_status"] == "success" for record in records)
        print(
            f"Visual evaluation complete: {successes}/{len(records)} renders succeeded. "
            f"Artifacts: {args.output_root.resolve()}"
        )
        return 0 if successes else 1
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
