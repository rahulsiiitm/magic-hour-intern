"""Shared manifest, metadata, metric, and report helpers for benchmarks."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from magic_hour_subtitles._2_speech.caption_chunker import MAX_WORDS, PORTRAIT_MAX_WORDS
from magic_hour_subtitles._2_speech.chunking_rules import AVOID_END_WORDS
from magic_hour_subtitles.core.models import PipelineConfig, PipelineDiagnostics
from magic_hour_subtitles._3_creative.placement.placement import CANDIDATE_NAMES, HEAD_SAFE_THRESHOLD, ADAPTIVE_HEAD_SAFE_THRESHOLD
from magic_hour_subtitles._3_creative.style.styles import get_word_font_role, style_metadata
from magic_hour_subtitles._3_creative.style.style_resolver import (
    CaptionStyleMode,
    resolve_style_behavior,
    select_caption_style_mode,
)
from magic_hour_subtitles.core.models import FontRole
from magic_hour_subtitles._3_creative.typography.typography import resolve_font_pair


MICRO_CAPTION_SECONDS = 0.55
LONG_CAPTION_SECONDS = 2.4
EXTREMELY_SHORT_WORD_SECONDS = 0.08
UNUSUALLY_LONG_GAP_SECONDS = 0.8
MANIFEST_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


@dataclass(frozen=True)
class BenchmarkStyleVariant:
    """Filesystem and display metadata for one existing benchmark variant."""

    version: CaptionStyleMode
    output_subfolder: str
    metadata_suffix: str
    report_suffix: str
    comparison_suffix: str
    summary_filename: str
    left_label: str
    right_label: str
    dry_run_label: str
    generation_label: str


BENCHMARK_STYLE_VARIANTS = {
    CaptionStyleMode.CLASSIC: BenchmarkStyleVariant(
        CaptionStyleMode.CLASSIC, "baseline_outputs", "_baseline.json", ".md",
        "_comparison.mp4", "summary.md", "Magic Hour", "Veed", "[DRY RUN]", "baseline",
    ),
    CaptionStyleMode.EDITORIAL: BenchmarkStyleVariant(
        CaptionStyleMode.EDITORIAL, "style_v1_outputs", "_style_v1.json", "_style_v1.md",
        "_style_v1_comparison.mp4", "summary_style_v1.md", "Magic Hour V1", "Veed",
        "[DRY RUN STYLE V1]", "Style V1 output",
    ),
    CaptionStyleMode.POLISHED: BenchmarkStyleVariant(
        CaptionStyleMode.POLISHED, "style_v2_outputs", "_style_v2.json", "_style_v2.md",
        "_style_v2_comparison.mp4", "summary_style_v2.md", "MAGIC HOUR STYLE V2", "Veed",
        "[DRY RUN STYLE V2]", "Style V2 output",
    ),
    CaptionStyleMode.DYNAMIC: BenchmarkStyleVariant(
        CaptionStyleMode.DYNAMIC, "style_v3_outputs", "_style_v3.json", "_style_v3.md",
        "_style_v3_comparison.mp4", "summary_style_v3.md", "MAGIC HOUR STYLE V3", "VEED",
        "[DRY RUN STYLE V3]", "Style V3 output",
    ),
}


def resolve_benchmark_style_variant(
    *,
    style_v1: bool = False,
    style_v2: bool = False,
    style_v3: bool = False,
) -> BenchmarkStyleVariant:
    if sum((style_v1, style_v2, style_v3)) > 1:
        raise ValueError("Choose only one of --style-v1, --style-v2 and --style-v3.")
    return BENCHMARK_STYLE_VARIANTS[select_caption_style_mode(
        style_v1=style_v1,
        style_v2=style_v2,
        style_v3=style_v3,
    )]


def load_manifest(path: Path) -> list[dict[str, str]]:
    """Load and validate a benchmark manifest."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Benchmark manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in benchmark manifest {path}: {exc}"
        ) from exc

    videos = payload.get("videos") if isinstance(payload, dict) else None
    if not isinstance(videos, list):
        raise ValueError("Benchmark manifest must contain a 'videos' array.")

    validated: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, video in enumerate(videos):
        if not isinstance(video, dict):
            raise ValueError(f"Manifest video #{index + 1} must be an object.")
        video_id = video.get("id")
        input_path = video.get("input")
        category = video.get("category")
        if not isinstance(video_id, str) or not MANIFEST_ID.fullmatch(video_id):
            raise ValueError(
                f"Manifest video #{index + 1} has an invalid 'id'. "
                "Use letters, numbers, underscores, and hyphens only."
            )
        if video_id in seen:
            raise ValueError(f"Duplicate benchmark video id: {video_id}")
        if not isinstance(input_path, str) or not input_path.strip():
            raise ValueError(f"Manifest video '{video_id}' needs a non-empty 'input'.")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(
                f"Manifest video '{video_id}' needs a non-empty 'category'."
            )
        notes = video.get("notes", "")
        if not isinstance(notes, str):
            raise ValueError(f"Manifest video '{video_id}' has non-string 'notes'.")
        seen.add(video_id)
        validated.append({
            "id": video_id,
            "input": input_path,
            "category": category,
            "notes": notes,
        })
    return validated


def repository_root(manifest_path: Path) -> Path:
    """Locate the checkout independently of manifest directory depth."""
    for parent in manifest_path.resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "magic_hour_subtitles").is_dir():
            return parent
    # Temporary standalone manifests retain their previous resolution base.
    return manifest_path.resolve().parent.parent


def resolve_manifest_input(manifest_path: Path, input_value: str) -> Path:
    path = Path(input_value)
    if not path.is_absolute():
        path = repository_root(manifest_path) / path
    return path.resolve()


def select_videos(
    videos: list[dict[str, str]],
    selected_ids: set[str] | None,
) -> list[dict[str, str]]:
    """Filter manifest videos and fail before doing work for unknown IDs."""
    if not selected_ids:
        return videos
    known = {video["id"] for video in videos}
    unknown = sorted(selected_ids - known)
    if unknown:
        raise ValueError(
            "Unknown benchmark video id(s): "
            f"{', '.join(unknown)}. Available ids: {', '.join(sorted(known)) or 'none'}."
        )
    return [video for video in videos if video["id"] in selected_ids]


def diagnostics_to_metadata(
    video: dict[str, str],
    config: PipelineConfig,
    diagnostics: PipelineDiagnostics,
) -> dict[str, Any]:
    """Convert pipeline objects to stable, JSON-safe benchmark metadata."""
    placements = {
        id(item.caption_plan): item for item in diagnostics.placement_plans
    }
    placement_segments = {}
    for item in diagnostics.placement_plans:
        if item.display_start is not None:
            placement_segments.setdefault(id(item.caption_plan), []).append(item)
    occlusions = {
        id(item.caption_plan): item for item in diagnostics.occlusion_decisions
    }
    caption_rows: list[dict[str, Any]] = []
    previous_placement: str | None = None
    for plan in diagnostics.caption_plans:
        caption = plan.caption
        placement = placements.get(id(plan))
        occlusion = occlusions.get(id(plan))
        selected = placement.placement.name if placement else None
        selected_person_overlap = (
            placement.person_overlaps.get(selected, 0.0)
            if placement and selected else None
        )
        selected_foreground_overlap = (
            placement.foreground_overlaps.get(selected, selected_person_overlap or 0.0)
            if placement and selected else None
        )
        selected_head_overlap = (
            placement.head_overlaps.get(selected, 0.0)
            if placement and selected else None
        )
        changed = (
            previous_placement is not None
            and selected is not None
            and selected != previous_placement
        )
        segments = placement_segments.get(id(plan), [])
        if segments:
            selected_person_overlap = max(p.person_overlaps.get(p.placement.name, 0.) for p in segments)
            selected_foreground_overlap = max(p.foreground_overlaps.get(p.placement.name, 0.) for p in segments)
            selected_head_overlap = max(p.head_overlaps.get(p.placement.name, 0.) for p in segments)
        caption_rows.append({
            "text": caption.text,
            "start": caption.start,
            "end": caption.end,
            "duration": caption.end - caption.start,
            "word_count": len(caption.words),
            "words": [word.text for word in caption.words],
            "tone": plan.tone.value,
            "hero_word": (
                next((word.text for index, word in enumerate(caption.words)
                      if get_word_font_role(plan, index, diagnostics.resolved_style)
                      is FontRole.HIGHLIGHT), None)
            ),
            "keywords": plan.keywords,
            "emphasized_words": [word for word, _kind in plan.expressions],
            "expressions": [
                {"word": word, "type": kind.value}
                for word, kind in plan.expressions
            ],
            "placement": selected,
            "baseline_placement": (
                placement.baseline_placement if placement else None
            ),
            "placement_moved": (
                selected != placement.baseline_placement
                if placement and selected and placement.baseline_placement in CANDIDATE_NAMES else None
            ),
            "placement_changed_from_previous": changed,
            "placement_reason": placement.change_reason if placement else None,
            "person_present": placement.person_present if placement else None,
            "person_overlap": selected_person_overlap,
            "foreground_overlap": selected_foreground_overlap,
            "foreground_type": placement.foreground_type if placement else None,
            "head_overlap": selected_head_overlap,
            "protected_head_conflict": (
                selected_head_overlap > (ADAPTIVE_HEAD_SAFE_THRESHOLD if segments else HEAD_SAFE_THRESHOLD)
                if selected_head_overlap is not None else None
            ),
            "behind_subject": occlusion.enabled if occlusion else False,
            "behind_subject_reason": occlusion.reason if occlusion else None,
            "caption_occlusion": occlusion.caption_occlusion if occlusion else None,
        })
        if segments:
            caption_rows[-1]["placement_segments"] = [
                {"start": p.display_start, "end": p.display_end, "placement": p.placement.name,
                 "x": p.placement.x, "y": p.placement.y,
                 "width": p.placement.width, "height": p.placement.height,
                 "reason": p.change_reason} for p in segments
            ]
        if selected is not None:
            previous_placement = selected

    info = diagnostics.video_info
    style_behavior = resolve_style_behavior(diagnostics.resolved_style)
    return {
        "schema_version": 1,
        "video_id": video["id"],
        "category": video["category"],
        "notes": video.get("notes", ""),
        "input_video": str(Path(config.input_video)),
        "output_video": str(Path(config.output_video)),
        "duration": info.duration,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "processing_time_seconds": diagnostics.processing_seconds,
        "configuration": {
            "dynamic_captions": (
                config.dynamic_captions or style_behavior.force_dynamic_captions
            ),
            "smart_placement": (
                config.smart_placement or style_behavior.force_smart_placement
            ),
            "behind_subject": (
                config.behind_subject and style_behavior.allows_behind_subject
            ),
            "segmentation_compositing": (
                config.behind_subject and style_behavior.allows_behind_subject
            ),
            "language": config.language,
            "whisper_model": config.whisper_model,
            "style": style_metadata(diagnostics.resolved_style),
            "typography": (resolve_font_pair(diagnostics.resolved_style.font_pair).to_metadata()
                           if diagnostics.resolved_style.font_pair is not None else None),
            "typography_routing": diagnostics.typography_selection,
            "layout": vars(diagnostics.resolved_layout),
        },
        "words": [
            {
                "text": word.text,
                "start": word.start,
                "end": word.end,
                "duration": word.end - word.start,
                "confidence": word.confidence,
                "asr_start": word.asr_start,
                "asr_end": word.asr_end,
                "aligned_start": word.aligned_start,
                "aligned_end": word.aligned_end,
                "alignment_score": word.alignment_score,
                "alignment_source": word.alignment_source,
            }
            for word in diagnostics.words
        ],
        "captions": caption_rows,
    }


def calculate_metrics(metadata: dict[str, Any]) -> dict[str, Any]:
    """Calculate deterministic engineering metrics from baseline metadata."""
    words = metadata.get("words", [])
    captions = metadata.get("captions", [])
    counts = [int(item.get("word_count", len(item.get("words", [])))) for item in captions]
    durations = [float(item.get("duration", item["end"] - item["start"])) for item in captions]
    boundary_pauses = [
        max(0.0, float(captions[index]["start"]) - float(captions[index - 1]["end"]))
        for index in range(1, len(captions))
    ]
    segments = [segment for caption in captions for segment in caption.get("placement_segments", [])]
    placement_changes = (sum(a["placement"] != b["placement"] for a, b in zip(segments, segments[1:]))
                         if segments else sum(item.get("placement_changed_from_previous") is True for item in captions))
    return {
        "word_count": len(words),
        "caption_count": len(captions),
        "average_words_per_caption": _average(counts),
        "min_words_per_caption": min(counts, default=0),
        "max_words_per_caption": max(counts, default=0),
        "average_caption_duration": _average(durations),
        "min_caption_duration": min(durations, default=0.0),
        "max_caption_duration": max(durations, default=0.0),
        "micro_caption_count": sum(value < MICRO_CAPTION_SECONDS for value in durations),
        "long_caption_count": sum(value > LONG_CAPTION_SECONDS for value in durations),
        "one_word_caption_count": sum(value == 1 for value in counts),
        "average_boundary_pause": _average(boundary_pauses),
        "placement_change_count": placement_changes,
        "placement_move_count": sum(item.get("placement_moved") is True for item in captions),
        "behind_subject_count": sum(item.get("behind_subject") is True for item in captions),
    }


def awkward_caption_ending(caption: dict[str, Any]) -> bool:
    words = caption.get("words", [])
    if not words:
        return False
    normalized = re.sub(r"[^\w']", "", str(words[-1]).lower())
    return normalized in AVOID_END_WORDS


def build_diagnostics(metadata: dict[str, Any]) -> dict[str, list[str]]:
    words = metadata.get("words", [])
    captions = metadata.get("captions", [])
    timing: list[str] = []
    chunking: list[str] = []
    visual: list[str] = []

    for index, word in enumerate(words, start=1):
        duration = float(word["end"]) - float(word["start"])
        if duration <= 0:
            timing.append(f"Word {index} `{word['text']}` has non-positive duration ({duration:.3f}s).")
        elif duration < EXTREMELY_SHORT_WORD_SECONDS:
            timing.append(f"Word {index} `{word['text']}` is extremely short ({duration:.3f}s).")
        if index > 1:
            gap = float(word["start"]) - float(words[index - 2]["end"])
            if gap > UNUSUALLY_LONG_GAP_SECONDS:
                timing.append(f"Gap before word {index} `{word['text']}` is unusually long ({gap:.3f}s).")
            elif gap < -0.05:
                timing.append(f"Word {index} `{word['text']}` overlaps the previous word by {-gap:.3f}s.")

    portrait = int(metadata.get("height", 0)) > int(metadata.get("width", 0))
    configured_limit = PORTRAIT_MAX_WORDS if portrait else MAX_WORDS
    for index, caption in enumerate(captions, start=1):
        duration = float(caption.get("duration", caption["end"] - caption["start"]))
        count = int(caption.get("word_count", len(caption.get("words", []))))
        label = f"Caption {index} `{caption.get('text', '')}`"
        if duration <= 0:
            timing.append(f"{label} has non-positive duration ({duration:.3f}s).")
        elif duration < MICRO_CAPTION_SECONDS:
            timing.append(f"{label} may flash too quickly ({duration:.3f}s).")
        if count == 1:
            chunking.append(f"{label} is a one-word caption.")
        if awkward_caption_ending(caption):
            chunking.append(f"{label} ends with an awkward function word.")
        if count > configured_limit:
            chunking.append(f"{label} exceeds the {configured_limit}-word limit ({count} words).")
        if 0 < duration < MICRO_CAPTION_SECONDS:
            chunking.append(f"{label} is shorter than {MICRO_CAPTION_SECONDS:.2f}s.")
        if count >= 2 and duration / count < 0.10:
            chunking.append(f"{label} has very little display time per word ({duration / count:.3f}s).")
        if caption.get("person_overlap") is not None and caption["person_overlap"] > 0:
            visual.append(f"{label} intersects a person ({caption['person_overlap']:.3f} overlap).")
        if caption.get("foreground_overlap") is not None and caption["foreground_overlap"] > 0:
            visual.append(f"{label} intersects foreground ({caption['foreground_overlap']:.3f} overlap).")
        if caption.get("protected_head_conflict") is True:
            visual.append(f"{label} conflicts with the protected head region.")
        if caption.get("placement_changed_from_previous") is True:
            visual.append(f"{label} changes placement to `{caption.get('placement')}`.")
        if caption.get("behind_subject") is True:
            visual.append(f"{label} uses behind-subject compositing.")

    if captions and not any(item.get("placement") for item in captions):
        visual.append("Placement metadata is unavailable for this run.")
    return {"timing": timing, "chunking": chunking, "visual": visual}


def render_video_report(
    video: dict[str, str],
    metadata: dict[str, Any],
    *,
    veed_available: bool,
) -> str:
    metrics = calculate_metrics(metadata)
    diagnostics = build_diagnostics(metadata)
    lines = [
        f"# Benchmark: {video['id']}",
        "",
        f"- Category: `{video['category']}`",
        f"- Notes: {video.get('notes') or 'None'}",
        f"- Veed output available: {'Yes' if veed_available else 'No'}",
        "",
        "## Pipeline metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    metric_labels = [
        ("Words", "word_count", "d"), ("Captions", "caption_count", "d"),
        ("Average words/caption", "average_words_per_caption", ".2f"),
        ("Min words/caption", "min_words_per_caption", "d"),
        ("Max words/caption", "max_words_per_caption", "d"),
        ("Average caption duration (s)", "average_caption_duration", ".3f"),
        ("Min caption duration (s)", "min_caption_duration", ".3f"),
        ("Max caption duration (s)", "max_caption_duration", ".3f"),
        ("Captions shorter than 0.55s", "micro_caption_count", "d"),
        ("Captions longer than 2.4s", "long_caption_count", "d"),
        ("One-word captions", "one_word_caption_count", "d"),
        ("Average pause at caption boundaries (s)", "average_boundary_pause", ".3f"),
        ("Placement changes", "placement_change_count", "d"),
        ("Captions moved from baseline placement", "placement_move_count", "d"),
        ("Behind-subject events", "behind_subject_count", "d"),
    ]
    for label, key, spec in metric_labels:
        lines.append(f"| {label} | {format(metrics[key], spec)} |")

    for title, key in [
        ("Timing diagnostics", "timing"),
        ("Chunking diagnostics", "chunking"),
        ("Visual / placement diagnostics", "visual"),
    ]:
        lines.extend(["", f"## {title}", ""])
        findings = diagnostics[key]
        lines.extend(f"- {finding}" for finding in findings)
        if not findings:
            lines.append("- No deterministic warnings triggered.")

    lines.extend([
        "", "## Human review against Veed", "",
        "Scores are intentionally blank for manual review.", "",
        "| Metric | Magic Hour | Veed | Notes |",
        "| --- | --- | --- | --- |",
        "| Timing | /10 | /10 | |",
        "| Chunking | /10 | /10 | |",
        "| Typography | /10 | /10 | |",
        "| Animation | /10 | /10 | |",
        "| Placement | /10 | /10 | |",
        "| Stability | /10 | /10 | |",
        "| Subject interaction | /10 | /10 | |",
        "| Overall polish | /10 | /10 | |",
        "", "### Top 3 observed gaps", "", "1. ", "2. ", "3. ",
        "", "### Priority fixes", "", "1. ", "2. ", "3. ", "",
    ])
    return "\n".join(lines)


def render_summary(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Benchmark summary", "",
        "| Video | Category | Words | Captions | Avg words/caption | Micro captions | Placement changes | Veed available |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        metrics = row["metrics"]
        lines.append(
            f"| {row['id']} | {row['category']} | {metrics['word_count']} | "
            f"{metrics['caption_count']} | {metrics['average_words_per_caption']:.2f} | "
            f"{metrics['micro_caption_count']} | {metrics['placement_change_count']} | "
            f"{'Yes' if row['veed_available'] else 'No'} |"
        )
    lines.extend([
        "", "## Overall Veed Gap Analysis", "",
        "### Most common weaknesses", "",
        "### Highest-priority engineering changes", "",
        "### Things already comparable to Veed", "",
    ])
    return "\n".join(lines)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2) + "\n")


def write_text_atomic(path: Path, content: str) -> None:
    """Atomically replace a UTF-8 text artifact after a complete write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def staged_media_path(final_path: Path) -> Path:
    """Return a unique same-directory path suitable for an in-progress media file."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    return final_path.with_name(
        f".{final_path.stem}.{uuid.uuid4().hex}.tmp{final_path.suffix}"
    )


def commit_staged_media(staged_path: Path, final_path: Path) -> None:
    """Atomically promote a completed media artifact to its final path."""
    if not staged_path.is_file():
        raise RuntimeError(f"Expected generated media was not created: {staged_path}")
    os.replace(staged_path, final_path)


def _average(values: list[int] | list[float]) -> float:
    return float(mean(values)) if values else 0.0
