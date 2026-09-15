"""Evaluate production content profiles per axis on labelled local videos."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from enum import Enum
import json
from pathlib import Path
from typing import Any

from magic_hour_subtitles.content_classification import GenreFusion
from magic_hour_subtitles.content_profile import (
    ContentFormat,
    ContentStyleProfiler,
    PresentationFormat,
    ProfileTone,
    SpeakerMode,
    resolve_layout_category,
    resolve_podcast_category,
)
from magic_hour_subtitles.creative_profile import (
    CreativeProfiler,
    VisualCharacter,
    sample_visual_intent,
)
from magic_hour_subtitles.ffmpeg import get_video_info
from magic_hour_subtitles.palette_registry import resolve_profile_palette
from magic_hour_subtitles.semantic_genre import build_transcript_classifier
from magic_hour_subtitles.style_profiles import (
    ContentCategory,
    resolve_podcast_format,
)
from magic_hour_subtitles.template_registry import resolve_production_template
from magic_hour_subtitles.transcriber import transcribe
from magic_hour_subtitles.transcript_normalizer import normalize_transcript_words
from magic_hour_subtitles.visual_genre import (
    CategoryVisualGenreClassifier,
    classify_video_visual,
)


DEFAULT_MANIFEST = Path("benchmarks/production_profiles/development_manifest.json")
AXES = (
    "primary_format",
    "category",
    "presentation_format",
    "visual_character",
    "tone",
    "speaker_mode",
)


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def load_manifest(path: Path) -> tuple[dict[str, Any], ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("split") != "development":
        raise ValueError("production profile benchmark must identify its development split")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("production profile manifest must contain samples")

    seen: set[str] = set()
    validated = []
    for sample in samples:
        sample_id = str(sample.get("id", "")).strip()
        if not sample_id or sample_id in seen:
            raise ValueError("sample ids must be non-empty and unique")
        video = (path.parent / sample["video"]).resolve()
        if not video.is_file():
            raise FileNotFoundError(f"Profile benchmark video not found: {video}")
        ContentFormat(sample["expected_primary_format"])
        ContentCategory(sample["expected_category"])
        PresentationFormat(sample["expected_presentation_format"])
        VisualCharacter(sample["expected_visual_character"])
        ProfileTone(sample["expected_tone"])
        SpeakerMode(sample["expected_speaker_mode"])
        seen.add(sample_id)
        validated.append({**sample, "video_path": video})
    return tuple(validated)


def score_axes(sample: dict[str, Any], actual: dict[str, str]) -> dict[str, bool]:
    return {
        axis: actual[axis] == sample[f"expected_{axis}"]
        for axis in AXES
    }


def evaluate_sample(
    sample: dict[str, Any],
    *,
    classifier_mode: str,
    model_size: str,
    device: str,
    compute_type: str,
    transcript_classifier: Any | None = None,
    visual_classifier: Any | None = None,
) -> dict[str, Any]:
    video = sample["video_path"]
    info = get_video_info(video)
    words = normalize_transcript_words(transcribe(
        video,
        language="en",
        model_size=model_size,
        device=device,
        compute_type=compute_type,
    ))
    transcript_model = transcript_classifier or build_transcript_classifier(classifier_mode)
    transcript = transcript_model.classify(words)
    visual = classify_video_visual(
        video,
        info.duration,
        classifier=visual_classifier,
    )
    classification = GenreFusion().fuse(transcript, visual)
    density, character = sample_visual_intent(video, info.duration)
    creative = CreativeProfiler().profile(
        words,
        classification.category,
        category_confidence=classification.confidence,
        visual_density=density,
        visual_character=character,
    )
    profile = ContentStyleProfiler().profile(
        words,
        creative,
        classification=classification,
        language="en",
    )
    layout_category = resolve_layout_category(profile)
    podcast_category = resolve_podcast_category(profile)
    podcast_format, podcast_source = resolve_podcast_format(
        podcast_category,
        info.duration,
    )
    template = resolve_production_template(profile, podcast_format=podcast_format)
    palette = resolve_profile_palette(profile)

    actual = {
        "primary_format": profile.primary_format.value,
        "category": profile.category.value,
        "presentation_format": profile.presentation_format.value,
        "visual_character": profile.visual_character.value,
        "tone": profile.tone.value,
        # Speaker mode remains unknown until diarization is integrated.
        "speaker_mode": profile.speaker_mode.value,
    }
    expected = {axis: sample[f"expected_{axis}"] for axis in AXES}
    return {
        "id": sample["id"],
        "video": str(video),
        "expected": expected,
        "actual": actual,
        "axis_matches": score_axes(sample, actual),
        "transcript_prediction": _json_value(asdict(transcript)),
        "visual_prediction": _json_value(asdict(visual)),
        "fused_prediction": _json_value(asdict(classification)),
        "profile": _json_value(asdict(profile)),
        "routing": {
            "semantic_category": profile.category.value,
            "layout_category": layout_category.value,
            "podcast_format": getattr(podcast_format, "value", None),
            "podcast_format_source": podcast_source,
            "template": _json_value(asdict(template)),
            "palette": _json_value(asdict(palette)),
        },
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        axis: {
            "correct": sum(result["axis_matches"][axis] for result in results),
            "total": len(results),
            "accuracy": (
                sum(result["axis_matches"][axis] for result in results) / len(results)
                if results else 0.0
            ),
        }
        for axis in AXES
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--mode", choices=("heuristic", "semantic", "hybrid"), default="heuristic")
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    samples = load_manifest(args.manifest)
    transcript_classifier = build_transcript_classifier(args.mode)
    visual_classifier = CategoryVisualGenreClassifier()
    results = []
    for index, sample in enumerate(samples, 1):
        print(f"[{index}/{len(samples)}] {sample['id']}", flush=True)
        result = evaluate_sample(
            sample,
            classifier_mode=args.mode,
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
            transcript_classifier=transcript_classifier,
            visual_classifier=visual_classifier,
        )
        results.append(result)
        matches = ", ".join(
            f"{axis}={'pass' if passed else 'FAIL'}"
            for axis, passed in result["axis_matches"].items()
        )
        print(f"  {matches}", flush=True)

    payload = {
        "manifest": str(args.manifest),
        "classifier_mode": args.mode,
        "speaker_mode_status": "unavailable: diarization is not integrated",
        "summary": summarize(results),
        "results": results,
    }
    rendered = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(json.dumps(payload["summary"], indent=2))
        print(f"report: {args.output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
