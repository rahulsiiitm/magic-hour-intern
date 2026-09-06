"""Run the final evaluation-only ASR segment representation ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magic_hour_subtitles.content_classification import GenreFusion, GenrePrediction, VideoGenre
from magic_hour_subtitles.models import Word
from magic_hour_subtitles.transcript_normalizer import normalize_transcript_words
from scripts.evaluate_visual_classification import _video_path, load_manifest, select_evaluation_samples
from scripts.transcript_description_experiments import (
    MINILM_CHECKPOINT,
    TRANSCRIPT_MIN_MARGIN,
    TRANSCRIPT_MIN_SCORE,
    SharedMiniLMDescriptionEngine,
)
from scripts.transcript_segment_experiments import (
    DESCRIPTION_SETS,
    REPRESENTATIONS,
    SEGMENT_TOP_K,
    add_hybrid_results,
    annotate_changes,
    evaluate_segment_sample,
    strongest_correct_segment_evidence,
    summarize_config,
)


DEFAULT_OUTPUT = Path("benchmarks/reports/transcript_segment_evaluation.json")
DEFAULT_FUSION_REPORT = Path("benchmarks/reports/genre_fusion_evaluation.json")
FOCUS_IDS = (
    "green-interview-excerpt",
    "tom-holland-interview",
    "ai-spend-podcast",
    "christine-personal-story",
    "equal-opportunity-explainer",
    "nasa-spectral-tube-explainer",
    "bucket-wheel-explainer",
    "minecraft-collapse-gameplay",
)
PODCAST_FOCUS_GENRES = (
    "interview", "podcast", "personal-story", "how-to", "challenge",
)


def transcribe_video_with_segments(whisper, path):
    """Return existing full normalization plus normalized ASR segment texts."""
    try:
        raw_segments, _ = whisper.transcribe(
            str(path), language="en", word_timestamps=True,
        )
        all_words = []
        segment_texts = []
        for segment in raw_segments:
            words = [
                Word(item.word.strip(), item.start, item.end)
                for item in segment.words or ()
                if item.word.strip()
            ]
            all_words.extend(words)
            normalized = normalize_transcript_words(words)
            segment_texts.append(" ".join(word.text for word in normalized))
        full = " ".join(word.text for word in normalize_transcript_words(all_words))
        return full, tuple(segment_texts), None
    except Exception as exc:
        return "", (), f"{type(exc).__name__}: {exc}"


def _config_names():
    return tuple(
        f"{description}/{representation}"
        for description in DESCRIPTION_SETS
        for representation in REPRESENTATIONS
    )


def select_best_segment_config(summaries: dict) -> str:
    """Select globally, prioritizing category hits then safety and ranking."""
    candidates = [name for name in _config_names() if not name.endswith("/full-transcript")]
    priority = {name: -index for index, name in enumerate(candidates)}
    return max(candidates, key=lambda name: (
        summaries[name]["accepted_category_hits"],
        -summaries[name]["high_confidence_error_count"],
        summaries[name]["pre_gating_top1_category_hits"],
        summaries[name]["top3_correct_category_hits"],
        -summaries[name]["unknown_count"],
        summaries[name]["accepted_genre_hits"],
        priority[name],
    ))


def _strongest_genre_segment(row, description_name, genre_name, engine):
    descriptions = DESCRIPTION_SETS[description_name]
    best = None
    for segment in row["segments"]:
        ranking = engine.rank(
            segment["text"], tuple(descriptions), descriptions,
        )
        candidate = next(item for item in ranking if item.genre.value == genre_name)
        item = {
            "segment_index": segment["index"],
            "segment_text": segment["text"],
            "score": candidate.score,
        }
        if best is None or item["score"] > best["score"]:
            best = item
    return best


def focused_evidence(rows, best_config, engine):
    by_id = {row["id"]: row for row in rows}
    description_name = best_config.split("/", 1)[0]
    result = []
    for sample_id in FOCUS_IDS:
        row = by_id.get(sample_id)
        if row is None:
            continue
        baseline_name = f"{description_name}/full-transcript"
        baseline = row["configs"][baseline_name]
        experiment = row["configs"][best_config]
        if not baseline["semantic"]["category_match"] and experiment["semantic"]["category_match"]:
            outcome = "improvement"
        elif baseline["semantic"]["category_match"] and not experiment["semantic"]["category_match"]:
            outcome = "regression"
        else:
            outcome = "neutral"
        item = {
            "id": sample_id,
            "segment_count": row["segment_count"],
            "expected_category": row["expected_category"],
            "full_transcript_top3": baseline["top3"],
            "best_experimental_top3": experiment["top3"],
            "strongest_correct_segment": strongest_correct_segment_evidence(
                row, best_config, engine,
            ),
            "result": experiment["semantic"],
            "outcome": outcome,
        }
        if sample_id in FOCUS_IDS[:3]:
            item["focus_genre_segments"] = {
                genre: _strongest_genre_segment(
                    row, description_name, genre, engine,
                )
                for genre in PODCAST_FOCUS_GENRES
            }
        result.append(item)
    return result


def hybrid_comparison(rows, best_config):
    semantic = summarize_config(rows, best_config)
    hybrid = summarize_config(rows, best_config, mode="hybrid")
    changes = []
    for row in rows:
        before = row["configs"][best_config]["semantic"]
        after = row["configs"][best_config]["hybrid"]
        if before["category"] == after["category"]:
            continue
        if not before["category_match"] and after["category_match"]:
            outcome = "improvement"
        elif before["category_match"] and not after["category_match"]:
            outcome = "regression"
        else:
            outcome = "changed-neutral"
        changes.append({"id": row["id"], "outcome": outcome})
    return {"semantic": semantic, "hybrid": hybrid, "changed_samples": changes}


def frozen_visual_diagnostic(rows, best_config, fusion_report_path):
    path = Path(fusion_report_path)
    if not path.is_file():
        return None
    frozen = {
        row["id"]: row
        for row in json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    }
    details = []
    for row in rows:
        old = frozen.get(row["id"])
        if old is None:
            continue
        transcript_data = row["configs"][best_config]["hybrid"]
        visual_data = old["modalities"]["visual"]
        transcript = GenrePrediction(
            VideoGenre(transcript_data["genre"]), transcript_data["confidence"],
            tuple(transcript_data.get("evidence", ())),
        )
        visual = GenrePrediction(
            VideoGenre(visual_data["genre"]), visual_data["confidence"],
            tuple(visual_data.get("evidence", ())),
        )
        fused = GenreFusion().fuse(transcript, visual)
        expected_genres = set(row["expected_genres"])
        category_match = fused.category.value == row["expected_category"]
        details.append({
            "id": row["id"],
            "genre": fused.genre.value,
            "category": fused.category.value,
            "confidence": fused.confidence,
            "genre_match": fused.genre.value in expected_genres,
            "category_match": category_match,
            "unknown": fused.genre is VideoGenre.UNKNOWN,
            "high_confidence_error": not category_match and fused.confidence >= TRANSCRIPT_MIN_SCORE,
        })
    total = len(details)
    return {
        "source_report": str(path.resolve()),
        "note": "Frozen stored visual outputs only; no visual inference was run.",
        "evaluated_count": total,
        "accepted_genre_hits": sum(item["genre_match"] for item in details),
        "accepted_genre_accuracy": (
            sum(item["genre_match"] for item in details) / total if total else None
        ),
        "category_hits": sum(item["category_match"] for item in details),
        "category_accuracy": (
            sum(item["category_match"] for item in details) / total if total else None
        ),
        "unknown_count": sum(item["unknown"] for item in details),
        "high_confidence_error_count": sum(item["high_confidence_error"] for item in details),
        "rows": details,
    }


def build_report(rows, excluded, failures, manifest_path, fusion_report_path, engine, *, evaluated_at=None):
    summaries = {name: summarize_config(rows, name) for name in _config_names()}
    best_config = select_best_segment_config(summaries)
    changes = annotate_changes(rows, best_config)
    baseline_name = f"{best_config.split('/', 1)[0]}/full-transcript"
    diagnostic_configs = tuple(dict.fromkeys((
        "production/full-transcript", baseline_name, best_config,
    )))
    for config_name in diagnostic_configs:
        add_hybrid_results(rows, config_name)
    baseline = summaries[baseline_name]
    best = summaries[best_config]
    return {
        "schema_version": 1,
        "run": {
            "evaluated_at": evaluated_at or datetime.now(timezone.utc).isoformat(),
            "manifest_path": str(Path(manifest_path).resolve()),
            "analysis_samples_requested": len(rows) + len(excluded) + len(failures),
            "usable_speech_samples": len(rows),
            "excluded_no_usable_speech_count": len(excluded),
            "excluded_samples": excluded,
            "failed_count": len(failures),
            "failures": failures,
            "final_holdout_inference": False,
            "python_version": platform.python_version(),
            "semantic_checkpoint": MINILM_CHECKPOINT,
            "min_score": TRANSCRIPT_MIN_SCORE,
            "min_margin": TRANSCRIPT_MIN_MARGIN,
            "segment_top_k": SEGMENT_TOP_K,
            "representations": list(REPRESENTATIONS),
            "description_sets": list(DESCRIPTION_SETS),
        },
        "summaries": summaries,
        "best_segment_config": best_config,
        "selection_rule": (
            "Maximize accepted category hits; then minimize high-confidence errors; "
            "then maximize pre-gating category hits, top-3 recall, minimize UNKNOWNs, and maximize accepted genre hits."
        ),
        "best_vs_matching_full_baseline": {
            "baseline_config": baseline_name,
            "newly_corrected_count": sum(item["outcome"] == "improvement" for item in changes),
            "newly_regressed_count": sum(item["outcome"] == "regression" for item in changes),
            "changed_neutral_count": sum(item["outcome"] == "changed-neutral" for item in changes),
            "net_gain": (
                sum(item["outcome"] == "improvement" for item in changes)
                - sum(item["outcome"] == "regression" for item in changes)
            ),
            "unknown_delta": best["unknown_count"] - baseline["unknown_count"],
            "high_confidence_error_delta": (
                best["high_confidence_error_count"] - baseline["high_confidence_error_count"]
            ),
            "changed_samples": changes,
        },
        "focused_evidence": focused_evidence(rows, best_config, engine),
        "hybrid_best_config": hybrid_comparison(rows, best_config),
        "end_to_end_frozen_visual": {
            config_name: frozen_visual_diagnostic(
                rows, config_name, fusion_report_path,
            )
            for config_name in diagnostic_configs
        },
        "rows": rows,
    }


def serialize_report(report):
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def run(manifest_path, output_path, fusion_report_path):
    samples = select_evaluation_samples(load_manifest(manifest_path), "all")
    if any(sample["split"] == "final-holdout" for sample in samples):
        raise RuntimeError("sealed final-holdout entered transcript segment evaluation")
    engine = SharedMiniLMDescriptionEngine()
    whisper = None
    rows, excluded, failures = [], [], []
    for index, sample in enumerate(samples, 1):
        if sample.get("speech_availability") == "none":
            excluded.append({"id": sample["id"], "reason": "manifest speech_availability=none"})
            print(f"[{index}/{len(samples)}] EXCLUDE {sample['id']}: no speech", flush=True)
            continue
        path = _video_path(manifest_path, sample["video"])
        if not path.is_file():
            failures.append({"id": sample["id"], "reason": "missing video"})
            print(f"[{index}/{len(samples)}] FAIL {sample['id']}: missing video", flush=True)
            continue
        try:
            if "transcript" in sample:
                full = sample["transcript"]
                segments = (full,)
                error = None
            else:
                if whisper is None:
                    from faster_whisper import WhisperModel
                    whisper = WhisperModel(
                        "small.en", device="cpu", compute_type="int8", local_files_only=True,
                    )
                full, segments, error = transcribe_video_with_segments(whisper, path)
            if not full.strip() or not any(segment.strip() for segment in segments):
                excluded.append({"id": sample["id"], "reason": "no usable transcript", "transcription_error": error})
                print(f"[{index}/{len(samples)}] EXCLUDE {sample['id']}: no usable transcript", flush=True)
                continue
            row = evaluate_segment_sample(sample, full, segments, engine)
            row["transcript_sha256"] = hashlib.sha256(full.encode("utf-8")).hexdigest()
            row["transcription_error"] = error
            rows.append(row)
            print(f"[{index}/{len(samples)}] OK {sample['id']} ({row['segment_count']} segments)", flush=True)
        except Exception as exc:
            failures.append({"id": sample["id"], "reason": f"{type(exc).__name__}: {exc}"})
            print(f"[{index}/{len(samples)}] FAIL {sample['id']}: {type(exc).__name__}: {exc}", flush=True)
    report = build_report(rows, excluded, failures, manifest_path, fusion_report_path, engine)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialize_report(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/visual_classification_manifest.json"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fusion-report", type=Path, default=DEFAULT_FUSION_REPORT)
    args = parser.parse_args()
    report = run(args.manifest, args.output, args.fusion_report)
    print(json.dumps({
        "output": str(args.output),
        "usable_speech_samples": report["run"]["usable_speech_samples"],
        "excluded": report["run"]["excluded_no_usable_speech_count"],
        "failed": report["run"]["failed_count"],
        "best_segment_config": report["best_segment_config"],
        "best_summary": report["summaries"][report["best_segment_config"]],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
