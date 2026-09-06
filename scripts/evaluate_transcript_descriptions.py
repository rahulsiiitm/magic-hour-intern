"""Run the evaluation-only Transcript Description V2 ablation."""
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
from magic_hour_subtitles.semantic_genre import GENRE_DESCRIPTIONS
from scripts.evaluate_visual_classification import (
    _video_path,
    load_manifest,
    select_evaluation_samples,
    transcribe_video,
)
from scripts.transcript_description_experiments import (
    MINILM_CHECKPOINT,
    TRANSCRIPT_DESCRIPTION_V2,
    TRANSCRIPT_MIN_SCORE,
    SharedMiniLMDescriptionEngine,
    build_experiment_classifiers,
    evaluate_transcript_sample,
    heuristic_audit,
    summarize,
)


DEFAULT_OUTPUT = Path("benchmarks/reports/transcript_description_evaluation.json")
DEFAULT_FUSION_REPORT = Path("benchmarks/reports/genre_fusion_evaluation.json")
KNOWN_FAILURE_IDS = (
    "green-interview-excerpt",
    "tom-holland-interview",
    "ai-spend-podcast",
    "christine-personal-story",
    "equal-opportunity-explainer",
    "nasa-spectral-tube-explainer",
    "bucket-wheel-explainer",
    "minecraft-collapse-gameplay",
    "agrihive-product-promo",
)


def _classification_change(control: dict, experiment: dict) -> str:
    if not control["category_match"] and experiment["category_match"]:
        return "improved"
    if control["category_match"] and not experiment["category_match"]:
        return "regressed"
    return "neutral"


def threshold_near_cases(rows, near_above: float = 0.03) -> list[dict]:
    cases = []
    for row in rows:
        prod_rank = row["configs"]["production"]["correct_category_rank"]
        v2_rank = row["configs"]["v2"]["correct_category_rank"]
        for name in ("production", "v2"):
            config = row["configs"][name]
            ranking = config["full_ranking"]
            if not ranking:
                continue
            top = ranking[0]
            correct = next(
                (candidate for candidate in ranking if candidate["category"] == row["expected_category"]),
                None,
            )
            correct_rank = config["correct_category_rank"]
            reasons = []
            if top["category"] == row["expected_category"] and top["score"] < TRANSCRIPT_MIN_SCORE:
                reasons.append("correct-category-top1-below-threshold")
            if correct_rank is not None and correct_rank <= 3 and config["semantic"]["unknown"]:
                reasons.append("correct-category-top3-rejected")
            if (
                not config["semantic"]["unknown"]
                and top["category"] != row["expected_category"]
                and TRANSCRIPT_MIN_SCORE <= top["score"] <= TRANSCRIPT_MIN_SCORE + near_above
            ):
                reasons.append("wrong-category-accepted-near-threshold")
            if reasons:
                cases.append({
                    "id": row["id"],
                    "config": name,
                    "expected_category": row["expected_category"],
                    "reasons": reasons,
                    "top_candidate": top,
                    "correct_candidate_rank": correct_rank,
                    "correct_candidate_score": correct["score"] if correct else None,
                    "top_score_distance_from_0_60": top["score"] - TRANSCRIPT_MIN_SCORE,
                    "v2_rank_improves": (
                        v2_rank is not None and prod_rank is not None and v2_rank < prod_rank
                    ),
                })
    return cases


def known_failure_comparison(rows) -> list[dict]:
    by_id = {row["id"]: row for row in rows}
    result = []
    for sample_id in KNOWN_FAILURE_IDS:
        row = by_id.get(sample_id)
        if row is None:
            continue
        control = row["configs"]["production"]["semantic"]
        experiment = row["configs"]["v2"]["semantic"]
        result.append({
            "id": sample_id,
            "expected_genres": row["expected_genres"],
            "expected_category": row["expected_category"],
            "production_top3": row["configs"]["production"]["top3"],
            "v2_top3": row["configs"]["v2"]["top3"],
            "production_accepted": control,
            "v2_accepted": experiment,
            "outcome": _classification_change(control, experiment),
        })
    return result


def frozen_visual_diagnostic(rows, fusion_report_path: Path) -> dict | None:
    if not fusion_report_path.is_file():
        return None
    payload = json.loads(fusion_report_path.read_text(encoding="utf-8"))
    frozen = {row["id"]: row for row in payload.get("rows", [])}
    details = []
    for row in rows:
        old = frozen.get(row["id"])
        if old is None:
            continue
        visual_data = old["modalities"]["visual"]
        visual = GenrePrediction(
            VideoGenre(visual_data["genre"]), visual_data["confidence"],
            tuple(visual_data.get("evidence", ())),
        )
        config_results = {}
        for name in ("production", "v2"):
            transcript_data = row["configs"][name]["hybrid"]
            transcript = GenrePrediction(
                VideoGenre(transcript_data["genre"]), transcript_data["confidence"],
                tuple(transcript_data.get("evidence", ())),
            )
            fused = GenreFusion().fuse(transcript, visual)
            match = fused.category.value == row["expected_category"]
            config_results[name] = {
                "genre": fused.genre.value,
                "category": fused.category.value,
                "confidence": fused.confidence,
                "category_match": match,
                "unknown": fused.genre is VideoGenre.UNKNOWN,
                "high_confidence_error": not match and fused.confidence >= TRANSCRIPT_MIN_SCORE,
            }
        details.append({"id": row["id"], "configs": config_results})
    summary = {}
    for name in ("production", "v2"):
        outputs = [row["configs"][name] for row in details]
        total = len(outputs)
        hits = sum(item["category_match"] for item in outputs)
        summary[name] = {
            "evaluated_count": total,
            "category_hits": hits,
            "category_accuracy": hits / total if total else None,
            "unknown_count": sum(item["unknown"] for item in outputs),
            "high_confidence_error_count": sum(item["high_confidence_error"] for item in outputs),
        }
    return {
        "source_report": str(fusion_report_path.resolve()),
        "note": "Uses only frozen visual predictions already stored in the fusion report; no visual inference was run.",
        "summary": summary,
        "rows": details,
    }


def build_report(
    rows, excluded, failures, manifest_path, *, fusion_report_path=DEFAULT_FUSION_REPORT,
    evaluated_at=None,
) -> dict:
    return {
        "schema_version": 1,
        "run": {
            "evaluated_at": evaluated_at or datetime.now(timezone.utc).isoformat(),
            "manifest_path": str(Path(manifest_path).resolve()),
            "analysis_samples_requested": len(rows) + len(excluded) + len(failures),
            "usable_speech_samples": len(rows),
            "excluded_no_usable_speech_count": len(excluded),
            "failed_count": len(failures),
            "excluded_samples": excluded,
            "failures": failures,
            "splits_evaluated": ["dev", "holdout"],
            "final_holdout_inference": False,
            "python_version": platform.python_version(),
            "semantic_checkpoint": MINILM_CHECKPOINT,
            "min_score": TRANSCRIPT_MIN_SCORE,
            "min_margin": 0.012,
            "description_revision_count": 0,
        },
        "descriptions": {
            "production": {genre.value: text for genre, text in GENRE_DESCRIPTIONS.items()},
            "v2": {genre.value: text for genre, text in TRANSCRIPT_DESCRIPTION_V2.items()},
        },
        "semantic_summary": summarize(rows, "semantic"),
        "hybrid_summary": summarize(rows, "hybrid"),
        "heuristic_audit": heuristic_audit(rows),
        "threshold_near_cases": threshold_near_cases(rows),
        "known_failure_comparison": known_failure_comparison(rows),
        "end_to_end_frozen_visual": frozen_visual_diagnostic(rows, Path(fusion_report_path)),
        "rows": rows,
    }


def serialize_report(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def run(manifest_path: Path, output_path: Path, fusion_report_path: Path) -> dict:
    samples = select_evaluation_samples(load_manifest(manifest_path), "all")
    if any(sample["split"] == "final-holdout" for sample in samples):
        raise RuntimeError("sealed final-holdout entered transcript evaluation")
    engine = SharedMiniLMDescriptionEngine()
    semantic, hybrid = build_experiment_classifiers(engine)
    whisper = None
    rows = []
    excluded = []
    failures = []
    for index, sample in enumerate(samples, 1):
        if sample.get("speech_availability") == "none":
            excluded.append({"id": sample["id"], "reason": "manifest speech_availability=none"})
            print(f"[{index}/{len(samples)}] EXCLUDE {sample['id']}: no speech")
            continue
        path = _video_path(manifest_path, sample["video"])
        if not path.is_file():
            failures.append({"id": sample["id"], "reason": "missing video"})
            print(f"[{index}/{len(samples)}] FAIL {sample['id']}: missing video")
            continue
        try:
            if "transcript" in sample:
                transcript, transcript_error = sample["transcript"], None
            else:
                if whisper is None:
                    from faster_whisper import WhisperModel
                    whisper = WhisperModel(
                        "small.en", device="cpu", compute_type="int8", local_files_only=True,
                    )
                transcript, transcript_error = transcribe_video(whisper, path)
            if not transcript.strip():
                excluded.append({
                    "id": sample["id"],
                    "reason": "no usable transcript",
                    "transcription_error": transcript_error,
                })
                print(f"[{index}/{len(samples)}] EXCLUDE {sample['id']}: no usable transcript")
                continue
            row = evaluate_transcript_sample(sample, transcript, semantic, hybrid)
            row["transcript_sha256"] = hashlib.sha256(transcript.encode("utf-8")).hexdigest()
            row["transcription_error"] = transcript_error
            rows.append(row)
            print(f"[{index}/{len(samples)}] OK {sample['id']}")
        except Exception as exc:
            failures.append({"id": sample["id"], "reason": f"{type(exc).__name__}: {exc}"})
            print(f"[{index}/{len(samples)}] FAIL {sample['id']}: {type(exc).__name__}: {exc}")
    report = build_report(
        rows, excluded, failures, manifest_path, fusion_report_path=fusion_report_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialize_report(report), encoding="utf-8")
    return report


def main() -> None:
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
        "semantic": report["semantic_summary"],
        "hybrid": report["hybrid_summary"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
