"""Generate reproducible reports for evaluation-only genre-fusion strategies."""
from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.classification_fusion_experiments import FusionStrategy, evaluate_strategies
from scripts.evaluate_visual_classification import (
    coverage_statistics, evaluate, load_manifest, select_evaluation_samples,
)
from src._3_creative.style.style_profiles import ContentCategory


DEFAULT_REPORT_DIR = Path("benchmarks/reports")


def _accuracy(hits, total):
    return hits / total if total else None


def _case_accuracy(rows, strategy_name, disagreement_type=None):
    selected = [
        row for row in rows
        if (row["disagreement"]["type"] != "none" if disagreement_type is None
            else row["disagreement"]["type"] == disagreement_type)
    ]
    hits = sum(row["strategies"][strategy_name]["category_match"] for row in selected)
    return {"hits": hits, "total": len(selected), "accuracy": _accuracy(hits, len(selected))}


def summarize(rows):
    """Return count-preserving metrics for each strategy in one evaluation scope."""
    summary = {}
    total = len(rows)
    for strategy in FusionStrategy:
        name = strategy.value
        outcomes = [row["strategies"][name] for row in rows]
        genre_hits = sum(outcome["genre_match"] for outcome in outcomes)
        category_hits = sum(outcome["category_match"] for outcome in outcomes)
        unknown_count = sum(outcome["genre"] == "unknown" for outcome in outcomes)
        per_category = {}
        for category in sorted({row["expected"]["category"] for row in rows}):
            selected = [row for row in rows if row["expected"]["category"] == category]
            hits = sum(row["strategies"][name]["category_match"] for row in selected)
            per_category[category] = {
                "hits": hits,
                "total": len(selected),
                "accuracy": _accuracy(hits, len(selected)),
            }
        improved_ids = [row["id"] for row in rows
                        if row["strategies"][name]["change_outcome"] == "improved"]
        regressed_ids = [row["id"] for row in rows
                         if row["strategies"][name]["change_outcome"] == "worsened"]
        summary[name] = {
            "evaluated_count": total,
            "accepted_genre_hits": genre_hits,
            "accepted_genre_total": total,
            "accepted_genre_accuracy": _accuracy(genre_hits, total),
            "category_hits": category_hits,
            "category_total": total,
            "category_accuracy": _accuracy(category_hits, total),
            "per_category": per_category,
            "unknown_count": unknown_count,
            "unknown_rate": _accuracy(unknown_count, total),
            "low_confidence_error_count": sum(outcome["low_confidence_error"] for outcome in outcomes),
            "high_confidence_error_count": sum(outcome["high_confidence_error"] for outcome in outcomes),
            "disagreement_case_accuracy": _case_accuracy(rows, name),
            "same_category_disagreement_accuracy": _case_accuracy(rows, name, "same-category"),
            "cross_category_disagreement_accuracy": _case_accuracy(rows, name, "cross-category"),
            "one_unknown_accuracy": _case_accuracy(rows, name, "one-unknown"),
            "both_unknown_accuracy": _case_accuracy(rows, name, "both-unknown"),
            "changed_from_production_count": sum(
                outcome["changed_from_production_category"] for outcome in outcomes
            ),
            "improved_count": len(improved_ids),
            "worsened_count": len(regressed_ids),
            "changed_neutral_count": sum(
                outcome["change_outcome"] == "changed-neutral" for outcome in outcomes
            ),
            "unchanged_count": sum(
                outcome["change_outcome"] == "unchanged" for outcome in outcomes
            ),
            "net_improvement": len(improved_ids) - len(regressed_ids),
            "improved_ids": improved_ids,
            "regressed_ids": regressed_ids,
        }
    return summary


def _complete_coverage(samples):
    coverage = coverage_statistics(samples)
    categories = [category.value for category in ContentCategory]
    for scope in coverage.values():
        observed = scope["categories"]
        scope["categories"] = {category: observed.get(category, 0) for category in categories}
        scope["missing_categories"] = [category for category, count in scope["categories"].items() if count == 0]
    return coverage


def build_report(
    rows, samples, manifest_path, skipped, *, evaluated_at=None,
    requested_sample_count=None, final_holdout_requested=False,
):
    """Build the canonical report without performing model inference or file I/O."""
    timestamp = evaluated_at or datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": 1,
        "run": {
            "evaluated_at": timestamp,
            "manifest_path": str(Path(manifest_path).resolve()),
            "manifest_sample_count": len(samples),
            "requested_sample_count": (
                len(samples) if requested_sample_count is None else requested_sample_count
            ),
            "evaluated_sample_count": len(rows),
            "skipped_sample_count": len(skipped),
            "skipped_samples": list(skipped),
            "strategy_names": [strategy.value for strategy in FusionStrategy],
            "final_holdout_inference_requested": final_holdout_requested,
            "split_semantics": {
                "dev": "development",
                "holdout": "historical holdout (viewed analysis data)",
                "final-holdout": "sealed final holdout",
            },
            "python_version": platform.python_version(),
            "models": {
                "transcript_classifier_mode": "hybrid",
                "semantic_checkpoint": "sentence-transformers/all-MiniLM-L6-v2",
                "visual_checkpoint": "openai/clip-vit-base-patch32",
                "asr_checkpoint": "small.en",
                "local_files_only": True,
            },
            "confidence_note": "Scores are uncalibrated; 0.60 is used only as the existing production threshold reference.",
        },
        "coverage": _complete_coverage(samples),
        "rows": list(rows),
        "summary": {
            "all": summarize(rows),
            "dev": summarize([row for row in rows if row["split"] == "dev"]),
            "holdout": summarize([row for row in rows if row["split"] == "holdout"]),
            "final-holdout": summarize([
                row for row in rows if row["split"] == "final-holdout"
            ]),
        },
    }


def serialize_report(report):
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def serialize_csv(rows):
    fixed_columns = [
        "id", "video", "split", "label_confidence", "notes",
        "accepted_expected_genres", "expected_category",
        "transcript_genre", "transcript_category", "transcript_confidence", "transcript_error",
        "visual_genre", "visual_category", "visual_confidence", "visual_error",
        "disagreement_type", "genre_disagreement", "category_disagreement",
        "confidence_gap", "correct_modality", "winning_strategies", "winner_determinable",
    ]
    strategy_columns = []
    for strategy in FusionStrategy:
        prefix = strategy.value
        strategy_columns.extend([
            f"{prefix}_genre", f"{prefix}_category", f"{prefix}_confidence",
            f"{prefix}_genre_match", f"{prefix}_category_match",
            f"{prefix}_low_confidence_error", f"{prefix}_high_confidence_error",
            f"{prefix}_genre_changed", f"{prefix}_category_changed", f"{prefix}_change_outcome",
        ])
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fixed_columns + strategy_columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        transcript = row["modalities"]["transcript"]
        visual = row["modalities"]["visual"]
        disagreement = row["disagreement"]
        flattened = {
            "id": row["id"], "video": row["video"], "split": row["split"],
            "label_confidence": row["label_confidence"], "notes": row["notes"],
            "accepted_expected_genres": "|".join(row["expected"]["accepted_genres"]),
            "expected_category": row["expected"]["category"],
            "transcript_genre": transcript["genre"], "transcript_category": transcript["category"],
            "transcript_confidence": transcript["confidence"], "transcript_error": transcript["error"],
            "visual_genre": visual["genre"], "visual_category": visual["category"],
            "visual_confidence": visual["confidence"], "visual_error": visual["error"],
            "disagreement_type": disagreement["type"],
            "genre_disagreement": disagreement["genre_disagreement"],
            "category_disagreement": disagreement["category_disagreement"],
            "confidence_gap": disagreement["confidence_gap"],
            "correct_modality": disagreement["correct_modality"],
            "winning_strategies": "|".join(row["winning_strategies"]),
            "winner_determinable": row["winner_determinable"],
        }
        for strategy in FusionStrategy:
            prefix = strategy.value
            outcome = row["strategies"][prefix]
            flattened.update({
                f"{prefix}_genre": outcome["genre"],
                f"{prefix}_category": outcome["category"],
                f"{prefix}_confidence": outcome["confidence"],
                f"{prefix}_genre_match": outcome["genre_match"],
                f"{prefix}_category_match": outcome["category_match"],
                f"{prefix}_low_confidence_error": outcome["low_confidence_error"],
                f"{prefix}_high_confidence_error": outcome["high_confidence_error"],
                f"{prefix}_genre_changed": outcome["changed_from_production_genre"],
                f"{prefix}_category_changed": outcome["changed_from_production_category"],
                f"{prefix}_change_outcome": outcome["change_outcome"],
            })
        writer.writerow(flattened)
    return output.getvalue()


def _format_ratio(hits, total, accuracy):
    return f"{hits}/{total} ({accuracy:.1%})" if accuracy is not None else f"{hits}/{total} (n/a)"


def _strategy_table(summary):
    lines = [
        "| Strategy | Category | Accepted genre | Unknown | Low-conf errors | High-conf errors | Changed | Improved | Worsened | Net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in FusionStrategy:
        item = summary[strategy.value]
        lines.append(
            f"| `{strategy.value}` | {_format_ratio(item['category_hits'], item['category_total'], item['category_accuracy'])} "
            f"| {_format_ratio(item['accepted_genre_hits'], item['accepted_genre_total'], item['accepted_genre_accuracy'])} "
            f"| {item['unknown_count']} | {item['low_confidence_error_count']} | {item['high_confidence_error_count']} "
            f"| {item['changed_from_production_count']} | {item['improved_count']} | {item['worsened_count']} "
            f"| {item['net_improvement']:+d} |"
        )
    return "\n".join(lines)


def serialize_markdown(report):
    run = report["run"]
    coverage = report["coverage"]
    missing_categories = coverage["all"]["missing_categories"]
    coverage_gap = (
        "absent from the full benchmark: "
        + ", ".join(f"`{category}`" for category in missing_categories)
        if missing_categories
        else "no category is absent from the full benchmark"
    )
    lines = [
        "# Genre Fusion Evaluation",
        "",
        "## Run information",
        "",
        f"- Evaluated: {run['evaluated_at']}",
        f"- Manifest: `{run['manifest_path']}`",
        f"- Samples: {run['evaluated_sample_count']} evaluated / {run['requested_sample_count']} requested; {run['skipped_sample_count']} skipped; {run['manifest_sample_count']} in manifest",
        f"- Strategies: {', '.join(run['strategy_names'])}",
        f"- Python: {run['python_version']}",
        "- `holdout` is historical/viewed analysis data. It is not an untouched validation set.",
        f"- Final-holdout inference requested: {'yes' if run['final_holdout_inference_requested'] else 'no'}",
        "- Scores are uncalibrated. The 0.60 boundary is used only as the existing production threshold reference.",
        "",
        "## Benchmark coverage",
        "",
        "| Category | Analysis | Development | Historical holdout | Final holdout | Full manifest |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category in ContentCategory:
        value = category.value
        lines.append(
            f"| `{value}` | {coverage['analysis']['categories'][value]} "
            f"| {coverage['dev']['categories'][value]} | {coverage['holdout']['categories'][value]} "
            f"| {coverage['final-holdout']['categories'][value]} | {coverage['all']['categories'][value]} |"
        )
    lines.extend([
        "",
        f"**Coverage gap:** {coverage_gap}.",
        "",
        "## Overall strategy comparison",
        "",
        _strategy_table(report["summary"]["all"]),
        "",
        "## Dev comparison",
        "",
        _strategy_table(report["summary"]["dev"]),
        "",
        "## Historical holdout comparison",
        "",
        _strategy_table(report["summary"]["holdout"]),
        "",
        "## Final holdout comparison",
        "",
        _strategy_table(report["summary"]["final-holdout"]),
        "",
        "## Per-category comparison",
        "",
        "| Strategy | Category | Hits / total | Accuracy |",
        "|---|---|---:|---:|",
    ])
    for strategy in FusionStrategy:
        per_category = report["summary"]["all"][strategy.value]["per_category"]
        for category, metric in per_category.items():
            accuracy = f"{metric['accuracy']:.1%}" if metric["accuracy"] is not None else "n/a"
            lines.append(f"| `{strategy.value}` | `{category}` | {metric['hits']}/{metric['total']} | {accuracy} |")
    lines.extend([
        "",
        "## Cross-category disagreement performance",
        "",
        "| Strategy | Hits / total | Accuracy |",
        "|---|---:|---:|",
    ])
    for strategy in FusionStrategy:
        metric = report["summary"]["all"][strategy.value]["cross_category_disagreement_accuracy"]
        accuracy = f"{metric['accuracy']:.1%}" if metric["accuracy"] is not None else "n/a"
        lines.append(f"| `{strategy.value}` | {metric['hits']}/{metric['total']} | {accuracy} |")

    lines.extend(["", "## Improvements versus production", ""])
    improvements = [
        (strategy.value, row["id"])
        for strategy in FusionStrategy if strategy is not FusionStrategy.CURRENT
        for row in report["rows"]
        if row["strategies"][strategy.value]["change_outcome"] == "improved"
    ]
    lines.extend([f"- `{strategy}`: `{sample_id}`" for strategy, sample_id in improvements] or ["None."])

    lines.extend(["", "## Regressions versus production", ""])
    regressions = [
        (strategy.value, row["id"])
        for strategy in FusionStrategy if strategy is not FusionStrategy.CURRENT
        for row in report["rows"]
        if row["strategies"][strategy.value]["change_outcome"] == "worsened"
    ]
    lines.extend([f"- `{strategy}`: `{sample_id}`" for strategy, sample_id in regressions] or ["None."])

    lines.extend(["", "## High-confidence errors", ""])
    high_errors = [
        (strategy.value, row["id"], row["strategies"][strategy.value]["category"], row["expected"]["category"])
        for strategy in FusionStrategy
        for row in report["rows"]
        if row["strategies"][strategy.value]["high_confidence_error"]
    ]
    lines.extend([
        f"- `{strategy}` on `{sample_id}`: predicted `{predicted}`, expected `{expected}`"
        for strategy, sample_id, predicted, expected in high_errors
    ] or ["None."])

    lines.extend(["", "## Skipped/failed inputs", ""])
    lines.extend([
        f"- `{item['id']}`: {item['reason']}" for item in run["skipped_samples"]
    ] or ["None."])
    lines.extend([
        "",
        "## Evaluation limitations",
        "",
        "- The benchmark is small and category coverage is uneven; percentages retain their raw denominators above.",
        "- Talking-head and social-entertainment have zero samples, so no strategy can be evaluated for those categories.",
        "- The historical holdout contains only five samples, has already been viewed, and is analysis data from this point forward.",
        "- The sealed final holdout is not evaluated unless explicitly requested.",
        "- Confidence scores are uncalibrated and are not comparable probabilities across strategies.",
        "- Some labels accept multiple same-category genres; category correctness is the primary decision metric.",
        "- Some inputs use supplied transcripts while others depend on local ASR, so input quality is not uniform.",
        "- Machine-specific media paths and locally cached checkpoints limit reproduction on another machine.",
        "",
    ])
    return "\n".join(lines)


def write_reports(report, json_path, csv_path, markdown_path):
    for path in (json_path, csv_path, markdown_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(serialize_report(report), encoding="utf-8")
    Path(csv_path).write_text(serialize_csv(report["rows"]), encoding="utf-8")
    Path(markdown_path).write_text(serialize_markdown(report), encoding="utf-8")


def collect_fusion_evaluation(manifest, debug_dir=None, *, include_final_holdout=False):
    """Run only explicitly selected samples and return inputs plus annotated rows."""
    samples = load_manifest(manifest)
    requested_samples = select_evaluation_samples(
        samples, include_final_holdout=include_final_holdout,
    )
    predictions, skipped = evaluate(
        manifest, debug_dir, quiet=True, return_skipped=True,
        include_final_holdout=include_final_holdout,
    )
    return samples, requested_samples, evaluate_strategies(predictions), skipped


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="benchmarks/visual_classification_manifest.json")
    parser.add_argument("--debug-dir")
    parser.add_argument(
        "--include-final-holdout", action="store_true",
        help="explicitly authorize inference on sealed final-holdout samples",
    )
    parser.add_argument(
        "--coverage-only", action="store_true",
        help="inspect all manifest coverage, including final-holdout, without inference",
    )
    parser.add_argument("--json-output", type=Path, default=DEFAULT_REPORT_DIR / "genre_fusion_evaluation.json")
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_REPORT_DIR / "genre_fusion_evaluation.csv")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_REPORT_DIR / "genre_fusion_summary.md")
    return parser.parse_args()


def main():
    args = parse_args()
    samples = load_manifest(args.manifest)
    if args.coverage_only:
        print("MANIFEST_COVERAGE " + json.dumps(_complete_coverage(samples), sort_keys=True))
        return
    if args.include_final_holdout:
        print("FINAL-HOLDOUT INFERENCE EXPLICITLY REQUESTED")
    samples, requested_samples, rows, skipped = collect_fusion_evaluation(
        args.manifest, args.debug_dir,
        include_final_holdout=args.include_final_holdout,
    )
    report = build_report(
        rows, samples, args.manifest, skipped,
        requested_sample_count=len(requested_samples),
        final_holdout_requested=args.include_final_holdout,
    )
    write_reports(report, args.json_output, args.csv_output, args.markdown_output)
    print(f"Evaluated {len(rows)}/{len(requested_samples)} requested samples; skipped {len(skipped)}.")
    print(f"JSON: {args.json_output}")
    print(f"CSV: {args.csv_output}")
    print(f"Markdown: {args.markdown_output}")


if __name__ == "__main__":
    main()
