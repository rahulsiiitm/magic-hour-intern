"""Run offline category-fusion experiments on the real-video benchmark."""
import argparse
import json

from classification_fusion_experiments import FusionStrategy, evaluate_strategies
from evaluate_visual_classification import evaluate


def summarize(rows):
    total = len(rows)
    summary = {}
    for strategy in FusionStrategy:
        name = strategy.value
        per_category = {}
        for row in rows:
            hit = row["strategies"][name]["category"] == row["expected_category"]
            bucket = per_category.setdefault(row["expected_category"], [0, 0])
            bucket[0] += hit
            bucket[1] += 1
        summary[name] = {
            "genre_accuracy": sum(row["strategies"][name]["genre"] in row["expected_genres"] for row in rows) / total,
            "category_accuracy": sum(row["strategies"][name]["category"] == row["expected_category"] for row in rows) / total,
            "unknown_rate": sum(row["strategies"][name]["genre"] == "unknown" for row in rows) / total,
            "per_category_accuracy": {category: hits / count for category, (hits, count) in sorted(per_category.items())},
        }
        baseline = "current"
        summary[name]["newly_corrected"] = [row["id"] for row in rows
            if row["strategies"][baseline]["category"] != row["expected_category"]
            and row["strategies"][name]["category"] == row["expected_category"]]
        summary[name]["new_regressions"] = [row["id"] for row in rows
            if row["strategies"][baseline]["category"] == row["expected_category"]
            and row["strategies"][name]["category"] != row["expected_category"]]
        summary[name]["unchanged_correct"] = sum(
            row["strategies"][baseline]["category"] == row["expected_category"]
            and row["strategies"][name]["category"] == row["expected_category"] for row in rows)
        summary[name]["unchanged_incorrect"] = sum(
            row["strategies"][baseline]["category"] != row["expected_category"]
            and row["strategies"][name]["category"] != row["expected_category"] for row in rows)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="benchmarks/visual_classification_manifest.json")
    parser.add_argument("--debug-dir")
    args = parser.parse_args()
    predictions = evaluate(args.manifest, args.debug_dir)
    rows = evaluate_strategies(predictions)
    for row in rows:
        print("EXPERIMENT", json.dumps(row, sort_keys=True))
    print("EXPERIMENT_SUMMARY", json.dumps(summarize(rows), sort_keys=True))
