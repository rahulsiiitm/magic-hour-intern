"""Evaluation-only Category-Aware Margin Gate Experiment.

Compares production genre-level margin gating against category-aware margin gating
across both Production V1 prompts and Visual Prompt V2.
Four-way ablation:
  Control 1:    V1 prompts + genre-level margin (Production Control)
  Experiment 1: V1 prompts + category-aware margin
  Control 2:    V2 prompts + genre-level margin
  Experiment 2: V2 prompts + category-aware margin

Production code, prompts, and fusion remain untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles.content_classification import (
    GenreCandidate, GenrePrediction, VideoGenre, genre_to_content_category,
    GenreFusion, ContentCategory,
)


def gate_genre_margin(
    candidates: Sequence[GenreCandidate],
    frame_count: int = 5,
    *,
    min_score: float = 0.60,
    min_margin: float = 0.005,
) -> GenrePrediction:
    """Standard production baseline: margin = top_genre_score - second_genre_score."""
    if not candidates:
        return GenrePrediction(VideoGenre.UNKNOWN, 0.0, ("visual:no frames",))
    ranked = tuple(sorted(candidates, key=lambda c: (-c.score, c.genre.value)))
    top = ranked[0]
    margin = top.score - ranked[1].score if len(ranked) > 1 else top.score
    evidence = (
        "visual:LocalCLIPGenreModel",
        f"visual:frames={frame_count}",
        f"visual:margin={margin:.3f}",
        "visual:margin-type=genre-level",
    )
    if top.score < min_score or margin < min_margin:
        return GenrePrediction(
            VideoGenre.UNKNOWN,
            min(top.score, 0.59),
            (*evidence, "visual:weak or ambiguous"),
            ranked[:3],
        )
    return GenrePrediction(top.genre, top.score, evidence, ranked[:3])


def gate_category_aware_margin(
    candidates: Sequence[GenreCandidate],
    frame_count: int = 5,
    *,
    min_score: float = 0.60,
    min_margin: float = 0.005,
) -> GenrePrediction:
    """Category-aware margin: margin = top_genre_score - best_different_category_genre_score.

    Confidence remains the exact original top genre score.
    No score accumulation, pooling, or threshold modification.
    """
    if not candidates:
        return GenrePrediction(VideoGenre.UNKNOWN, 0.0, ("visual:no frames",))
    ranked = tuple(sorted(candidates, key=lambda c: (-c.score, c.genre.value)))
    top = ranked[0]
    top_cat = genre_to_content_category(top.genre)

    # Find highest-scoring candidate belonging to a DIFFERENT category
    competitor = next(
        (c for c in ranked[1:] if genre_to_content_category(c.genre) is not top_cat),
        None,
    )
    margin = (top.score - competitor.score) if competitor is not None else top.score
    competitor_genre = competitor.genre.value if competitor else "none"
    competitor_score = competitor.score if competitor else 0.0

    evidence = (
        "visual:LocalCLIPGenreModel",
        f"visual:frames={frame_count}",
        f"visual:margin={margin:.3f}",
        "visual:margin-type=category-aware",
        f"visual:competitor={competitor_genre}:{competitor_score:.3f}",
    )
    if top.score < min_score or margin < min_margin:
        return GenrePrediction(
            VideoGenre.UNKNOWN,
            min(top.score, 0.59),
            (*evidence, "visual:weak or ambiguous"),
            ranked[:3],
        )
    return GenrePrediction(top.genre, top.score, evidence, ranked[:3])


def get_candidate_objects(raw_candidates: Sequence[dict]) -> tuple[GenreCandidate, ...]:
    return tuple(
        GenreCandidate(VideoGenre(c["genre"]), float(c["score"]))
        for c in raw_candidates
    )


def run_ablation(stored_results_path: str = "outputs/visual_prompt_v2_comparison.json"):
    with open(stored_results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = data["rows"]
    fusion = GenreFusion()

    configs = {
        "ctrl1_v1_genre": {"prompt": "v1", "gate_fn": gate_genre_margin, "gate_name": "genre-level"},
        "exp1_v1_cat":    {"prompt": "v1", "gate_fn": gate_category_aware_margin, "gate_name": "category-aware"},
        "ctrl2_v2_genre": {"prompt": "v2", "gate_fn": gate_genre_margin, "gate_name": "genre-level"},
        "exp2_v2_cat":    {"prompt": "v2", "gate_fn": gate_category_aware_margin, "gate_name": "category-aware"},
    }

    eval_rows = []

    for row in rows:
        exp_cat = row["expected_category"]
        exp_genres = row["expected_genres"]
        fc = row.get("frame_count", 5)

        t_pred = GenrePrediction(
            VideoGenre(row["transcript_pred"]["genre"]),
            row["transcript_pred"]["confidence"],
            ("transcript:hybrid",),
        )

        row_eval = {
            "id": row["id"],
            "split": row["split"],
            "expected_category": exp_cat,
            "expected_genres": exp_genres,
            "frame_count": fc,
            "transcript": row["transcript_pred"],
            "raw_candidates": {
                "v1": row["v1"]["candidates"],
                "v2": row["v2"]["candidates"],
            },
            "eval": {},
        }

        for cfg_id, cfg in configs.items():
            raw_cands = row_eval["raw_candidates"][cfg["prompt"]]
            cands_objs = get_candidate_objects(raw_cands)
            vis_pred = cfg["gate_fn"](cands_objs, fc)

            # End-to-end production fusion using unchanged GenreFusion
            fused = fusion.fuse(t_pred, vis_pred)

            pred_cat = genre_to_content_category(vis_pred.genre).value
            pred_genre = vis_pred.genre.value
            is_cat_hit = pred_cat == exp_cat and pred_genre != "unknown"
            is_genre_hit = pred_genre in exp_genres

            row_eval["eval"][cfg_id] = {
                "visual": {
                    "category": pred_cat,
                    "genre": pred_genre,
                    "confidence": vis_pred.confidence,
                    "evidence": list(vis_pred.evidence),
                    "cat_hit": is_cat_hit,
                    "genre_hit": is_genre_hit,
                    "high_conf_error": (not is_cat_hit and pred_genre != "unknown" and vis_pred.confidence >= 0.60),
                },
                "fused": {
                    "category": fused.category.value,
                    "genre": fused.genre.value,
                    "confidence": fused.confidence,
                    "cat_hit": fused.category.value == exp_cat and fused.genre.value != "unknown",
                    "high_conf_error": (fused.category.value != exp_cat and fused.genre.value != "unknown" and fused.confidence >= 0.60),
                }
            }

        eval_rows.append(row_eval)

    return eval_rows


def summarize_config(eval_rows: list[dict], cfg_id: str, baseline_cfg_id: str | None = None):
    total = len(eval_rows)
    cat_hits = sum(r["eval"][cfg_id]["visual"]["cat_hit"] for r in eval_rows)
    genre_hits = sum(r["eval"][cfg_id]["visual"]["genre_hit"] for r in eval_rows)
    unknowns = sum(r["eval"][cfg_id]["visual"]["genre"] == "unknown" for r in eval_rows)
    high_conf_errs = sum(r["eval"][cfg_id]["visual"]["high_conf_error"] for r in eval_rows)

    # Pre-gating top-1 category
    prompt_key = "v1" if "v1" in cfg_id else "v2"
    pre_gating_top1_cat_hits = sum(
        r["raw_candidates"][prompt_key][0]["category"] == r["expected_category"]
        for r in eval_rows
    )

    # Correct predictions rejected by margin
    correct_rej_margin = sum(
        r["raw_candidates"][prompt_key][0]["category"] == r["expected_category"]
        and r["eval"][cfg_id]["visual"]["genre"] == "unknown"
        for r in eval_rows
    )

    # Incorrect predictions rejected by margin
    incorrect_rej_margin = sum(
        r["raw_candidates"][prompt_key][0]["category"] != r["expected_category"]
        and r["eval"][cfg_id]["visual"]["genre"] == "unknown"
        for r in eval_rows
    )

    # Compare against baseline (if comparing category-aware vs genre-level)
    newly_admitted_correct = 0
    newly_admitted_incorrect = 0
    if baseline_cfg_id:
        for r in eval_rows:
            base_genre = r["eval"][baseline_cfg_id]["visual"]["genre"]
            curr_genre = r["eval"][cfg_id]["visual"]["genre"]
            if base_genre == "unknown" and curr_genre != "unknown":
                if r["eval"][cfg_id]["visual"]["cat_hit"]:
                    newly_admitted_correct += 1
                else:
                    newly_admitted_incorrect += 1

    # Per-category accuracy
    per_category = {}
    for r in eval_rows:
        exp_cat = r["expected_category"]
        per_category.setdefault(exp_cat, {"total": 0, "hits": 0})
        per_category[exp_cat]["total"] += 1
        if r["eval"][cfg_id]["visual"]["cat_hit"]:
            per_category[exp_cat]["hits"] += 1

    # End-to-end fused stats
    fused_cat_hits = sum(r["eval"][cfg_id]["fused"]["cat_hit"] for r in eval_rows)
    fused_unknowns = sum(r["eval"][cfg_id]["fused"]["genre"] == "unknown" for r in eval_rows)
    fused_high_conf_errs = sum(r["eval"][cfg_id]["fused"]["high_conf_error"] for r in eval_rows)

    return {
        "total": total,
        "category_hits": cat_hits,
        "category_accuracy": cat_hits / total,
        "genre_hits": genre_hits,
        "genre_accuracy": genre_hits / total,
        "pre_gating_top1_cat_hits": pre_gating_top1_cat_hits,
        "pre_gating_top1_cat_acc": pre_gating_top1_cat_hits / total,
        "unknown_count": unknowns,
        "unknown_rate": unknowns / total,
        "high_confidence_errors": high_conf_errs,
        "correct_predictions_rejected_by_margin": correct_rej_margin,
        "incorrect_predictions_rejected_by_margin": incorrect_rej_margin,
        "newly_admitted_correct": newly_admitted_correct,
        "newly_admitted_incorrect": newly_admitted_incorrect,
        "net_useful_admissions": newly_admitted_correct - newly_admitted_incorrect,
        "per_category": per_category,
        "fused": {
            "category_hits": fused_cat_hits,
            "category_accuracy": fused_cat_hits / total,
            "unknown_count": fused_unknowns,
            "high_confidence_errors": fused_high_conf_errs,
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="outputs/visual_prompt_v2_comparison.json")
    parser.add_argument("--output", default="outputs/category_aware_margin_ablation.json")
    args = parser.parse_args()

    eval_rows = run_ablation(args.input)

    summaries = {
        "ctrl1_v1_genre": summarize_config(eval_rows, "ctrl1_v1_genre"),
        "exp1_v1_cat":    summarize_config(eval_rows, "exp1_v1_cat", baseline_cfg_id="ctrl1_v1_genre"),
        "ctrl2_v2_genre": summarize_config(eval_rows, "ctrl2_v2_genre"),
        "exp2_v2_cat":    summarize_config(eval_rows, "exp2_v2_cat", baseline_cfg_id="ctrl2_v2_genre"),
    }

    report = {
        "summaries": summaries,
        "rows": eval_rows,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Ablation complete. Saved to {out_path}")


if __name__ == "__main__":
    main()
