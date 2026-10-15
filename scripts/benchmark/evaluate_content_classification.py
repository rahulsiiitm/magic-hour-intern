"""Compare heuristic, semantic, and hybrid transcript genre classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

from magic_hour_subtitles._1_understanding.classification_evaluation import (
    evaluate_classifier,
    load_classification_manifest,
)
from magic_hour_subtitles._1_understanding.content_classification import HeuristicTranscriptGenreClassifier
from magic_hour_subtitles._1_understanding.semantic_genre import (
    HybridTranscriptGenreClassifier,
    SemanticTranscriptGenreClassifier,
    TransformersEmbeddingGenreModel,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("benchmarks/manifests/production/content_classification.json"),
    )
    parser.add_argument(
        "--mode",
        choices=("heuristic", "semantic", "hybrid", "all"),
        default="all",
    )
    args = parser.parse_args()

    samples = load_classification_manifest(args.manifest)
    heuristic = HeuristicTranscriptGenreClassifier()
    semantic = SemanticTranscriptGenreClassifier(TransformersEmbeddingGenreModel())
    classifiers = {
        "heuristic": heuristic,
        "semantic": semantic,
        "hybrid": HybridTranscriptGenreClassifier(semantic, heuristic),
    }
    selected = classifiers if args.mode == "all" else {args.mode: classifiers[args.mode]}

    print(f"samples: {len(samples)}")
    print("classifier  genre_accuracy  category_accuracy  unknown_rate")
    for name, classifier in selected.items():
        metrics = evaluate_classifier(classifier, samples)
        print(
            f"{name:<10}  {metrics.genre_accuracy:>14.3f}  "
            f"{metrics.category_accuracy:>17.3f}  {metrics.unknown_rate:>12.3f}"
        )
        categories = ", ".join(
            f"{category.value}={score:.2f}"
            for category, score in metrics.per_category_accuracy
        )
        print(f"  per-category: {categories}")
        if metrics.confusions:
            confusions = ", ".join(
                f"{expected.value}->{predicted.value}:{count}"
                for expected, predicted, count in metrics.confusions[:8]
            )
            print(f"  top confusions: {confusions}")


if __name__ == "__main__":
    main()
