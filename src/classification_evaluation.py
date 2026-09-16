"""Pure-Python evaluation helpers for transcript genre classifiers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ._1_understanding.content_classification import TranscriptGenreClassifier, VideoGenre, genre_to_content_category
from src._3_creative.style.style_profiles import ContentCategory


@dataclass(frozen=True)
class ClassificationSample:
    sample_id: str
    transcript: str
    expected_genre: VideoGenre
    expected_category: ContentCategory


@dataclass(frozen=True)
class ClassificationMetrics:
    total: int
    genre_accuracy: float
    category_accuracy: float
    unknown_rate: float
    per_category_accuracy: tuple[tuple[ContentCategory, float], ...]
    confusions: tuple[tuple[VideoGenre, VideoGenre, int], ...]
    format_accuracy: float = 0.0


def load_classification_manifest(path: str | Path) -> tuple[ClassificationSample, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError("classification manifest must contain a samples list")
    samples = []
    seen_ids = set()
    for raw in raw_samples:
        sample = ClassificationSample(
            sample_id=str(raw["id"]),
            transcript=str(raw["transcript"]),
            expected_genre=VideoGenre(raw["expected_genre"]),
            expected_category=ContentCategory(raw["expected_category"]),
        )
        if not sample.sample_id or sample.sample_id in seen_ids:
            raise ValueError("classification sample ids must be non-empty and unique")
        if genre_to_content_category(sample.expected_genre) is not sample.expected_category:
            raise ValueError(f"genre/category mismatch for sample {sample.sample_id}")
        seen_ids.add(sample.sample_id)
        samples.append(sample)
    return tuple(samples)


def evaluate_classifier(
    classifier: TranscriptGenreClassifier,
    samples: tuple[ClassificationSample, ...],
) -> ClassificationMetrics:
    if not samples:
        raise ValueError("classification benchmark cannot be empty")
    from ._1_understanding.content_profile import genre_to_content_format

    genre_correct = 0
    category_correct = 0
    format_correct = 0
    unknown = 0
    category_totals: dict[ContentCategory, int] = {}
    category_hits: dict[ContentCategory, int] = {}
    confusion_counts: dict[tuple[VideoGenre, VideoGenre], int] = {}
    for sample in samples:
        prediction = classifier.classify(sample.transcript)
        predicted_category = genre_to_content_category(prediction.genre)
        predicted_format = genre_to_content_format(prediction.genre)
        expected_format = genre_to_content_format(sample.expected_genre)

        genre_correct += prediction.genre is sample.expected_genre
        category_correct += predicted_category is sample.expected_category
        format_correct += predicted_format is expected_format
        unknown += prediction.genre is VideoGenre.UNKNOWN
        category_totals[sample.expected_category] = category_totals.get(sample.expected_category, 0) + 1
        category_hits[sample.expected_category] = category_hits.get(sample.expected_category, 0) + (
            predicted_category is sample.expected_category
        )
        if prediction.genre is not sample.expected_genre:
            key = (sample.expected_genre, prediction.genre)
            confusion_counts[key] = confusion_counts.get(key, 0) + 1
    total = len(samples)
    per_category = tuple(
        (category, category_hits.get(category, 0) / count)
        for category, count in sorted(category_totals.items(), key=lambda item: item[0].value)
    )
    confusions = tuple(
        (expected, predicted, count)
        for (expected, predicted), count in sorted(
            confusion_counts.items(),
            key=lambda item: (-item[1], item[0][0].value, item[0][1].value),
        )
    )
    return ClassificationMetrics(
        total,
        genre_correct / total,
        category_correct / total,
        unknown / total,
        per_category,
        confusions,
        format_accuracy=format_correct / total,
    )
