"""Pure offline fusion policies. Production GenreFusion does not import this module."""
from __future__ import annotations

import math
from enum import Enum
from statistics import mean
from typing import Iterable, Mapping, Sequence

from magic_hour_subtitles.content_classification import (
    ContentClassification, GenreCandidate, GenreFusion, GenrePrediction,
    VideoGenre, genre_to_content_category,
)
from magic_hour_subtitles.style_profiles import ContentCategory


class Aggregation(str, Enum):
    MAX = "max"
    TOP_K_MEAN = "top-k-mean"
    NORMALIZED_SUM = "normalized-sum"


class FusionStrategy(str, Enum):
    CURRENT = "current"
    CATEGORY_MAX = "category-max"
    CATEGORY_TOP_K = "category-top-k"
    SUPPORT_RESCUE = "support-rescue"
    SOFT_DISAGREEMENT = "soft-disagreement"


TRANSCRIPT_WEIGHT = 0.67
VISUAL_WEIGHT = 0.33
MIN_SCORE = 0.60
RESCUE_SCORE = 0.65
SOFT_DISAGREEMENT_PENALTY = 0.03


def aggregate_category_scores(
    candidates: Sequence[GenreCandidate],
    method: Aggregation | str,
    *,
    top_k: int = 2,
) -> Mapping[ContentCategory, float]:
    """Aggregate uncalibrated genre scores without rewarding category size."""
    method = Aggregation(method)
    if top_k < 1:
        raise ValueError("top_k must be positive")
    grouped: dict[ContentCategory, list[float]] = {}
    for candidate in candidates:
        if candidate.genre is VideoGenre.UNKNOWN:
            continue
        grouped.setdefault(genre_to_content_category(candidate.genre), []).append(candidate.score)
    result = {}
    for category, scores in grouped.items():
        selected = sorted(scores, reverse=True)[:top_k]
        if method is Aggregation.MAX:
            score = selected[0]
        elif method is Aggregation.TOP_K_MEAN:
            score = mean(selected)
        else:
            score = sum(selected) / math.sqrt(len(selected))
        result[category] = min(1.0, max(0.0, score))
    return result


def _candidates(prediction: GenrePrediction | None) -> tuple[GenreCandidate, ...]:
    if prediction is None:
        return ()
    if prediction.candidates:
        return prediction.candidates
    if prediction.genre is not VideoGenre.UNKNOWN:
        return (GenreCandidate(prediction.genre, prediction.confidence),)
    return ()


def _combine_categories(transcript, visual, method):
    modality = (
        (aggregate_category_scores(_candidates(transcript), method), TRANSCRIPT_WEIGHT),
        (aggregate_category_scores(_candidates(visual), method), VISUAL_WEIGHT),
    )
    categories = {category for scores, _ in modality for category in scores}
    combined = {}
    for category in categories:
        evidence = [(scores[category], weight) for scores, weight in modality if category in scores]
        combined[category] = sum(score * weight for score, weight in evidence) / sum(weight for _, weight in evidence)
    return combined


def _best_genre(category, transcript, visual):
    scores: dict[VideoGenre, tuple[float, float]] = {}
    for prediction, weight in ((transcript, TRANSCRIPT_WEIGHT), (visual, VISUAL_WEIGHT)):
        for candidate in _candidates(prediction):
            if genre_to_content_category(candidate.genre) is category:
                total, weights = scores.get(candidate.genre, (0.0, 0.0))
                scores[candidate.genre] = (total + weight * candidate.score, weights + weight)
    return max(scores, key=lambda genre: (scores[genre][0] / scores[genre][1], genre.value))


def _result(category_scores, transcript, visual, *, threshold=MIN_SCORE):
    if not category_scores:
        return ContentClassification(VideoGenre.UNKNOWN, ContentCategory.OTHER, 0.0)
    category, score = max(category_scores.items(), key=lambda item: (item[1], item[0].value))
    if score < threshold:
        return ContentClassification(VideoGenre.UNKNOWN, ContentCategory.OTHER, score)
    return ContentClassification(_best_genre(category, transcript, visual), category, score)


def run_strategy(strategy, transcript, visual):
    strategy = FusionStrategy(strategy)
    if strategy is FusionStrategy.CURRENT:
        return GenreFusion().fuse(transcript, visual)
    if strategy is FusionStrategy.CATEGORY_MAX:
        return _result(_combine_categories(transcript, visual, Aggregation.MAX), transcript, visual)
    if strategy is FusionStrategy.CATEGORY_TOP_K:
        return _result(_combine_categories(transcript, visual, Aggregation.TOP_K_MEAN), transcript, visual)
    if strategy is FusionStrategy.SUPPORT_RESCUE:
        regular = _result(_combine_categories(transcript, visual, Aggregation.TOP_K_MEAN), transcript, visual)
        weak = tuple(prediction for prediction in (transcript, visual)
                     if prediction is None or prediction.genre is VideoGenre.UNKNOWN or prediction.confidence < MIN_SCORE)
        if weak:
            rescue_scores = _combine_categories(transcript, visual, Aggregation.NORMALIZED_SUM)
            rescued = _result(rescue_scores, transcript, visual, threshold=RESCUE_SCORE)
            if rescued.genre is not VideoGenre.UNKNOWN:
                return rescued
        return regular

    transcript_category = (genre_to_content_category(transcript.genre)
                           if transcript and transcript.genre is not VideoGenre.UNKNOWN else None)
    visual_category = (genre_to_content_category(visual.genre)
                       if visual and visual.genre is not VideoGenre.UNKNOWN else None)
    if transcript_category is not None and visual_category is not None and transcript_category is not visual_category:
        winner = max((transcript, visual), key=lambda prediction: prediction.confidence)
        score = max(0.0, winner.confidence - SOFT_DISAGREEMENT_PENALTY)
        if score < MIN_SCORE:
            return ContentClassification(VideoGenre.UNKNOWN, ContentCategory.OTHER, score)
        return ContentClassification(winner.genre, genre_to_content_category(winner.genre), score)
    return GenreFusion().fuse(transcript, visual)


def prediction_from_row(row):
    candidates = tuple(GenreCandidate(VideoGenre(item["genre"]), item["score"])
                       for item in row.get("candidates", ()))
    return GenrePrediction(VideoGenre(row["genre"]), row["score"], tuple(row.get("evidence", ())), candidates)


def _modality_result(row, name):
    prediction = row[name]
    return {
        "genre": prediction["genre"],
        "category": prediction["category"],
        "confidence": prediction["score"],
        "candidates": list(prediction.get("candidates", ())),
        "evidence": list(prediction.get("evidence", ())),
        "error": row.get(f"{name}_error"),
    }


def _disagreement(transcript, visual, expected_category):
    transcript_unknown = transcript["genre"] == VideoGenre.UNKNOWN.value
    visual_unknown = visual["genre"] == VideoGenre.UNKNOWN.value
    if transcript_unknown and visual_unknown:
        kind = "both-unknown"
    elif transcript_unknown or visual_unknown:
        kind = "one-unknown"
    elif transcript["genre"] == visual["genre"]:
        kind = "none"
    elif transcript["category"] == visual["category"]:
        kind = "same-category"
    else:
        kind = "cross-category"

    transcript_correct = transcript["category"] == expected_category
    visual_correct = visual["category"] == expected_category
    correct_modality = (
        "both" if transcript_correct and visual_correct
        else "transcript" if transcript_correct
        else "visual" if visual_correct
        else "neither"
    )
    return {
        "type": kind,
        "genre_disagreement": transcript["genre"] != visual["genre"],
        "category_disagreement": transcript["category"] != visual["category"],
        "confidence_gap": (
            abs(transcript["confidence"] - visual["confidence"])
            if not transcript_unknown and not visual_unknown else None
        ),
        "correct_modality": correct_modality,
    }


def _change_outcome(production_correct, experimental_correct, category_changed):
    if not category_changed:
        return "unchanged"
    if not production_correct and experimental_correct:
        return "improved"
    if production_correct and not experimental_correct:
        return "worsened"
    return "changed-neutral"


def determine_winners(outcomes):
    """Return category-correct strategies only when results distinguish them."""
    winners = [name for name, outcome in outcomes.items() if outcome["category_match"]]
    determinable = 0 < len(winners) < len(outcomes)
    return (winners if determinable else []), determinable


def evaluate_strategies(rows: Iterable[dict]):
    results = []
    for row in rows:
        transcript = prediction_from_row(row["transcript"])
        visual = prediction_from_row(row["visual"])
        raw_outcomes = {}
        for strategy in FusionStrategy:
            prediction = run_strategy(strategy, transcript, visual)
            raw_outcomes[strategy.value] = {
                "genre": prediction.genre.value,
                "category": prediction.category.value,
                "confidence": prediction.confidence,
            }
        expected_genres = list(row["expected_genres"])
        expected_category = row["expected_category"]
        production = raw_outcomes[FusionStrategy.CURRENT.value]
        production_correct = production["category"] == expected_category
        outcomes = {}
        for strategy in FusionStrategy:
            name = strategy.value
            outcome = raw_outcomes[name]
            category_correct = outcome["category"] == expected_category
            category_changed = outcome["category"] != production["category"]
            outcomes[name] = {
                **outcome,
                "genre_match": outcome["genre"] in expected_genres,
                "category_match": category_correct,
                "low_confidence_error": not category_correct and outcome["confidence"] < MIN_SCORE,
                "high_confidence_error": not category_correct and outcome["confidence"] >= MIN_SCORE,
                "changed_from_production_genre": outcome["genre"] != production["genre"],
                "changed_from_production_category": category_changed,
                "change_outcome": (
                    "baseline" if strategy is FusionStrategy.CURRENT else
                    _change_outcome(production_correct, category_correct, category_changed)
                ),
            }

        correct_strategies, winner_determinable = determine_winners(outcomes)
        transcript_result = _modality_result(row, "transcript")
        visual_result = _modality_result(row, "visual")
        results.append({
            "id": row["id"],
            "video": row.get("video", row["id"]),
            "split": row.get("split"),
            "label_confidence": row.get("label_confidence"),
            "notes": row.get("notes", ""),
            "expected": {
                "accepted_genres": expected_genres,
                "category": expected_category,
            },
            "modalities": {
                "transcript": transcript_result,
                "visual": visual_result,
            },
            "disagreement": _disagreement(
                transcript_result, visual_result, expected_category,
            ),
            "strategies": outcomes,
            "winning_strategies": correct_strategies if winner_determinable else [],
            "winner_determinable": winner_determinable,
            "diagnostics": {
                "transcript_category_scores": {
                    key.value: value for key, value in aggregate_category_scores(
                        _candidates(transcript), Aggregation.TOP_K_MEAN,
                    ).items()
                },
                "visual_category_scores": {
                    key.value: value for key, value in aggregate_category_scores(
                        _candidates(visual), Aggregation.TOP_K_MEAN,
                    ).items()
                },
            },
        })
    return results
