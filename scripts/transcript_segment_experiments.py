"""Evaluation-only ASR-segment representation ablation utilities."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from magic_hour_subtitles.content_classification import (
    GenreCandidate,
    GenrePrediction,
    HeuristicTranscriptGenreClassifier,
    VideoGenre,
    genre_to_content_category,
)
from magic_hour_subtitles.semantic_genre import (
    GENRE_DESCRIPTIONS,
    HybridTranscriptGenreClassifier,
    SEMANTIC_GENRES,
    SemanticTranscriptGenreClassifier,
    prepare_semantic_transcript,
)
from scripts.transcript_description_experiments import (
    TRANSCRIPT_DESCRIPTION_V2,
    TRANSCRIPT_MIN_MARGIN,
    TRANSCRIPT_MIN_SCORE,
    candidate_record,
    category_rank,
    prediction_record,
    validate_description_mapping,
)


SEGMENT_TOP_K = 3
REPRESENTATIONS = (
    "full-transcript",
    "segment-max",
    "segment-top-k-mean",
    "segment-mean",
)
DESCRIPTION_SETS = {
    "production": GENRE_DESCRIPTIONS,
    "v2": TRANSCRIPT_DESCRIPTION_V2,
}


def usable_segments(segments: Sequence[str]) -> tuple[str, ...]:
    """Normalize whitespace and drop deterministic empty/noise-only segments."""
    result = []
    for segment in segments:
        text = " ".join(str(segment).split())
        if text and re.search(r"[A-Za-z0-9]", text):
            result.append(text)
    return tuple(result)


def aggregate_segment_candidates(
    segment_rankings: Sequence[Sequence[GenreCandidate]],
    method: str,
    *,
    top_k: int = SEGMENT_TOP_K,
) -> tuple[GenreCandidate, ...]:
    """Aggregate independently scored segments without additive score inflation."""
    if method not in {"segment-max", "segment-top-k-mean", "segment-mean"}:
        raise ValueError(f"unsupported segment aggregation: {method}")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not segment_rankings:
        return ()
    per_segment = []
    for ranking in segment_rankings:
        scores = {candidate.genre: candidate.score for candidate in ranking}
        if set(scores) != set(SEMANTIC_GENRES):
            raise ValueError("every segment ranking must cover the semantic taxonomy")
        per_segment.append(scores)
    candidates = []
    for genre in SEMANTIC_GENRES:
        scores = sorted((item[genre] for item in per_segment), reverse=True)
        if method == "segment-max":
            score = scores[0]
        elif method == "segment-top-k-mean":
            selected = scores[:top_k]
            score = sum(selected) / len(selected)
        else:
            score = sum(scores) / len(scores)
        candidates.append(GenreCandidate(genre, score))
    return tuple(sorted(candidates, key=lambda item: (-item.score, item.genre.value)))


class FixedCandidateModel:
    """Present an already aggregated ranking to the unchanged semantic gate."""

    def __init__(self, candidates: Sequence[GenreCandidate]) -> None:
        self.candidates = tuple(candidates)

    def classify(self, _transcript: str, _allowed_genres: tuple[VideoGenre, ...]):
        return self.candidates


def classify_candidates(
    candidates: Sequence[GenreCandidate],
    transcript: str,
    *,
    hybrid: bool = False,
) -> GenrePrediction:
    if not candidates:
        return GenrePrediction(VideoGenre.UNKNOWN, 0.0, ("empty segment ranking",))
    semantic = SemanticTranscriptGenreClassifier(
        FixedCandidateModel(candidates),
        min_score=TRANSCRIPT_MIN_SCORE,
        min_margin=TRANSCRIPT_MIN_MARGIN,
    )
    if hybrid:
        return HybridTranscriptGenreClassifier(
            semantic, HeuristicTranscriptGenreClassifier(), semantic_weight=0.75,
        ).classify(transcript)
    return semantic.classify(transcript)


def _ranking_for_representation(
    engine,
    descriptions: Mapping[VideoGenre, str],
    full_transcript: str,
    segment_texts: Sequence[str],
    representation: str,
):
    if representation == "full-transcript":
        prepared = prepare_semantic_transcript(full_transcript)
        return engine.rank(prepared, SEMANTIC_GENRES, descriptions)
    segment_rankings = [
        engine.rank(segment, SEMANTIC_GENRES, descriptions)
        for segment in segment_texts
    ]
    return aggregate_segment_candidates(segment_rankings, representation)


def evaluate_segment_sample(sample, full_transcript: str, segments: Sequence[str], engine) -> dict:
    segment_texts = usable_segments(segments)
    if not full_transcript.strip() or not segment_texts:
        raise ValueError("usable full transcript and ASR segments are required")
    expected_genres = sample["expected_genres"]
    expected_category = sample["expected_category_value"]
    row = {
        "id": sample["id"],
        "video": str(sample["video"]),
        "split": sample["split"],
        "expected_genres": [genre.value for genre in expected_genres],
        "expected_category": expected_category.value,
        "speech_availability": sample.get("speech_availability", "unspecified"),
        "transcript_word_count": len(full_transcript.split()),
        "full_transcript": full_transcript,
        "segment_count": len(segment_texts),
        "segments": [{"index": index, "text": text} for index, text in enumerate(segment_texts)],
        "heuristic": prediction_record(
            HeuristicTranscriptGenreClassifier().classify(full_transcript),
            expected_genres,
            expected_category,
        ),
        "configs": {},
    }
    for description_name, descriptions in DESCRIPTION_SETS.items():
        validate_description_mapping(descriptions)
        for representation in REPRESENTATIONS:
            config_name = f"{description_name}/{representation}"
            ranking = _ranking_for_representation(
                engine, descriptions, full_transcript, segment_texts, representation,
            )
            semantic = classify_candidates(ranking, full_transcript)
            correct_rank = category_rank(ranking, expected_category)
            top = ranking[0]
            row["configs"][config_name] = {
                "description_set": description_name,
                "representation": representation,
                "full_ranking": [candidate_record(item) for item in ranking],
                "top3": [candidate_record(item) for item in ranking[:3]],
                "pre_gating_top1_genre_match": top.genre in expected_genres,
                "pre_gating_top1_category_match": (
                    genre_to_content_category(top.genre) is expected_category
                ),
                "correct_category_rank": correct_rank,
                "top3_correct_category": bool(correct_rank and correct_rank <= 3),
                "semantic": prediction_record(semantic, expected_genres, expected_category),
            }
    return row


def summarize_config(rows: Sequence[dict], config_name: str, *, mode: str = "semantic") -> dict:
    total = len(rows)
    outputs = [row["configs"][config_name][mode] for row in rows]
    ranks = [row["configs"][config_name]["correct_category_rank"] for row in rows]
    summary = {
        "evaluated_count": total,
        "accepted_genre_hits": sum(item["genre_match"] for item in outputs),
        "accepted_category_hits": sum(item["category_match"] for item in outputs),
        "unknown_count": sum(item["unknown"] for item in outputs),
        "high_confidence_error_count": sum(item["high_confidence_error"] for item in outputs),
        "pre_gating_top1_genre_hits": sum(
            row["configs"][config_name]["pre_gating_top1_genre_match"] for row in rows
        ),
        "pre_gating_top1_category_hits": sum(
            row["configs"][config_name]["pre_gating_top1_category_match"] for row in rows
        ),
        "top3_correct_category_hits": sum(
            row["configs"][config_name]["top3_correct_category"] for row in rows
        ),
        "mean_correct_category_rank": (
            sum(rank for rank in ranks if rank is not None) / sum(rank is not None for rank in ranks)
            if any(rank is not None for rank in ranks) else None
        ),
        "mean_correct_category_rank_count": sum(rank is not None for rank in ranks),
        "per_category": {},
    }
    for key in (
        "accepted_genre_hits", "accepted_category_hits", "unknown_count",
        "pre_gating_top1_genre_hits", "pre_gating_top1_category_hits",
        "top3_correct_category_hits",
    ):
        summary[key.replace("hits", "accuracy").replace("unknown_count", "unknown_rate")] = (
            summary[key] / total if total else None
        )
    for category in sorted({row["expected_category"] for row in rows}):
        selected = [row for row in rows if row["expected_category"] == category]
        hits = sum(row["configs"][config_name][mode]["category_match"] for row in selected)
        summary["per_category"][category] = {
            "hits": hits,
            "total": len(selected),
            "accuracy": hits / len(selected),
        }
    return summary


def annotate_changes(rows: Sequence[dict], config_name: str) -> list[dict]:
    description_name = config_name.split("/", 1)[0]
    baseline_name = f"{description_name}/full-transcript"
    changes = []
    for row in rows:
        baseline = row["configs"][baseline_name]["semantic"]
        experiment = row["configs"][config_name]["semantic"]
        if baseline["category"] == experiment["category"]:
            continue
        if not baseline["category_match"] and experiment["category_match"]:
            outcome = "improvement"
        elif baseline["category_match"] and not experiment["category_match"]:
            outcome = "regression"
        else:
            outcome = "changed-neutral"
        changes.append({
            "id": row["id"],
            "expected_category": row["expected_category"],
            "baseline_genre": baseline["genre"],
            "baseline_category": baseline["category"],
            "baseline_confidence": baseline["confidence"],
            "result_genre": experiment["genre"],
            "result_category": experiment["category"],
            "result_confidence": experiment["confidence"],
            "outcome": outcome,
        })
    return changes


def add_hybrid_results(rows: Sequence[dict], config_name: str) -> None:
    for row in rows:
        config = row["configs"][config_name]
        ranking = tuple(
            GenreCandidate(VideoGenre(item["genre"]), item["score"])
            for item in config["full_ranking"]
        )
        expected_genres = tuple(VideoGenre(item) for item in row["expected_genres"])
        expected_category = genre_to_content_category(expected_genres[0])
        prediction = classify_candidates(
            ranking,
            row["full_transcript"],
            hybrid=True,
        )
        config["hybrid"] = prediction_record(prediction, expected_genres, expected_category)


def strongest_correct_segment_evidence(row: dict, config_name: str, engine) -> dict | None:
    description_name = config_name.split("/", 1)[0]
    descriptions = DESCRIPTION_SETS[description_name]
    expected_category = row["expected_category"]
    best = None
    for segment in row["segments"]:
        ranking = engine.rank(segment["text"], SEMANTIC_GENRES, descriptions)
        candidate = next(
            item for item in ranking
            if genre_to_content_category(item.genre).value == expected_category
        )
        record = {
            "segment_index": segment["index"],
            "segment_text": segment["text"],
            "genre": candidate.genre.value,
            "category": expected_category,
            "score": candidate.score,
        }
        if best is None or record["score"] > best["score"]:
            best = record
    return best
