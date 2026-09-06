"""Evaluation-only transcript description ablation utilities.

Nothing in ``magic_hour_subtitles`` imports this module.  The production
description set, classifier defaults, thresholds, and hybrid policy remain the
control implementation.
"""
from __future__ import annotations

from typing import Mapping, Sequence

from magic_hour_subtitles.content_classification import (
    GenreCandidate,
    GenrePrediction,
    HeuristicTranscriptGenreClassifier,
    VideoGenre,
    genre_to_content_category,
)
from magic_hour_subtitles.models import Word
from magic_hour_subtitles.semantic_genre import (
    GENRE_DESCRIPTIONS,
    HybridTranscriptGenreClassifier,
    SEMANTIC_GENRES,
    SemanticTranscriptGenreClassifier,
    prepare_semantic_transcript,
)


TRANSCRIPT_DESCRIPTION_V2: dict[VideoGenre, str] = {
    VideoGenre.PODCAST: (
        "Sustained informal discussion between hosts or guests, with conversational "
        "back-and-forth, opinions, reactions, and topic exploration rather than a lesson or explicit interview Q&A."
    ),
    VideoGenre.INTERVIEW: (
        "Explicit question-and-answer exchange: an interviewer asks questions or follow-ups and a guest answers "
        "about experiences, work, views, or events."
    ),
    VideoGenre.COMMENTARY: (
        "A speaker argues, interprets, critiques, or evaluates news, culture, events, or ideas using opinions and analysis."
    ),
    VideoGenre.PERSONAL_STORY: (
        "First-person narrative about past experiences or life events, including what happened, personal consequences, "
        "feelings, family, and reflection."
    ),
    VideoGenre.TALKING_HEAD_EXPLAINER: (
        "One speaker directly explains a point or idea to an audience in an informal monologue, without a personal narrative, "
        "formal lesson, or step-by-step procedure."
    ),
    VideoGenre.TUTORIAL: (
        "A structured lesson that teaches a task or process through ordered stages, demonstrations, examples, and actions for the viewer."
    ),
    VideoGenre.EDUCATIONAL_EXPLAINER: (
        "Factual teaching that defines a concept or explains how and why something works through causes, mechanisms, evidence, and examples."
    ),
    VideoGenre.LECTURE: (
        "Formal extended academic teaching with organized claims, definitions, references, and lesson-style transitions addressed to learners."
    ),
    VideoGenre.HOW_TO: (
        "Direct practical instructions telling the viewer how to perform, configure, make, or fix something using imperatives and sequence cues "
        "such as first, next, open, click, select, and use."
    ),
    VideoGenre.PRODUCT_REVIEW: (
        "Evaluation after using a product, discussing features, performance, strengths, weaknesses, value, recommendation, and alternatives."
    ),
    VideoGenre.UNBOXING: (
        "Speech while opening a product package, naming included items, revealing the product, inspecting it, and giving first impressions."
    ),
    VideoGenre.TECH_DEMO: (
        "Demonstration of technology or software operation, with narration of controls, features, behavior, results, or performance as it is used."
    ),
    VideoGenre.PRODUCT_SHOWCASE: (
        "Promotional presentation emphasizing a product's benefits, design, features, availability, or call to action rather than balanced evaluation."
    ),
    VideoGenre.COMPARISON: (
        "Explicit comparison of two or more products or choices using contrasts, differences, tradeoffs, versus language, and a recommendation."
    ),
    VideoGenre.COMEDY: (
        "Spoken humor with jokes, comic observations, absurd situations, setup and punchline, or dialogue intended to make the audience laugh."
    ),
    VideoGenre.MEME: (
        "Very short fragmented internet humor using a recognizable catchphrase, reaction, remix, repeated template, or deliberately absurd exchange."
    ),
    VideoGenre.CHALLENGE: (
        "Participants explicitly accept and attempt a staged dare, stunt, contest, constraint, or timed task, describing its rules or their attempt; "
        "the word challenge alone is insufficient."
    ),
    VideoGenre.SOCIAL_SKIT: (
        "Short scripted dialogue in which speakers act as characters in a staged scenario, usually building to a joke, reveal, or punchline."
    ),
    VideoGenre.GAMEPLAY: (
        "Immediate first-person narration of active video-game play: objectives, enemies, levels, items, mechanics, rounds, and reactions to current actions."
    ),
    VideoGenre.GAMING_STREAM: (
        "Ongoing live-style game narration mixing current gameplay, spontaneous reactions, chat or audience remarks, and extended informal commentary."
    ),
    VideoGenre.SPORTS_HIGHLIGHT: (
        "Rapid play-by-play or recap naming players, teams, scores, notable plays, wins, races, or match moments; transcript evidence may be sparse."
    ),
    VideoGenre.SPORTS_COMMENTARY: (
        "Analysis, opinion, recap, or prediction about athletes, teams, tactics, standings, or sporting events rather than live game actions."
    ),
    VideoGenre.FITNESS_ACTION: (
        "Exercise or movement coaching that names repetitions, sets, muscles, posture, pace, form, or athletic technique during a workout."
    ),
    VideoGenre.CINEMATIC_MONTAGE: (
        "Sparse poetic or atmospheric narration with little conventional dialogue, instruction, explanation, or argument; transcript alone provides weak evidence."
    ),
    VideoGenre.SHORT_FILM: (
        "Scripted dramatic dialogue or narration with characters, scenes, conflict, decisions, and a fictional story arc."
    ),
    VideoGenre.TRAVEL_STORY: (
        "A narrated journey through named places and experiences, describing movement, people, local observations, events, and personal travel reflections."
    ),
    VideoGenre.DOCUMENTARY: (
        "Nonfiction narrative investigating real people, history, places, events, or social issues using factual context, evidence, chronology, or interview excerpts."
    ),
}

TRANSCRIPT_MIN_SCORE = 0.60
TRANSCRIPT_MIN_MARGIN = 0.012
MINILM_CHECKPOINT = "sentence-transformers/all-MiniLM-L6-v2"


def validate_description_mapping(descriptions: Mapping[VideoGenre, str]) -> None:
    """Require exactly the production semantic taxonomy, excluding UNKNOWN."""
    if set(descriptions) != set(SEMANTIC_GENRES):
        missing = sorted(genre.value for genre in set(SEMANTIC_GENRES) - set(descriptions))
        extra = sorted(genre.value for genre in set(descriptions) - set(SEMANTIC_GENRES))
        raise ValueError(f"description taxonomy mismatch; missing={missing}, extra={extra}")
    if any(not text.strip() for text in descriptions.values()):
        raise ValueError("descriptions must be non-empty")


class SharedMiniLMDescriptionEngine:
    """Rank multiple frozen description sets with one local MiniLM instance."""

    def __init__(self, model_name: str = MINILM_CHECKPOINT, *, local_files_only: bool = True) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._tokenizer = None
        self._model = None
        self._description_cache: dict[tuple[tuple[str, str], ...], object] = {}
        self._transcript_cache: dict[str, object] = {}

    def rank(
        self,
        transcript: str,
        allowed_genres: tuple[VideoGenre, ...],
        descriptions: Mapping[VideoGenre, str],
    ) -> tuple[GenreCandidate, ...]:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._tokenizer is None or self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=self.local_files_only,
            )
            self._model = AutoModel.from_pretrained(
                self.model_name, local_files_only=self.local_files_only,
            )
            self._model.eval()
        description_key = tuple((genre.value, descriptions[genre]) for genre in allowed_genres)
        description_embeddings = self._description_cache.get(description_key)
        if description_embeddings is None:
            description_embeddings = self._encode([descriptions[genre] for genre in allowed_genres], torch)
            self._description_cache[description_key] = description_embeddings
        transcript_embedding = self._transcript_cache.get(transcript)
        if transcript_embedding is None:
            transcript_embedding = self._encode([transcript], torch)[0]
            self._transcript_cache[transcript] = transcript_embedding
        similarities = description_embeddings @ transcript_embedding
        candidates = [
            GenreCandidate(genre, min(1.0, max(0.0, (float(score) + 1.0) / 2.0)))
            for genre, score in zip(allowed_genres, similarities.tolist())
        ]
        return tuple(sorted(candidates, key=lambda item: (-item.score, item.genre.value)))

    def _encode(self, texts: list[str], torch):
        encoded = self._tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt",
        )
        with torch.inference_mode():
            output = self._model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(output.size()).float()
        pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)


class DescriptionSetSemanticModel:
    """Adapter from a frozen description mapping to the production model protocol."""

    def __init__(self, engine, descriptions: Mapping[VideoGenre, str]) -> None:
        validate_description_mapping(descriptions)
        self.engine = engine
        self.descriptions = dict(descriptions)

    def classify(self, transcript: str, allowed_genres: tuple[VideoGenre, ...]):
        return self.engine.rank(transcript, allowed_genres, self.descriptions)


def build_experiment_classifiers(engine):
    """Build semantic and hybrid control/V2 classifiers with identical policies."""
    semantic = {}
    hybrid = {}
    for name, descriptions in (("production", GENRE_DESCRIPTIONS), ("v2", TRANSCRIPT_DESCRIPTION_V2)):
        classifier = SemanticTranscriptGenreClassifier(
            DescriptionSetSemanticModel(engine, descriptions),
            min_score=TRANSCRIPT_MIN_SCORE,
            min_margin=TRANSCRIPT_MIN_MARGIN,
        )
        semantic[name] = classifier
        hybrid[name] = HybridTranscriptGenreClassifier(
            classifier, HeuristicTranscriptGenreClassifier(), semantic_weight=0.75,
        )
    return semantic, hybrid


def full_ranking(classifier: SemanticTranscriptGenreClassifier, words: Sequence[Word] | str):
    transcript = prepare_semantic_transcript(words)
    if not transcript:
        return ()
    return classifier.model.classify(transcript, SEMANTIC_GENRES)


def category_rank(candidates: Sequence[GenreCandidate], expected_category) -> int | None:
    for index, candidate in enumerate(candidates, 1):
        if genre_to_content_category(candidate.genre) is expected_category:
            return index
    return None


def candidate_record(candidate: GenreCandidate) -> dict:
    return {
        "genre": candidate.genre.value,
        "category": genre_to_content_category(candidate.genre).value,
        "score": candidate.score,
    }


def prediction_record(prediction: GenrePrediction, expected_genres, expected_category) -> dict:
    category = genre_to_content_category(prediction.genre)
    category_match = category is expected_category
    return {
        "genre": prediction.genre.value,
        "category": category.value,
        "confidence": prediction.confidence,
        "genre_match": prediction.genre in expected_genres,
        "category_match": category_match,
        "unknown": prediction.genre is VideoGenre.UNKNOWN,
        "high_confidence_error": (
            prediction.genre is not VideoGenre.UNKNOWN
            and not category_match
            and prediction.confidence >= TRANSCRIPT_MIN_SCORE
        ),
        "evidence": list(prediction.evidence),
        "candidates": [candidate_record(item) for item in prediction.candidates],
    }


def evaluate_transcript_sample(sample, transcript: str, semantic, hybrid) -> dict:
    expected_genres = sample["expected_genres"]
    expected_category = sample["expected_category_value"]
    heuristic_prediction = HeuristicTranscriptGenreClassifier().classify(transcript)
    row = {
        "id": sample["id"],
        "video": str(sample["video"]),
        "split": sample["split"],
        "expected_genres": [genre.value for genre in expected_genres],
        "expected_category": expected_category.value,
        "speech_availability": sample.get("speech_availability", "unspecified"),
        "transcript_word_count": len(transcript.split()),
        "heuristic": prediction_record(heuristic_prediction, expected_genres, expected_category),
        "configs": {},
    }
    for name in ("production", "v2"):
        ranking = full_ranking(semantic[name], transcript)
        semantic_prediction = semantic[name].classify(transcript)
        hybrid_prediction = hybrid[name].classify(transcript)
        correct_rank = category_rank(ranking, expected_category)
        top = ranking[0] if ranking else None
        row["configs"][name] = {
            "full_ranking": [candidate_record(item) for item in ranking],
            "top3": [candidate_record(item) for item in ranking[:3]],
            "pre_gating_top1_genre_match": bool(top and top.genre in expected_genres),
            "pre_gating_top1_category_match": bool(
                top and genre_to_content_category(top.genre) is expected_category
            ),
            "correct_category_rank": correct_rank,
            "top3_correct_category": bool(correct_rank and correct_rank <= 3),
            "semantic": prediction_record(semantic_prediction, expected_genres, expected_category),
            "hybrid": prediction_record(hybrid_prediction, expected_genres, expected_category),
        }
    return row


def summarize(rows, mode: str) -> dict:
    total = len(rows)
    result = {}
    for name in ("production", "v2"):
        outputs = [row["configs"][name][mode] for row in rows]
        category_hits = sum(item["category_match"] for item in outputs)
        genre_hits = sum(item["genre_match"] for item in outputs)
        summary = {
            "evaluated_count": total,
            "accepted_genre_hits": genre_hits,
            "accepted_genre_accuracy": genre_hits / total if total else None,
            "accepted_category_hits": category_hits,
            "accepted_category_accuracy": category_hits / total if total else None,
            "unknown_count": sum(item["unknown"] for item in outputs),
            "unknown_rate": sum(item["unknown"] for item in outputs) / total if total else None,
            "high_confidence_error_count": sum(item["high_confidence_error"] for item in outputs),
            "per_category": {},
        }
        if mode == "semantic":
            ranks = [row["configs"][name]["correct_category_rank"] for row in rows]
            summary.update({
                "pre_gating_top1_genre_hits": sum(
                    row["configs"][name]["pre_gating_top1_genre_match"] for row in rows
                ),
                "pre_gating_top1_genre_accuracy": (
                    sum(row["configs"][name]["pre_gating_top1_genre_match"] for row in rows) / total
                    if total else None
                ),
                "pre_gating_top1_category_hits": sum(
                    row["configs"][name]["pre_gating_top1_category_match"] for row in rows
                ),
                "pre_gating_top1_category_accuracy": (
                    sum(row["configs"][name]["pre_gating_top1_category_match"] for row in rows) / total
                    if total else None
                ),
                "top3_correct_category_hits": sum(row["configs"][name]["top3_correct_category"] for row in rows),
                "top3_correct_category_recall": (
                    sum(row["configs"][name]["top3_correct_category"] for row in rows) / total
                    if total else None
                ),
                "mean_correct_category_rank": (
                    sum(rank for rank in ranks if rank is not None) / len([rank for rank in ranks if rank is not None])
                    if any(rank is not None for rank in ranks) else None
                ),
                "mean_correct_category_rank_count": sum(rank is not None for rank in ranks),
            })
        for category in sorted({row["expected_category"] for row in rows}):
            selected = [row for row in rows if row["expected_category"] == category]
            hits = sum(row["configs"][name][mode]["category_match"] for row in selected)
            summary["per_category"][category] = {
                "hits": hits,
                "total": len(selected),
                "accuracy": hits / len(selected),
            }
        result[name] = summary
    return result


def heuristic_audit(rows) -> dict:
    triggered = [row for row in rows if not row["heuristic"]["unknown"]]
    audit = {
        "evaluated_count": len(rows),
        "triggered_count": len(triggered),
        "correct_count": sum(row["heuristic"]["category_match"] for row in triggered),
        "wrong_count": sum(not row["heuristic"]["category_match"] for row in triggered),
        "contributed_nothing_count": len(rows) - len(triggered),
        "by_config": {},
    }
    for name in ("production", "v2"):
        improved = []
        harmed = []
        override = []
        for row in rows:
            semantic = row["configs"][name]["semantic"]
            hybrid = row["configs"][name]["hybrid"]
            if semantic["category_match"] != hybrid["category_match"]:
                (improved if hybrid["category_match"] else harmed).append(row["id"])
            if semantic["genre"] != hybrid["genre"]:
                override.append(row["id"])
        audit["by_config"][name] = {
            "semantic_to_hybrid_improved_ids": improved,
            "semantic_to_hybrid_harmed_ids": harmed,
            "genre_override_ids": override,
            "confidence_only_contribution_count": sum(
                not row["heuristic"]["unknown"]
                and row["configs"][name]["semantic"]["genre"] == row["configs"][name]["hybrid"]["genre"]
                for row in rows
            ),
        }
    return audit


validate_description_mapping(TRANSCRIPT_DESCRIPTION_V2)
