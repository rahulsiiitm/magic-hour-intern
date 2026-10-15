"""Semantic transcript classification behind a replaceable model boundary."""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol, Sequence

from .content_classification import (
    ContentClassifierMode,
    GenreCandidate,
    GenrePrediction,
    HeuristicTranscriptGenreClassifier,
    TranscriptGenreClassifier,
    VideoGenre,
    genre_to_content_category,
)
from magic_hour_subtitles.core.models import Word


GENRE_DESCRIPTIONS: dict[VideoGenre, str] = {
    VideoGenre.PODCAST: "A host-led conversational podcast discussion, often with guests and open-ended dialogue.",
    VideoGenre.INTERVIEW: "One person asks another questions about their experience, work, views, or story.",
    VideoGenre.COMMENTARY: "A speaker gives opinions, interpretation, criticism, or analysis directly to an audience.",
    VideoGenre.PERSONAL_STORY: "A person narrates a personal experience, memory, life event, or lesson they lived through.",
    VideoGenre.TALKING_HEAD_EXPLAINER: "A presenter directly explains an idea or topic without step-by-step instruction.",
    VideoGenre.TUTORIAL: "Structured step-by-step instruction teaching the viewer to complete a task or learn a process.",
    VideoGenre.EDUCATIONAL_EXPLAINER: "Educational content explains a concept, mechanism, fact, or theory for understanding.",
    VideoGenre.LECTURE: "Formal teaching or an extended academic presentation delivered to learners.",
    VideoGenre.HOW_TO: "Practical directions showing exactly how to perform, configure, make, or fix something.",
    VideoGenre.PRODUCT_REVIEW: "A creator evaluates a product after use, discussing experience, strengths, weaknesses, value, or recommendations.",
    VideoGenre.UNBOXING: "A creator opens packaging, reveals a product, examines included items, and gives first impressions.",
    VideoGenre.TECH_DEMO: "A demonstration of technology features, operation, capabilities, performance, or software behavior.",
    VideoGenre.PRODUCT_SHOWCASE: "A polished presentation highlights a product's design, benefits, features, or appearance.",
    VideoGenre.COMPARISON: "Two or more products, choices, or versions are compared to explain differences and recommend one.",
    VideoGenre.COMEDY: "Humorous spoken content designed around jokes, funny observations, or comic situations.",
    VideoGenre.MEME: "Short internet-native humor built around a recognizable meme, reaction, or repeated format.",
    VideoGenre.CHALLENGE: "Participants attempt a challenge, constraint, contest, dare, or timed goal for entertainment.",
    VideoGenre.SOCIAL_SKIT: "A short scripted social-media scene with characters, dialogue, and a punchline or scenario.",
    VideoGenre.GAMEPLAY: "The speaker narrates or discusses active play, rounds, objectives, enemies, or progress in a video game.",
    VideoGenre.GAMING_STREAM: "Livestream-style gaming content combining active gameplay with ongoing audience commentary.",
    VideoGenre.SPORTS_HIGHLIGHT: "Notable moments and play-by-play action from a sport, match, race, or competition.",
    VideoGenre.SPORTS_COMMENTARY: "Analysis, opinion, recap, or prediction about athletes, teams, tactics, or sporting events.",
    VideoGenre.FITNESS_ACTION: "Exercise, workout, movement training, or athletic technique demonstrated in action.",
    VideoGenre.CINEMATIC_MONTAGE: "A visually driven sequence of scenes forming atmosphere or a story with little direct explanation.",
    VideoGenre.SHORT_FILM: "A scripted dramatic narrative with characters, scenes, conflict, and cinematic storytelling.",
    VideoGenre.TRAVEL_STORY: "A narrated journey through places, people, landscapes, and experiences while travelling.",
    VideoGenre.DOCUMENTARY: "Nonfiction storytelling investigates real people, events, places, history, or social subjects.",
}

SEMANTIC_GENRES = tuple(GENRE_DESCRIPTIONS)


def prepare_semantic_transcript(
    words: Sequence[Word] | str,
    *,
    max_words: int = 240,
) -> str:
    """Build bounded beginning/middle/end context from normalized transcript."""
    if max_words < 3:
        raise ValueError("max_words must be at least 3")
    text = words if isinstance(words, str) else " ".join(word.text for word in words)
    tokens = text.split()
    if len(tokens) <= max_words:
        return " ".join(tokens)

    beginning_count = max_words // 3
    middle_count = max_words // 3
    end_count = max_words - beginning_count - middle_count
    middle_start = max(0, (len(tokens) - middle_count) // 2)
    selected = (
        tokens[:beginning_count]
        + ["[middle]"]
        + tokens[middle_start:middle_start + middle_count]
        + ["[end]"]
        + tokens[-end_count:]
    )
    return " ".join(selected)


class GenreSemanticModel(Protocol):
    def classify(
        self,
        transcript: str,
        allowed_genres: tuple[VideoGenre, ...],
    ) -> tuple[GenreCandidate, ...]: ...


class TransformersEmbeddingGenreModel:
    """CPU-capable description-similarity adapter using cached MiniLM."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._tokenizer = None
        self._model = None
        self._description_cache: dict[tuple[VideoGenre, ...], object] = {}

    def classify(
        self,
        transcript: str,
        allowed_genres: tuple[VideoGenre, ...],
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

        descriptions = self._description_cache.get(allowed_genres)
        if descriptions is None:
            descriptions = self._encode(
                [GENRE_DESCRIPTIONS[genre] for genre in allowed_genres], torch,
            )
            self._description_cache[allowed_genres] = descriptions
        transcript_embedding = self._encode([transcript], torch)[0]
        similarities = descriptions @ transcript_embedding
        candidates = [
            GenreCandidate(genre, min(1.0, max(0.0, (float(score) + 1.0) / 2.0)))
            for genre, score in zip(allowed_genres, similarities.tolist())
        ]
        return tuple(sorted(candidates, key=lambda item: (-item.score, item.genre.value)))

    def _encode(self, texts: list[str], torch):
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = self._model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(output.size()).float()
        pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)


class SemanticTranscriptGenreClassifier:
    """Rank genre descriptions semantically and reject weak/ambiguous results."""

    def __init__(
        self,
        model: GenreSemanticModel,
        *,
        fallback: TranscriptGenreClassifier | None = None,
        min_score: float = 0.60,
        min_margin: float = 0.012,
        candidate_limit: int = 3,
    ) -> None:
        self.model = model
        self.fallback = fallback
        self.min_score = min_score
        self.min_margin = min_margin
        self.candidate_limit = candidate_limit

    def classify(self, words: Sequence[Word] | str) -> GenrePrediction:
        transcript = prepare_semantic_transcript(words)
        if not transcript:
            return GenrePrediction(VideoGenre.UNKNOWN, 0.0, ("empty transcript",))
        try:
            candidates = self.model.classify(transcript, SEMANTIC_GENRES)
            self._validate_candidates(candidates)
        except Exception as exc:
            return self._fallback(words, f"semantic unavailable:{type(exc).__name__}")

        ranked = tuple(sorted(candidates, key=lambda item: (-item.score, item.genre.value)))
        top = ranked[0]
        margin = top.score - ranked[1].score if len(ranked) > 1 else top.score
        diagnostics = ranked[:self.candidate_limit]
        evidence = (
            f"semantic-model:{type(self.model).__name__}",
            f"semantic-margin:{margin:.3f}",
        )
        if top.score < self.min_score or margin < self.min_margin:
            return GenrePrediction(
                VideoGenre.UNKNOWN,
                min(top.score, 0.59),
                (*evidence, "semantic:weak or ambiguous"),
                diagnostics,
            )
        return GenrePrediction(top.genre, top.score, evidence, diagnostics)

    @staticmethod
    def _validate_candidates(candidates: tuple[GenreCandidate, ...]) -> None:
        if not candidates:
            raise ValueError("semantic model returned no candidates")
        if any(not isinstance(item, GenreCandidate) for item in candidates):
            raise TypeError("semantic model returned an invalid candidate")
        genres = [item.genre for item in candidates]
        if len(genres) != len(set(genres)) or any(genre not in SEMANTIC_GENRES for genre in genres):
            raise ValueError("semantic model returned invalid or duplicate genres")

    def _fallback(self, words: Sequence[Word] | str, reason: str) -> GenrePrediction:
        if self.fallback is None:
            return GenrePrediction(VideoGenre.UNKNOWN, 0.0, (reason,))
        prediction = self.fallback.classify(words)
        return replace(prediction, evidence=(*prediction.evidence, reason, "fallback:heuristic"))


class HybridTranscriptGenreClassifier:
    """Combine semantic understanding with deterministic heuristic evidence."""

    def __init__(
        self,
        semantic: TranscriptGenreClassifier,
        heuristic: TranscriptGenreClassifier | None = None,
        *,
        semantic_weight: float = 0.75,
    ) -> None:
        self.semantic = semantic
        self.heuristic = heuristic or HeuristicTranscriptGenreClassifier()
        self.semantic_weight = semantic_weight

    def classify(self, words: Sequence[Word] | str) -> GenrePrediction:
        heuristic = self.heuristic.classify(words)
        try:
            semantic = self.semantic.classify(words)
        except Exception as exc:
            return replace(
                heuristic,
                evidence=(*heuristic.evidence, f"semantic unavailable:{type(exc).__name__}", "fallback:heuristic"),
            )
        if semantic.genre is VideoGenre.UNKNOWN:
            return replace(
                heuristic,
                evidence=(*heuristic.evidence, *semantic.evidence, "fallback:heuristic"),
            )
        if heuristic.genre is VideoGenre.UNKNOWN:
            return replace(semantic, evidence=(*semantic.evidence, *heuristic.evidence))

        heuristic_weight = 1.0 - self.semantic_weight
        score = self.semantic_weight * semantic.confidence + heuristic_weight * heuristic.confidence
        same_genre = semantic.genre is heuristic.genre
        same_category = (
            genre_to_content_category(semantic.genre)
            is genre_to_content_category(heuristic.genre)
        )
        if same_genre:
            score += (1.0 - score) * 0.10
        elif not same_category:
            score = max(0.0, score - 0.15)
        evidence = (*semantic.evidence, *heuristic.evidence)
        if not same_genre:
            evidence = (*evidence, "hybrid:genre disagreement")
        return GenrePrediction(
            semantic.genre,
            min(1.0, max(0.0, score)),
            evidence,
            semantic.candidates,
        )


def build_transcript_classifier(
    mode: ContentClassifierMode | str,
    *,
    semantic_model: GenreSemanticModel | None = None,
) -> TranscriptGenreClassifier:
    mode = ContentClassifierMode(mode)
    heuristic = HeuristicTranscriptGenreClassifier()
    if mode is ContentClassifierMode.HEURISTIC:
        return heuristic
    model = semantic_model or TransformersEmbeddingGenreModel()
    semantic = SemanticTranscriptGenreClassifier(
        model,
        fallback=heuristic if mode is ContentClassifierMode.SEMANTIC else None,
    )
    if mode is ContentClassifierMode.SEMANTIC:
        return semantic
    return HybridTranscriptGenreClassifier(semantic, heuristic)
