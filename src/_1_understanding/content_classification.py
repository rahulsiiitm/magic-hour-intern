"""Provider-independent video genre classification contracts and baseline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Sequence

from src.core.models import Word
from src._3_creative.style.style_profiles import ContentCategory


MIN_CONTENT_CONFIDENCE = 0.60
CROSS_CATEGORY_DISAGREEMENT_PENALTY = 0.03


class VideoGenre(str, Enum):
    PODCAST = "podcast"
    INTERVIEW = "interview"
    COMMENTARY = "commentary"
    PERSONAL_STORY = "personal-story"
    TALKING_HEAD_EXPLAINER = "talking-head-explainer"
    TUTORIAL = "tutorial"
    EDUCATIONAL_EXPLAINER = "educational-explainer"
    LECTURE = "lecture"
    HOW_TO = "how-to"
    PRODUCT_REVIEW = "product-review"
    UNBOXING = "unboxing"
    TECH_DEMO = "tech-demo"
    PRODUCT_SHOWCASE = "product-showcase"
    COMPARISON = "comparison"
    COMEDY = "comedy"
    MEME = "meme"
    CHALLENGE = "challenge"
    SOCIAL_SKIT = "social-skit"
    GAMEPLAY = "gameplay"
    GAMING_STREAM = "gaming-stream"
    SPORTS_HIGHLIGHT = "sports-highlight"
    SPORTS_COMMENTARY = "sports-commentary"
    FITNESS_ACTION = "fitness-action"
    CINEMATIC_MONTAGE = "cinematic-montage"
    SHORT_FILM = "short-film"
    TRAVEL_STORY = "travel-story"
    DOCUMENTARY = "documentary"
    UNKNOWN = "unknown"


class ContentClassifierMode(str, Enum):
    HEURISTIC = "heuristic"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


_GENRE_CATEGORIES = {
    VideoGenre.PODCAST: ContentCategory.PODCAST_INTERVIEW,
    VideoGenre.INTERVIEW: ContentCategory.PODCAST_INTERVIEW,
    VideoGenre.COMMENTARY: ContentCategory.TALKING_HEAD,
    VideoGenre.PERSONAL_STORY: ContentCategory.TALKING_HEAD,
    VideoGenre.TALKING_HEAD_EXPLAINER: ContentCategory.TALKING_HEAD,
    VideoGenre.TUTORIAL: ContentCategory.EDUCATIONAL_TUTORIAL,
    VideoGenre.EDUCATIONAL_EXPLAINER: ContentCategory.EDUCATIONAL_TUTORIAL,
    VideoGenre.LECTURE: ContentCategory.EDUCATIONAL_TUTORIAL,
    VideoGenre.HOW_TO: ContentCategory.EDUCATIONAL_TUTORIAL,
    VideoGenre.PRODUCT_REVIEW: ContentCategory.PRODUCT_TECH,
    VideoGenre.UNBOXING: ContentCategory.PRODUCT_TECH,
    VideoGenre.TECH_DEMO: ContentCategory.PRODUCT_TECH,
    VideoGenre.PRODUCT_SHOWCASE: ContentCategory.PRODUCT_TECH,
    VideoGenre.COMPARISON: ContentCategory.PRODUCT_TECH,
    VideoGenre.COMEDY: ContentCategory.SOCIAL_ENTERTAINMENT,
    VideoGenre.MEME: ContentCategory.SOCIAL_ENTERTAINMENT,
    VideoGenre.CHALLENGE: ContentCategory.SOCIAL_ENTERTAINMENT,
    VideoGenre.SOCIAL_SKIT: ContentCategory.SOCIAL_ENTERTAINMENT,
    VideoGenre.GAMEPLAY: ContentCategory.GAMING_STREAM,
    VideoGenre.GAMING_STREAM: ContentCategory.GAMING_STREAM,
    VideoGenre.SPORTS_HIGHLIGHT: ContentCategory.SPORTS,
    VideoGenre.SPORTS_COMMENTARY: ContentCategory.SPORTS,
    VideoGenre.FITNESS_ACTION: ContentCategory.SPORTS,
    VideoGenre.CINEMATIC_MONTAGE: ContentCategory.CINEMATIC_STORY,
    VideoGenre.SHORT_FILM: ContentCategory.CINEMATIC_STORY,
    VideoGenre.TRAVEL_STORY: ContentCategory.CINEMATIC_STORY,
    VideoGenre.DOCUMENTARY: ContentCategory.CINEMATIC_STORY,
    VideoGenre.UNKNOWN: ContentCategory.OTHER,
}


def genre_to_content_category(genre: VideoGenre | str) -> ContentCategory:
    """Map a semantic video genre to the styling engine's broad category."""
    return _GENRE_CATEGORIES[VideoGenre(genre)]


def _validate_confidence(value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class GenreCandidate:
    genre: VideoGenre
    score: float

    def __post_init__(self) -> None:
        _validate_confidence(self.score)


@dataclass(frozen=True)
class GenrePrediction:
    """Classifier output whose confidence is an uncalibrated ranking score."""

    genre: VideoGenre
    confidence: float
    evidence: tuple[str, ...] = ()
    candidates: tuple[GenreCandidate, ...] = ()

    def __post_init__(self) -> None:
        _validate_confidence(self.confidence)


@dataclass(frozen=True)
class ContentClassification:
    genre: VideoGenre
    category: ContentCategory
    confidence: float
    evidence: tuple[str, ...] = ()
    transcript_prediction: GenrePrediction | None = None
    visual_prediction: GenrePrediction | None = None

    def __post_init__(self) -> None:
        _validate_confidence(self.confidence)

    @property
    def format(self):
        from .content_profile import genre_to_content_format
        return genre_to_content_format(self.genre)


@dataclass(frozen=True)
class RepresentativeFrame:
    """A sampled frame supplied by a future decoder/provider adapter."""

    timestamp: float
    image: object | None = None


class TranscriptGenreClassifier(Protocol):
    def classify(self, words: Sequence[Word] | str) -> GenrePrediction: ...


class VisualGenreClassifier(Protocol):
    def classify(self, frames: Sequence[RepresentativeFrame]) -> GenrePrediction: ...


def sample_frame_timestamps(duration: float, max_frames: int = 5) -> tuple[float, ...]:
    """Return evenly distributed valid timestamps without decoding the video."""
    if duration <= 0 or max_frames <= 0:
        return ()
    count = min(max_frames, max(1, int(duration) + 1))
    if count == 1:
        return (0.0,)
    # Avoid the exact final boundary because many decoders treat it as EOF.
    last = max(0.0, duration - min(0.001, duration / 1000.0))
    return tuple(round(last * index / (count - 1), 6) for index in range(count))


class NoOpVisualGenreClassifier:
    """Safe default until a visual model/provider is explicitly configured."""

    def classify(self, frames: Sequence[RepresentativeFrame]) -> GenrePrediction:
        return GenrePrediction(VideoGenre.UNKNOWN, 0.0, ("visual classifier unavailable",))


class HeuristicTranscriptGenreClassifier:
    """Small deterministic lexical baseline using the existing transcript."""

    _SIGNALS = {
        "product": (
            "gpu", "cpu", "laptop", "phone", "display", "oled", "processor",
            "battery", "camera", "performance", "review", "spec", "ram", "ssd",
            "rtx", "asus", "unboxing",
        ),
        "tutorial": (
            "tutorial", "step", "first", "next", "example", "explain",
            "install", "dependencies", "create", "learn",
        ),
        "conversation": (
            "guest", "host", "interview", "podcast", "welcome", "tell us",
            "tell me", "what do you think",
        ),
        "gaming": (
            "game", "match", "level", "boss", "player", "fps", "ranked",
            "stream", "round", "gaming",
        ),
        "educational": (
            "brain", "neural", "psychology", "discipline", "habit",
            "behavior", "belief", "mechanism", "theory", "research",
            "science", "reason",
        ),
        "story": (
            "my father", "my mother", "my mum", "i remember",
            "my childhood", "when i was", "years ago", "passed away",
            "my family",
        ),
    }

    def classify(self, words: Sequence[Word] | str) -> GenrePrediction:
        if isinstance(words, str):
            text = words
        else:
            text = " ".join(word.text for word in words)
        normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
        if not normalized:
            return GenrePrediction(VideoGenre.UNKNOWN, 0.0, ("empty transcript",))

        padded = f" {normalized} "
        scores = {
            group: sum(1 for signal in signals if f" {signal} " in padded)
            for group, signals in self._SIGNALS.items()
        }
        if " how to " in padded or " today we ll learn " in padded:
            scores["tutorial"] += 2
        if " product review " in padded:
            scores["product"] += 2

        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        winner, top_score = ordered[0]
        runner_up = ordered[1][1]
        if top_score < 2:
            return GenrePrediction(
                VideoGenre.UNKNOWN,
                min(0.49, 0.18 * top_score),
                ("insufficient transcript signals",),
            )

        genre = self._select_genre(winner, padded)
        confidence = min(0.95, 0.45 + 0.09 * top_score + 0.03 * (top_score - runner_up))
        evidence = tuple(
            f"transcript:{signal}"
            for signal in self._SIGNALS[winner]
            if f" {signal} " in padded
        )
        if winner == "tutorial" and " how to " in padded:
            evidence = ("transcript:how to", *evidence)
        return GenrePrediction(genre, confidence, evidence)

    @staticmethod
    def _select_genre(group: str, text: str) -> VideoGenre:
        if group == "product":
            if " unboxing " in text:
                return VideoGenre.UNBOXING
            if " review " in text:
                return VideoGenre.PRODUCT_REVIEW
            if " comparison " in text or " versus " in text:
                return VideoGenre.COMPARISON
            return VideoGenre.TECH_DEMO
        if group == "tutorial":
            return VideoGenre.HOW_TO if " how to " in text else VideoGenre.TUTORIAL
        if group == "conversation":
            return VideoGenre.PODCAST if " podcast " in text else VideoGenre.INTERVIEW
        if group == "educational":
            return VideoGenre.EDUCATIONAL_EXPLAINER
        if group == "story":
            return VideoGenre.PERSONAL_STORY
        return VideoGenre.GAMING_STREAM if " stream " in text else VideoGenre.GAMEPLAY


class GenreFusion:
    """Combine provider-independent predictions with conservative fallback."""

    def __init__(
        self,
        *,
        transcript_weight: float = 0.60,
        visual_weight: float = 0.30,
        min_confidence: float = MIN_CONTENT_CONFIDENCE,
    ) -> None:
        if transcript_weight < 0 or visual_weight < 0:
            raise ValueError("fusion weights must be non-negative")
        _validate_confidence(min_confidence)
        self.transcript_weight = transcript_weight
        self.visual_weight = visual_weight
        self.min_confidence = min_confidence

    def fuse(
        self,
        transcript: GenrePrediction | None,
        visual: GenrePrediction | None,
    ) -> ContentClassification:
        inputs = tuple(
            (prediction, weight)
            for prediction, weight in (
                (transcript, self.transcript_weight),
                (visual, self.visual_weight),
            )
            if prediction is not None
            and prediction.genre is not VideoGenre.UNKNOWN
            and prediction.confidence > 0
            and weight > 0
        )
        evidence = tuple(
            item
            for prediction in (transcript, visual)
            if prediction is not None
            for item in prediction.evidence
        )
        if not inputs:
            return ContentClassification(
                VideoGenre.UNKNOWN, ContentCategory.OTHER, 0.0, evidence,
                transcript, visual,
            )

        categories = {
            genre_to_content_category(prediction.genre)
            for prediction, _ in inputs
        }
        if len(categories) > 1:
            winner, _ = max(
                inputs,
                key=lambda item: item[0].confidence,
            )
            confidence = max(
                0.0,
                winner.confidence - CROSS_CATEGORY_DISAGREEMENT_PENALTY,
            )
            evidence = (*evidence, "fusion:signals disagree")
            if confidence < self.min_confidence:
                return ContentClassification(
                    VideoGenre.UNKNOWN,
                    ContentCategory.OTHER,
                    confidence,
                    (*evidence, "fusion:below confidence threshold"),
                    transcript,
                    visual,
                )
            return ContentClassification(
                winner.genre,
                genre_to_content_category(winner.genre),
                confidence,
                evidence,
                transcript,
                visual,
            )

        total_weight = sum(weight for _, weight in inputs)
        scores: dict[VideoGenre, float] = {}
        for prediction, weight in inputs:
            scores[prediction.genre] = scores.get(prediction.genre, 0.0) + (
                weight * prediction.confidence
            )
        genre, raw_score = max(scores.items(), key=lambda item: (item[1], item[0].value))
        confidence = raw_score / total_weight
        if len(categories) == 1 and len(inputs) > 1:
            confidence = sum(weight * prediction.confidence for prediction, weight in inputs) / total_weight
            confidence += (1.0 - confidence) * 0.15
            evidence = (*evidence, "fusion:same category support")
        confidence = min(1.0, max(0.0, confidence))
        if confidence < self.min_confidence:
            return ContentClassification(
                VideoGenre.UNKNOWN,
                ContentCategory.OTHER,
                confidence,
                (*evidence, "fusion:below confidence threshold"),
                transcript,
                visual,
            )
        return ContentClassification(
            genre,
            genre_to_content_category(genre),
            confidence,
            evidence,
            transcript,
            visual,
        )
