"""Multi-axis content/style profile resolved from existing pipeline evidence.

The profile describes the video. It never selects fonts, colors, coordinates,
or renderer parameters; those decisions belong to the deterministic template
resolver that consumes this contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

from .content_classification import ContentClassification, VideoGenre
from .creative_profile import CreativeProfile, Mood, VisualCharacter, VisualDensity
from .models import Word
from .style_profiles import ContentCategory, MotionIntensity


PROFILE_SCHEMA_VERSION = 1


class ContentFormat(str, Enum):
    PODCAST_INTERVIEW = "podcast-interview"
    TALKING_HEAD = "talking-head"
    EDUCATIONAL_TUTORIAL = "educational-tutorial"
    PRODUCT_DEMO = "product-demo"
    STORY_VLOG = "story-vlog"
    HIGH_ENERGY_ENTERTAINMENT = "high-energy-entertainment"
    CINEMATIC_EMOTIONAL = "cinematic-emotional"
    UNKNOWN = "unknown"


class ProfileTone(str, Enum):
    CALM = "calm"
    SERIOUS = "serious"
    REFLECTIVE = "reflective"
    VULNERABLE = "vulnerable"
    PLAYFUL = "playful"
    TECHNICAL = "technical"
    DRAMATIC = "dramatic"
    CONFIDENT = "confident"


class Pace(str, Enum):
    SLOW = "slow"
    MEDIUM = "medium"
    FAST = "fast"
    UNKNOWN = "unknown"


class SpeakerMode(str, Enum):
    SOLO = "solo"
    ALTERNATING = "alternating"
    OVERLAP = "overlap"
    UNKNOWN = "unknown"


class EditEnergy(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class CameraMode(str, Enum):
    STATIC = "static"
    TALKING_HEAD = "talking-head"
    SCREEN = "screen"
    MIXED = "mixed"
    DYNAMIC = "dynamic"
    UNKNOWN = "unknown"


_GENRE_FORMATS = {
    VideoGenre.PODCAST: ContentFormat.PODCAST_INTERVIEW,
    VideoGenre.INTERVIEW: ContentFormat.PODCAST_INTERVIEW,
    VideoGenre.COMMENTARY: ContentFormat.TALKING_HEAD,
    VideoGenre.PERSONAL_STORY: ContentFormat.STORY_VLOG,
    VideoGenre.TALKING_HEAD_EXPLAINER: ContentFormat.TALKING_HEAD,
    VideoGenre.TUTORIAL: ContentFormat.EDUCATIONAL_TUTORIAL,
    VideoGenre.EDUCATIONAL_EXPLAINER: ContentFormat.EDUCATIONAL_TUTORIAL,
    VideoGenre.LECTURE: ContentFormat.EDUCATIONAL_TUTORIAL,
    VideoGenre.HOW_TO: ContentFormat.EDUCATIONAL_TUTORIAL,
    VideoGenre.PRODUCT_REVIEW: ContentFormat.PRODUCT_DEMO,
    VideoGenre.UNBOXING: ContentFormat.PRODUCT_DEMO,
    VideoGenre.TECH_DEMO: ContentFormat.PRODUCT_DEMO,
    VideoGenre.PRODUCT_SHOWCASE: ContentFormat.PRODUCT_DEMO,
    VideoGenre.COMPARISON: ContentFormat.PRODUCT_DEMO,
    VideoGenre.COMEDY: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.MEME: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.CHALLENGE: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.SOCIAL_SKIT: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.GAMEPLAY: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.GAMING_STREAM: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.SPORTS_HIGHLIGHT: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.SPORTS_COMMENTARY: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.FITNESS_ACTION: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    VideoGenre.CINEMATIC_MONTAGE: ContentFormat.CINEMATIC_EMOTIONAL,
    VideoGenre.SHORT_FILM: ContentFormat.CINEMATIC_EMOTIONAL,
    VideoGenre.TRAVEL_STORY: ContentFormat.STORY_VLOG,
    VideoGenre.DOCUMENTARY: ContentFormat.CINEMATIC_EMOTIONAL,
    VideoGenre.UNKNOWN: ContentFormat.UNKNOWN,
}

_CATEGORY_FORMATS = {
    ContentCategory.PODCAST_INTERVIEW: ContentFormat.PODCAST_INTERVIEW,
    ContentCategory.TALKING_HEAD: ContentFormat.TALKING_HEAD,
    ContentCategory.EDUCATIONAL_TUTORIAL: ContentFormat.EDUCATIONAL_TUTORIAL,
    ContentCategory.PRODUCT_TECH: ContentFormat.PRODUCT_DEMO,
    ContentCategory.SOCIAL_ENTERTAINMENT: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    ContentCategory.GAMING_STREAM: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    ContentCategory.SPORTS: ContentFormat.HIGH_ENERGY_ENTERTAINMENT,
    ContentCategory.CINEMATIC_STORY: ContentFormat.CINEMATIC_EMOTIONAL,
    ContentCategory.OTHER: ContentFormat.UNKNOWN,
}

_CAMERA_MODES = {
    ContentFormat.PODCAST_INTERVIEW: CameraMode.TALKING_HEAD,
    ContentFormat.TALKING_HEAD: CameraMode.TALKING_HEAD,
    ContentFormat.EDUCATIONAL_TUTORIAL: CameraMode.MIXED,
    ContentFormat.PRODUCT_DEMO: CameraMode.MIXED,
    ContentFormat.STORY_VLOG: CameraMode.DYNAMIC,
    ContentFormat.HIGH_ENERGY_ENTERTAINMENT: CameraMode.DYNAMIC,
    ContentFormat.CINEMATIC_EMOTIONAL: CameraMode.DYNAMIC,
    ContentFormat.UNKNOWN: CameraMode.UNKNOWN,
}

_MOOD_TONES = {
    Mood.REFLECTIVE: ProfileTone.REFLECTIVE,
    Mood.VULNERABLE: ProfileTone.VULNERABLE,
    Mood.CALM: ProfileTone.CALM,
    Mood.CONFIDENT: ProfileTone.CONFIDENT,
    Mood.PLAYFUL: ProfileTone.PLAYFUL,
    Mood.DRAMATIC: ProfileTone.DRAMATIC,
    Mood.TECHNICAL: ProfileTone.TECHNICAL,
    Mood.SERIOUS: ProfileTone.SERIOUS,
}


@dataclass(frozen=True)
class ContentStyleProfile:
    primary_format: ContentFormat
    category: ContentCategory
    tone: ProfileTone
    pace: Pace
    speaker_mode: SpeakerMode
    visual_density: VisualDensity
    visual_character: VisualCharacter
    edit_energy: EditEnergy
    camera_mode: CameraMode
    confidence: float
    evidence: tuple[str, ...] = ()
    degraded: bool = False
    schema_version: int = PROFILE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        enum_fields = {
            "primary_format": ContentFormat,
            "category": ContentCategory,
            "tone": ProfileTone,
            "pace": Pace,
            "speaker_mode": SpeakerMode,
            "visual_density": VisualDensity,
            "visual_character": VisualCharacter,
            "edit_energy": EditEnergy,
            "camera_mode": CameraMode,
        }
        for name, kind in enum_fields.items():
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"Invalid content profile {name}")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Content profile confidence must be finite and in [0,1]")
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError("Content profile schema_version must be a positive integer")


def _speech_pace(words: Sequence[Word]) -> tuple[Pace, str]:
    if len(words) < 2:
        return Pace.UNKNOWN, "pace:insufficient timed words"
    speech_span = words[-1].end - words[0].start
    if speech_span <= 0:
        return Pace.UNKNOWN, "pace:invalid speech span"
    words_per_minute = len(words) * 60.0 / speech_span
    # Initial English-oriented operating bands. They must be calibrated against
    # the production profile benchmark before being treated as universal.
    pace = Pace.SLOW if words_per_minute < 115 else Pace.FAST if words_per_minute > 165 else Pace.MEDIUM
    return pace, f"pace:wpm={words_per_minute:.1f}"


def _speaker_mode(speaker_count: int | None, overlapping_speech: bool | None) -> SpeakerMode:
    if overlapping_speech:
        return SpeakerMode.OVERLAP
    if speaker_count == 1:
        return SpeakerMode.SOLO
    if speaker_count is not None and speaker_count >= 2:
        return SpeakerMode.ALTERNATING
    return SpeakerMode.UNKNOWN


def _edit_energy(creative: CreativeProfile) -> EditEnergy:
    return {
        MotionIntensity.LOW: EditEnergy.LOW,
        MotionIntensity.MODERATE: EditEnergy.MEDIUM,
        MotionIntensity.HIGH: EditEnergy.HIGH,
    }[creative.energy]


class ContentStyleProfiler:
    """Resolve a bounded profile from fused classification and measured signals."""

    def profile(
        self,
        words: Sequence[Word],
        creative: CreativeProfile,
        *,
        classification: ContentClassification | None = None,
        speaker_count: int | None = None,
        overlapping_speech: bool | None = None,
    ) -> ContentStyleProfile:
        if classification is not None and classification.genre is not VideoGenre.UNKNOWN:
            primary_format = _GENRE_FORMATS[classification.genre]
            category = classification.category
            confidence = min(classification.confidence, creative.confidence)
            evidence = (*classification.evidence, f"format:{classification.genre.value}")
            degraded = False
        else:
            category = creative.category
            primary_format = _CATEGORY_FORMATS[category]
            confidence = creative.confidence if primary_format is not ContentFormat.UNKNOWN else 0.0
            evidence = (
                f"format:category-fallback:{category.value}",
                "format:no accepted fused genre",
            )
            degraded = primary_format is ContentFormat.UNKNOWN

        pace, pace_evidence = _speech_pace(words)
        speakers = _speaker_mode(speaker_count, overlapping_speech)
        if speakers is SpeakerMode.UNKNOWN and primary_format is ContentFormat.PODCAST_INTERVIEW:
            degraded = True
            speaker_evidence = "speaker:diarization unavailable"
        else:
            speaker_evidence = f"speaker:{speakers.value}"

        return ContentStyleProfile(
            primary_format=primary_format,
            category=category,
            tone=_MOOD_TONES[creative.mood],
            pace=pace,
            speaker_mode=speakers,
            visual_density=creative.visual_density,
            visual_character=creative.visual_character,
            edit_energy=_edit_energy(creative),
            camera_mode=_CAMERA_MODES[primary_format],
            confidence=confidence,
            evidence=(*evidence, pace_evidence, speaker_evidence),
            degraded=degraded,
        )
