"""Multi-axis content/style profile resolved from existing pipeline evidence.

The profile describes the video. It never selects fonts, colors, coordinates,
or renderer parameters; those decisions belong to the deterministic template
resolver that consumes this contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence, TYPE_CHECKING

from magic_hour_subtitles.core.contracts import ContentCategory, ContentFormat
from .content_classification import (
    MIN_CONTENT_CONFIDENCE,
    ContentClassification,
    VideoGenre,
    genre_to_content_category,
)
from magic_hour_subtitles.core.models import Word

if TYPE_CHECKING:
    from magic_hour_subtitles._3_creative.semantics.creative_profile import CreativeProfile, Mood, VisualCharacter, VisualDensity
    from magic_hour_subtitles._3_creative.style.content_style_policies import MotionIntensity


PROFILE_SCHEMA_VERSION = 2



class ProfileTone(str, Enum):
    CALM = "calm"
    SERIOUS = "serious"
    REFLECTIVE = "reflective"
    VULNERABLE = "vulnerable"
    PLAYFUL = "playful"
    TECHNICAL = "technical"
    DRAMATIC = "dramatic"
    CONFIDENT = "confident"
    MOTIVATIONAL = "motivational"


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


class PresentationFormat(str, Enum):
    INTERVIEW = "interview"
    TALKING_HEAD = "talking-head"
    DEMONSTRATION = "demonstration"
    SCREEN_RECORDING = "screen-recording"
    B_ROLL = "b-roll"
    ACTION = "action"
    SOCIAL_SCENE = "social-scene"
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

_FORMAT_CATEGORIES = {
    ContentFormat.PODCAST_INTERVIEW: ContentCategory.PODCAST_INTERVIEW,
    ContentFormat.TALKING_HEAD: ContentCategory.TALKING_HEAD,
    ContentFormat.EDUCATIONAL_TUTORIAL: ContentCategory.EDUCATIONAL_TUTORIAL,
    ContentFormat.PRODUCT_DEMO: ContentCategory.PRODUCT_TECH,
    ContentFormat.STORY_VLOG: ContentCategory.CINEMATIC_STORY,
    ContentFormat.HIGH_ENERGY_ENTERTAINMENT: ContentCategory.SOCIAL_ENTERTAINMENT,
    ContentFormat.CINEMATIC_EMOTIONAL: ContentCategory.CINEMATIC_STORY,
    ContentFormat.UNKNOWN: ContentCategory.OTHER,
}


def genre_to_content_format(genre: VideoGenre | str) -> ContentFormat:
    return _GENRE_FORMATS.get(VideoGenre(genre), ContentFormat.UNKNOWN)


def category_to_content_format(category: ContentCategory | str) -> ContentFormat:
    return _CATEGORY_FORMATS.get(ContentCategory(category), ContentFormat.UNKNOWN)


def format_to_content_category(format_: ContentFormat | str) -> ContentCategory:
    return _FORMAT_CATEGORIES.get(ContentFormat(format_), ContentCategory.OTHER)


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

_GENRE_PRESENTATIONS = {
    VideoGenre.PODCAST: PresentationFormat.INTERVIEW,
    VideoGenre.INTERVIEW: PresentationFormat.INTERVIEW,
    VideoGenre.COMMENTARY: PresentationFormat.TALKING_HEAD,
    VideoGenre.PERSONAL_STORY: PresentationFormat.TALKING_HEAD,
    VideoGenre.TALKING_HEAD_EXPLAINER: PresentationFormat.TALKING_HEAD,
    VideoGenre.TUTORIAL: PresentationFormat.DEMONSTRATION,
    VideoGenre.EDUCATIONAL_EXPLAINER: PresentationFormat.DEMONSTRATION,
    VideoGenre.LECTURE: PresentationFormat.TALKING_HEAD,
    VideoGenre.HOW_TO: PresentationFormat.DEMONSTRATION,
    VideoGenre.PRODUCT_REVIEW: PresentationFormat.DEMONSTRATION,
    VideoGenre.UNBOXING: PresentationFormat.DEMONSTRATION,
    VideoGenre.TECH_DEMO: PresentationFormat.SCREEN_RECORDING,
    VideoGenre.PRODUCT_SHOWCASE: PresentationFormat.DEMONSTRATION,
    VideoGenre.COMPARISON: PresentationFormat.DEMONSTRATION,
    VideoGenre.COMEDY: PresentationFormat.SOCIAL_SCENE,
    VideoGenre.MEME: PresentationFormat.SOCIAL_SCENE,
    VideoGenre.CHALLENGE: PresentationFormat.ACTION,
    VideoGenre.SOCIAL_SKIT: PresentationFormat.SOCIAL_SCENE,
    VideoGenre.GAMEPLAY: PresentationFormat.SCREEN_RECORDING,
    VideoGenre.GAMING_STREAM: PresentationFormat.SCREEN_RECORDING,
    VideoGenre.SPORTS_HIGHLIGHT: PresentationFormat.ACTION,
    VideoGenre.SPORTS_COMMENTARY: PresentationFormat.TALKING_HEAD,
    VideoGenre.FITNESS_ACTION: PresentationFormat.ACTION,
    VideoGenre.CINEMATIC_MONTAGE: PresentationFormat.B_ROLL,
    VideoGenre.SHORT_FILM: PresentationFormat.B_ROLL,
    VideoGenre.TRAVEL_STORY: PresentationFormat.B_ROLL,
    VideoGenre.DOCUMENTARY: PresentationFormat.B_ROLL,
    VideoGenre.UNKNOWN: PresentationFormat.UNKNOWN,
}

_PRESENTATION_CAMERAS = {
    PresentationFormat.INTERVIEW: CameraMode.TALKING_HEAD,
    PresentationFormat.TALKING_HEAD: CameraMode.TALKING_HEAD,
    PresentationFormat.DEMONSTRATION: CameraMode.MIXED,
    PresentationFormat.SCREEN_RECORDING: CameraMode.SCREEN,
    PresentationFormat.B_ROLL: CameraMode.DYNAMIC,
    PresentationFormat.ACTION: CameraMode.DYNAMIC,
    PresentationFormat.SOCIAL_SCENE: CameraMode.DYNAMIC,
    PresentationFormat.UNKNOWN: CameraMode.UNKNOWN,
}

_PRESENTATION_LAYOUT_CATEGORIES = {
    PresentationFormat.INTERVIEW: ContentCategory.PODCAST_INTERVIEW,
    PresentationFormat.TALKING_HEAD: ContentCategory.TALKING_HEAD,
    PresentationFormat.B_ROLL: ContentCategory.CINEMATIC_STORY,
    PresentationFormat.ACTION: ContentCategory.SPORTS,
    PresentationFormat.SOCIAL_SCENE: ContentCategory.SOCIAL_ENTERTAINMENT,
}

def _get_mood_tones() -> dict:
    from magic_hour_subtitles._3_creative.semantics.creative_profile import Mood
    return {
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
    presentation_format: PresentationFormat = PresentationFormat.UNKNOWN
    presentation_confidence: float = 0.0
    evidence: tuple[str, ...] = ()
    degraded: bool = False
    language: str = "en"
    secondary_formats: tuple[tuple[ContentFormat, float], ...] = ()
    tones: tuple[ProfileTone, ...] = ()
    schema_version: int = PROFILE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        from magic_hour_subtitles._3_creative.semantics.creative_profile import VisualCharacter, VisualDensity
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
            "presentation_format": PresentationFormat,
        }
        for name, kind in enum_fields.items():
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"Invalid content profile {name}")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Content profile confidence must be finite and in [0,1]")
        if (
            not math.isfinite(self.presentation_confidence)
            or not 0.0 <= self.presentation_confidence <= 1.0
        ):
            raise ValueError("Presentation confidence must be finite and in [0,1]")
        if not isinstance(self.language, str) or not self.language.strip():
            raise ValueError("Content profile language must be a non-empty string")
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError("Content profile schema_version must be a positive integer")
        if not self.tones:
            object.__setattr__(self, "tones", (self.tone,))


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
    from magic_hour_subtitles._3_creative.style.content_style_policies import MotionIntensity
    return {
        MotionIntensity.LOW: EditEnergy.LOW,
        MotionIntensity.MODERATE: EditEnergy.MEDIUM,
        MotionIntensity.HIGH: EditEnergy.HIGH,
    }[creative.energy]


_MOTIVATIONAL_SIGNALS = frozenset({
    "behavior", "belief", "brain", "change", "discipline", "goal", "goals",
    "habit", "habits", "improve", "motivation", "neural", "progress",
})

_TECHNICAL_TONE_SIGNALS = frozenset({
    "activation", "electrical", "mechanism", "network", "networks",
    "neural", "neuron", "neurons",
})

_CONFIDENT_TONE_SIGNALS = frozenset({
    "achieve", "ambition", "ambitious", "believe", "believer",
    "confidence", "confident", "win", "winning",
})


def _profile_tone(
    words: Sequence[Word],
    creative: CreativeProfile,
    classification: ContentClassification | None,
) -> ProfileTone:
    tokens = {token.lower().strip(".,!?;:\"'") for token in (word.text for word in words)}
    if len(tokens & _TECHNICAL_TONE_SIGNALS) >= 2:
        return ProfileTone.TECHNICAL
    if len(tokens & _MOTIVATIONAL_SIGNALS) >= 2:
        return ProfileTone.MOTIVATIONAL
    if len(tokens & _CONFIDENT_TONE_SIGNALS) >= 2:
        return ProfileTone.CONFIDENT
    transcript_genre = (
        classification.transcript_prediction.genre
        if classification is not None and classification.transcript_prediction is not None
        else VideoGenre.UNKNOWN
    )
    if transcript_genre in {VideoGenre.HOW_TO, VideoGenre.TUTORIAL}:
        return ProfileTone.CONFIDENT
    return _get_mood_tones()[creative.mood]


def genre_to_presentation_format(genre: VideoGenre | str) -> PresentationFormat:
    return _GENRE_PRESENTATIONS[VideoGenre(genre)]


def resolve_layout_category(profile: ContentStyleProfile) -> ContentCategory:
    """Resolve placement behavior from presentation, preserving domain context.

    Demonstrations and screen recordings need their semantic category to choose
    the object/HUD avoidance policy. Other visually distinctive presentations
    map directly to a layout policy family.
    """
    return _PRESENTATION_LAYOUT_CATEGORIES.get(
        profile.presentation_format,
        profile.category,
    )


def is_podcast_profile(profile: ContentStyleProfile) -> bool:
    """Require compatible semantic and visual evidence for podcast treatment.

    Visual interview evidence may recover an otherwise unknown transcript, but
    it cannot turn an educational lesson or personal story into a podcast.
    """
    if profile.primary_format is ContentFormat.PODCAST_INTERVIEW:
        return profile.presentation_format in {
            PresentationFormat.INTERVIEW,
            PresentationFormat.TALKING_HEAD,
            PresentationFormat.UNKNOWN,
        }
    return (
        profile.primary_format is ContentFormat.UNKNOWN
        and profile.presentation_format is PresentationFormat.INTERVIEW
    )


def resolve_podcast_category(profile: ContentStyleProfile) -> ContentCategory | None:
    """Return the delivery category only when podcast treatment is justified."""
    if not is_podcast_profile(profile):
        return None
    return ContentCategory.PODCAST_INTERVIEW


def _resolve_presentation(
    classification: ContentClassification | None,
) -> tuple[PresentationFormat, float, str]:
    prediction = classification.visual_prediction if classification is not None else None
    if prediction is None:
        return PresentationFormat.UNKNOWN, 0.0, "presentation:no visual evidence"
    if prediction.genre is VideoGenre.UNKNOWN or prediction.confidence < MIN_CONTENT_CONFIDENCE:
        return (
            PresentationFormat.UNKNOWN,
            prediction.confidence,
            f"presentation:abstain:{prediction.confidence:.2f}",
        )
    presentation = genre_to_presentation_format(prediction.genre)
    return presentation, prediction.confidence, f"presentation:visual:{presentation.value}"


class ContentStyleProfiler:
    """Resolve a bounded profile from fused classification and measured signals."""

    def profile(
        self,
        words: Sequence[Word],
        creative: CreativeProfile,
        *,
        classification: ContentClassification | None = None,
        manual_format: ContentFormat | str | None = None,
        speaker_count: int | None = None,
        overlapping_speech: bool | None = None,
        language: str = "en",
    ) -> ContentStyleProfile:
        secondary_formats: tuple[tuple[ContentFormat, float], ...] = ()
        presentation, presentation_confidence, presentation_evidence = (
            _resolve_presentation(classification)
        )
        if manual_format is not None:
            primary_format = ContentFormat(manual_format)
            category = format_to_content_category(primary_format)
            confidence = 1.0
            evidence = (f"format:manual:{primary_format.value}",)
            degraded = False
        elif (
            classification is not None
            and classification.transcript_prediction is not None
            and classification.transcript_prediction.genre is not VideoGenre.UNKNOWN
            and classification.transcript_prediction.confidence >= MIN_CONTENT_CONFIDENCE
        ):
            transcript = classification.transcript_prediction
            primary_format = _GENRE_FORMATS[transcript.genre]
            category = genre_to_content_category(transcript.genre)
            confidence = min(transcript.confidence, creative.confidence)
            evidence = (*classification.evidence, f"format:transcript:{transcript.genre.value}")
            degraded = False
            fused_format = _GENRE_FORMATS[classification.genre]
            if fused_format is not primary_format and fused_format is not ContentFormat.UNKNOWN:
                secondary_formats = ((fused_format, classification.confidence),)
        elif classification is not None and classification.genre is not VideoGenre.UNKNOWN:
            candidate_format = _GENRE_FORMATS[classification.genre]
            confidence = min(classification.confidence, creative.confidence)
            if classification.confidence < MIN_CONTENT_CONFIDENCE:
                primary_format = ContentFormat.UNKNOWN
                category = classification.category
                confidence = classification.confidence
                evidence = (
                    *classification.evidence,
                    f"format:abstain:low_confidence:{classification.confidence:.2f}",
                )
                degraded = True
                secondary_formats = ((candidate_format, classification.confidence),)
            else:
                primary_format = candidate_format
                category = classification.category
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

        tone = _profile_tone(words, creative, classification)
        camera_mode = _PRESENTATION_CAMERAS[presentation]
        if camera_mode is CameraMode.UNKNOWN:
            camera_mode = _CAMERA_MODES[primary_format]

        return ContentStyleProfile(
            primary_format=primary_format,
            category=category,
            tone=tone,
            pace=pace,
            speaker_mode=speakers,
            visual_density=creative.visual_density,
            visual_character=creative.visual_character,
            edit_energy=_edit_energy(creative),
            camera_mode=camera_mode,
            confidence=confidence,
            presentation_format=presentation,
            presentation_confidence=presentation_confidence,
            evidence=(
                *evidence, presentation_evidence, pace_evidence, speaker_evidence,
            ),
            degraded=degraded,
            language=language,
            secondary_formats=secondary_formats,
            tones=(tone,),
        )


def __getattr__(name: str):
    if name in {"CreativeProfile", "Mood", "VisualCharacter", "VisualDensity"}:
        from magic_hour_subtitles._3_creative.semantics import creative_profile
        return getattr(creative_profile, name)
    if name == "MotionIntensity":
        from magic_hour_subtitles._3_creative.style import content_style_policies
        return getattr(content_style_policies, name)
    if name == "_MOOD_TONES":
        return _get_mood_tones()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
