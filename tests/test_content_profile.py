"""Multi-axis content/style profile contracts and deterministic resolution."""

from dataclasses import replace

import pytest

from magic_hour_subtitles.content_classification import (
    ContentClassification,
    VideoGenre,
    genre_to_content_category,
)
from magic_hour_subtitles.content_profile import (
    CameraMode,
    ContentFormat,
    ContentStyleProfile,
    ContentStyleProfiler,
    EditEnergy,
    Pace,
    ProfileTone,
    SpeakerMode,
)
from magic_hour_subtitles.creative_profile import (
    CreativeProfile,
    Mood,
    VisualCharacter,
    VisualDensity,
)
from magic_hour_subtitles.models import Word
from magic_hour_subtitles.style_profiles import ContentCategory, MotionIntensity


def timed_words(count, duration):
    step = duration / count
    return [Word(f"w{i}", i * step, (i + 1) * step) for i in range(count)]


@pytest.mark.parametrize("genre,expected", [
    (VideoGenre.PODCAST, ContentFormat.PODCAST_INTERVIEW),
    (VideoGenre.PERSONAL_STORY, ContentFormat.STORY_VLOG),
    (VideoGenre.HOW_TO, ContentFormat.EDUCATIONAL_TUTORIAL),
    (VideoGenre.PRODUCT_REVIEW, ContentFormat.PRODUCT_DEMO),
    (VideoGenre.GAMEPLAY, ContentFormat.HIGH_ENERGY_ENTERTAINMENT),
    (VideoGenre.SHORT_FILM, ContentFormat.CINEMATIC_EMOTIONAL),
])
def test_profile_resolves_format_without_selecting_visual_parameters(genre, expected):
    category = genre_to_content_category(genre)
    classification = ContentClassification(genre, category, .88, ("fixture",))
    creative = CreativeProfile(category, mood=Mood.CALM, confidence=.80)

    profile = ContentStyleProfiler().profile(
        timed_words(30, 12), creative, classification=classification
    )

    assert profile.primary_format is expected
    assert profile.category is category
    assert profile.confidence == .80
    assert profile.pace is Pace.MEDIUM
    assert profile.schema_version == 1


@pytest.mark.parametrize("count,duration,expected", [
    (20, 20, Pace.SLOW),
    (30, 12, Pace.MEDIUM),
    (40, 10, Pace.FAST),
])
def test_profile_measures_pace_from_timed_speech(count, duration, expected):
    creative = CreativeProfile(ContentCategory.TALKING_HEAD, confidence=.90)
    profile = ContentStyleProfiler().profile(timed_words(count, duration), creative)
    assert profile.pace is expected
    assert any(item.startswith("pace:wpm=") for item in profile.evidence)


def test_profile_keeps_unknown_evidence_explicit():
    creative = CreativeProfile(ContentCategory.OTHER)
    profile = ContentStyleProfiler().profile([], creative)
    assert profile.primary_format is ContentFormat.UNKNOWN
    assert profile.pace is Pace.UNKNOWN
    assert profile.speaker_mode is SpeakerMode.UNKNOWN
    assert profile.camera_mode is CameraMode.UNKNOWN
    assert profile.confidence == 0
    assert profile.degraded is True


def test_podcast_without_diarization_is_marked_degraded():
    creative = CreativeProfile(
        ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        energy=MotionIntensity.LOW,
        visual_density=VisualDensity.LOW,
        visual_character=VisualCharacter.SOFT,
        confidence=.85,
    )
    profile = ContentStyleProfiler().profile(timed_words(20, 10), creative)
    assert profile.primary_format is ContentFormat.PODCAST_INTERVIEW
    assert profile.tone is ProfileTone.REFLECTIVE
    assert profile.edit_energy is EditEnergy.LOW
    assert profile.camera_mode is CameraMode.TALKING_HEAD
    assert profile.speaker_mode is SpeakerMode.UNKNOWN
    assert profile.degraded is True
    assert "speaker:diarization unavailable" in profile.evidence


def test_speaker_evidence_is_bounded_and_overlapping_wins():
    creative = CreativeProfile(ContentCategory.PODCAST_INTERVIEW, confidence=.85)
    profiler = ContentStyleProfiler()
    assert profiler.profile(
        timed_words(20, 10), creative, speaker_count=1
    ).speaker_mode is SpeakerMode.SOLO
    assert profiler.profile(
        timed_words(20, 10), creative, speaker_count=2
    ).speaker_mode is SpeakerMode.ALTERNATING
    assert profiler.profile(
        timed_words(20, 10), creative, speaker_count=2, overlapping_speech=True
    ).speaker_mode is SpeakerMode.OVERLAP


def test_profile_contract_rejects_invalid_types_and_confidence():
    valid = ContentStyleProfile(
        ContentFormat.TALKING_HEAD,
        ContentCategory.TALKING_HEAD,
        ProfileTone.CALM,
        Pace.MEDIUM,
        SpeakerMode.SOLO,
        VisualDensity.MEDIUM,
        VisualCharacter.NEUTRAL,
        EditEnergy.LOW,
        CameraMode.TALKING_HEAD,
        .8,
    )
    with pytest.raises(ValueError):
        replace(valid, pace="medium")
    with pytest.raises(ValueError):
        replace(valid, confidence=float("nan"))
    with pytest.raises(ValueError):
        replace(valid, schema_version=0)
    with pytest.raises(ValueError):
        replace(valid, language="")


def test_profile_abstains_when_classification_confidence_is_low():
    creative = CreativeProfile(ContentCategory.TALKING_HEAD, confidence=.85)
    classification = ContentClassification(VideoGenre.TUTORIAL, ContentCategory.EDUCATIONAL_TUTORIAL, .45)
    profile = ContentStyleProfiler().profile(
        timed_words(20, 10),
        creative,
        classification=classification,
    )
    assert profile.primary_format is ContentFormat.UNKNOWN
    assert profile.degraded is True
    assert profile.confidence == .45
    assert any("format:abstain:low_confidence:" in e for e in profile.evidence)
    assert profile.secondary_formats == ((ContentFormat.EDUCATIONAL_TUTORIAL, .45),)


def test_profile_accepts_manual_format_override():
    creative = CreativeProfile(ContentCategory.OTHER, confidence=.70)
    profile = ContentStyleProfiler().profile(
        timed_words(20, 10),
        creative,
        manual_format=ContentFormat.PRODUCT_DEMO,
        language="es",
    )
    assert profile.primary_format is ContentFormat.PRODUCT_DEMO
    assert profile.category is ContentCategory.PRODUCT_TECH
    assert profile.confidence == 1.0
    assert profile.degraded is False
    assert profile.language == "es"
    assert "format:manual:product-demo" in profile.evidence
