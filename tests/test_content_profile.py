"""Multi-axis content/style profile contracts and deterministic resolution."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from magic_hour_subtitles._1_understanding.content_classification import (
    ContentClassification,
    GenrePrediction,
    VideoGenre,
    genre_to_content_category,
)
from magic_hour_subtitles._1_understanding.content_profile import (
    CameraMode,
    ContentStyleProfile,
    ContentStyleProfiler,
    EditEnergy,
    Pace,
    PresentationFormat,
    ProfileTone,
    SpeakerMode,
    is_podcast_profile,
    resolve_layout_category,
)
from magic_hour_subtitles.core.contracts import ContentFormat
from magic_hour_subtitles._3_creative.semantics.creative_profile import (
    CreativeProfile,
    Mood,
    VisualCharacter,
    VisualDensity,
)
from magic_hour_subtitles.core.models import Word
from magic_hour_subtitles._3_creative.style.content_style_policies import MotionIntensity
from magic_hour_subtitles.core.contracts import ContentCategory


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
    assert profile.schema_version == 2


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
        replace(valid, presentation_format="interview")
    with pytest.raises(ValueError):
        replace(valid, presentation_confidence=float("nan"))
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


def test_profile_resolves_semantic_format_and_visual_presentation_independently():
    transcript = GenrePrediction(VideoGenre.EDUCATIONAL_EXPLAINER, .81)
    visual = GenrePrediction(VideoGenre.SHORT_FILM, .72)
    classification = ContentClassification(
        VideoGenre.SHORT_FILM,
        ContentCategory.CINEMATIC_STORY,
        .69,
        ("fusion:fixture",),
        transcript,
        visual,
    )
    creative = CreativeProfile(
        ContentCategory.CINEMATIC_STORY,
        mood=Mood.DRAMATIC,
        confidence=.72,
    )

    profile = ContentStyleProfiler().profile(
        [
            Word("brain", 0, .3), Word("discipline", .3, .6),
            Word("habit", .6, .9), Word("change", .9, 1.2),
        ],
        creative,
        classification=classification,
    )

    assert profile.primary_format is ContentFormat.EDUCATIONAL_TUTORIAL
    assert profile.category is ContentCategory.EDUCATIONAL_TUTORIAL
    assert profile.presentation_format is PresentationFormat.B_ROLL
    assert profile.presentation_confidence == .72
    assert profile.camera_mode is CameraMode.DYNAMIC
    assert profile.tone is ProfileTone.MOTIVATIONAL
    assert profile.secondary_formats == ((ContentFormat.CINEMATIC_EMOTIONAL, .69),)
    assert "format:transcript:educational-explainer" in profile.evidence
    assert "presentation:visual:b-roll" in profile.evidence


def test_profile_keeps_podcast_presentation_for_personal_story_content():
    transcript = GenrePrediction(VideoGenre.PERSONAL_STORY, .78)
    visual = GenrePrediction(VideoGenre.PODCAST, .74)
    classification = ContentClassification(
        VideoGenre.PODCAST,
        ContentCategory.PODCAST_INTERVIEW,
        .71,
        (),
        transcript,
        visual,
    )
    creative = CreativeProfile(ContentCategory.PODCAST_INTERVIEW, confidence=.72)

    profile = ContentStyleProfiler().profile(
        timed_words(20, 10), creative, classification=classification,
    )

    assert profile.primary_format is ContentFormat.STORY_VLOG
    assert profile.presentation_format is PresentationFormat.INTERVIEW
    assert profile.camera_mode is CameraMode.TALKING_HEAD


def test_interview_presentation_drives_layout_without_forcing_podcast_style():
    transcript = GenrePrediction(VideoGenre.EDUCATIONAL_EXPLAINER, .82)
    visual = GenrePrediction(VideoGenre.PODCAST, .76)
    classification = ContentClassification(
        VideoGenre.EDUCATIONAL_EXPLAINER,
        ContentCategory.EDUCATIONAL_TUTORIAL,
        .79,
        (),
        transcript,
        visual,
    )
    creative = CreativeProfile(ContentCategory.EDUCATIONAL_TUTORIAL, confidence=.80)

    profile = ContentStyleProfiler().profile(
        timed_words(20, 10), creative, classification=classification,
    )

    assert resolve_layout_category(profile) is ContentCategory.PODCAST_INTERVIEW
    assert is_podcast_profile(profile) is False


def test_podcast_treatment_accepts_compatible_semantic_and_visual_evidence():
    transcript = GenrePrediction(VideoGenre.PODCAST, .82)
    visual = GenrePrediction(VideoGenre.INTERVIEW, .76)
    classification = ContentClassification(
        VideoGenre.PODCAST,
        ContentCategory.PODCAST_INTERVIEW,
        .79,
        (),
        transcript,
        visual,
    )
    creative = CreativeProfile(ContentCategory.PODCAST_INTERVIEW, confidence=.80)

    profile = ContentStyleProfiler().profile(
        timed_words(20, 10), creative, classification=classification,
    )

    assert is_podcast_profile(profile) is True


def test_tone_distinguishes_technical_explanation_from_motivation():
    transcript = GenrePrediction(VideoGenre.EDUCATIONAL_EXPLAINER, .86)
    classification = ContentClassification(
        VideoGenre.EDUCATIONAL_EXPLAINER,
        ContentCategory.EDUCATIONAL_TUTORIAL,
        .86,
        (),
        transcript,
        None,
    )
    creative = CreativeProfile(ContentCategory.EDUCATIONAL_TUTORIAL, confidence=.80)
    words = [
        Word("neural", 0, .2), Word("networks", .2, .4),
        Word("electrical", .4, .6), Word("activation", .6, .8),
        Word("habit", .8, 1.0), Word("behavior", 1.0, 1.2),
    ]

    profile = ContentStyleProfiler().profile(words, creative, classification=classification)

    assert profile.tone is ProfileTone.TECHNICAL


def test_how_to_defaults_to_confident_delivery_without_stronger_tone_evidence():
    transcript = GenrePrediction(VideoGenre.HOW_TO, .80)
    classification = ContentClassification(
        VideoGenre.HOW_TO,
        ContentCategory.EDUCATIONAL_TUTORIAL,
        .80,
        (),
        transcript,
        None,
    )
    creative = CreativeProfile(ContentCategory.EDUCATIONAL_TUTORIAL, confidence=.80)

    profile = ContentStyleProfiler().profile(
        timed_words(20, 10), creative, classification=classification,
    )

    assert profile.tone is ProfileTone.CONFIDENT


def test_production_profile_development_manifest_has_valid_axis_labels():
    path = Path(__file__).parents[1] / "benchmarks/manifests/production/profiles.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    samples = manifest["samples"]

    assert manifest["split"] == "development"
    assert len(samples) == 8
    assert len({sample["id"] for sample in samples}) == len(samples)
    for sample in samples:
        assert sample["video"].startswith("../../../assets/")
        ContentFormat(sample["expected_primary_format"])
        ContentCategory(sample["expected_category"])
        PresentationFormat(sample["expected_presentation_format"])
        VisualCharacter(sample["expected_visual_character"])
        ProfileTone(sample["expected_tone"])
        SpeakerMode(sample["expected_speaker_mode"])
        assert sample["label_confidence"] in {"clear", "moderate", "ambiguous"}
