"""Immutable reference-only evidence envelope for Layer 3."""

from __future__ import annotations

from dataclasses import dataclass

from src._1_understanding.analysis_bundle import AnalysisBundle
from src._1_understanding.content_classification import ContentClassification
from src._1_understanding.content_profile import ContentStyleProfile
from src._2_speech.canonical_speech import CanonicalSpeechPlan
from src.core.models import VideoInfo


CREATIVE_CONTEXT_SCHEMA_VERSION = "creative-context.v1"


@dataclass(frozen=True)
class CreativeContext:
    """Existing factual and interpretive inputs referenced without projection."""

    schema_version: str
    video_info: VideoInfo
    speech: CanonicalSpeechPlan
    analysis: AnalysisBundle | None
    classification: ContentClassification | None
    content_profile: ContentStyleProfile | None
