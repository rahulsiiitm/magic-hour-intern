"""Aggregate video-wide chromatic evidence (Layer 1 Understanding).

Produces a deterministic, video-level summary of chromatic character from
sampled frame analyses, avoiding single-frame or edge-frame bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from magic_hour_subtitles.core.models import FrameAnalysis, FrameChromaticEvidence


@dataclass(frozen=True)
class VideoChromaticProfile:
    """Robust, aggregated chromatic identity of a video."""

    lightness_character: str  # "dark" | "balanced" | "bright"
    mean_lightness: float     # 0.0 - 100.0
    saturation_character: str  # "muted" | "moderate" | "vibrant"
    mean_saturation: float    # 0.0 - 1.0
    warmth_character: str     # "cool" | "neutral" | "warm"
    warm_cool_score: float    # -1.0 to +1.0
    colorfulness: float       # >= 0.0
    dominant_colors: tuple[str, ...]
    confidence: float         # 0.0 to 1.0


def build_video_chromatic_profile(
    analyses: Sequence[FrameAnalysis],
) -> VideoChromaticProfile:
    """Aggregate per-frame chromatic evidence into a stable video-level profile.

    Uses robust temporal medians and frequency aggregation to prevent single-frame
    or edge-frame bias.
    """
    valid_chroma: list[FrameChromaticEvidence] = [
        f.chroma for f in analyses if getattr(f, "chroma", None) is not None
    ]

    if not valid_chroma:
        # Default balanced neutral profile when chromatic evidence is unavailable
        return VideoChromaticProfile(
            lightness_character="balanced",
            mean_lightness=50.0,
            saturation_character="moderate",
            mean_saturation=0.25,
            warmth_character="neutral",
            warm_cool_score=0.0,
            colorfulness=25.0,
            dominant_colors=("#222222", "#888888", "#DDDDDD"),
            confidence=0.0,
        )

    lightnesses = [c.mean_lightness for c in valid_chroma]
    saturations = [c.mean_saturation for c in valid_chroma]
    warmths = [c.warm_cool_score for c in valid_chroma]
    colorfulnesses = [c.colorfulness for c in valid_chroma]

    med_l = float(np.median(lightnesses))
    med_s = float(np.median(saturations))
    med_w = float(np.median(warmths))
    med_c = float(np.median(colorfulnesses))

    # Categorical characterizations
    if med_l < 38.0:
        lightness_char = "dark"
    elif med_l > 65.0:
        lightness_char = "bright"
    else:
        lightness_char = "balanced"

    if med_s < 0.18:
        saturation_char = "muted"
    elif med_s > 0.45:
        saturation_char = "vibrant"
    else:
        saturation_char = "moderate"

    if med_w > 0.12:
        warmth_char = "warm"
    elif med_w < -0.12:
        warmth_char = "cool"
    else:
        warmth_char = "neutral"

    # Aggregate dominant colors across frames by frequency
    color_counts: dict[str, int] = {}
    for c in valid_chroma:
        for hex_code in c.dominant_colors:
            color_counts[hex_code] = color_counts.get(hex_code, 0) + 1

    sorted_colors = sorted(color_counts.items(), key=lambda item: item[1], reverse=True)
    top_dominant = tuple(hex_code for hex_code, _ in sorted_colors[:5])
    if not top_dominant:
        top_dominant = ("#333333",)

    confidence = round(min(1.0, len(valid_chroma) / 8.0), 2)

    return VideoChromaticProfile(
        lightness_character=lightness_char,
        mean_lightness=round(med_l, 2),
        saturation_character=saturation_char,
        mean_saturation=round(med_s, 4),
        warmth_character=warmth_char,
        warm_cool_score=round(med_w, 4),
        colorfulness=round(med_c, 2),
        dominant_colors=top_dominant,
        confidence=confidence,
    )
