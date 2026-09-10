"""Production-ready prosody signal models and bounded motion multipliers.

PRODUCTION-READY, NOT YET ACTIVE:
Pure numeric module providing bounded motion multipliers from prosody profiles.
Integrated for evaluation and future audio pipeline expansion; not active
during normal video generation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


@dataclass(frozen=True)
class ProsodyProfile:
    """Acoustic prosody summary for a single caption interval."""

    relative_energy: float = 0.0
    relative_pitch: float | None = None
    energy_rise: float = 0.0
    pitch_rise: float = 0.0
    pitch_slope: float | None = None
    pitch_variation: float | None = None
    speaking_rate: float = 0.0
    relative_rate: float = 0.0
    rate_change: float = 0.0
    onset_strength: float = 0.0
    pause_strength: float = 0.0
    confidence: float = 0.0
    pitch_confidence: float = 0.0


@dataclass(frozen=True)
class CaptionMotionFactors:
    """Multipliers applied to inherited style/motion parameters.
    
    All values are relative fractions of inherited behavior, strictly clamped
    to perceptual safety envelopes.
    """

    hero_scale: float = 1.0          # range [0.94, 1.06]
    glow: float = 1.0                # range [0.90, 1.10]
    entrance_duration: float = 1.0   # range [0.90, 1.10]
    reveal_duration: float = 1.0     # range [0.92, 1.08]
    settle_fraction: float = 1.0     # range [0.90, 1.10]


def compute_motion_factors(
    signal: ProsodyProfile,
    *,
    has_hero: bool = False,
    include_pitch: bool = True,
) -> CaptionMotionFactors:
    """Compute clamped motion multipliers from an acoustic ProsodyProfile.
    
    Multipliers only: typography, identity, and word timing stay strictly external.
    """
    g = _clamp((signal.confidence - 0.35) / 0.5, 0.0, 1.0)
    e = signal.relative_energy
    r = signal.relative_rate
    rise = signal.energy_rise

    def _bounded(v: float) -> float:
        return _clamp(v, -1.0, 1.0)

    raw_hero = 1.0 + g * 0.05 * e if has_hero else 1.0
    raw_glow = 1.0 + g * 0.10 * _bounded(0.75 * e + 0.25 * rise) if has_hero else 1.0
    raw_entrance = 1.0 - g * 0.09 * _bounded(0.65 * r + 0.35 * rise)
    raw_reveal = 1.0 - g * 0.08 * r
    raw_settle = 1.0 + g * 0.08 * _bounded(-0.6 * rise + 0.4 * signal.pause_strength)

    p = signal.pitch_rise * signal.pitch_confidence if include_pitch else 0.0
    pitch_hero = g * 0.015 * p if has_hero else 0.0
    pitch_glow = g * 0.020 * p if has_hero else 0.0
    pitch_settle = -g * 0.015 * p

    return CaptionMotionFactors(
        hero_scale=_clamp(raw_hero + pitch_hero, 0.94, 1.06),
        glow=_clamp(raw_glow + pitch_glow, 0.90, 1.10),
        entrance_duration=_clamp(raw_entrance, 0.90, 1.10),
        reveal_duration=_clamp(raw_reveal, 0.92, 1.08),
        settle_fraction=_clamp(raw_settle + pitch_settle, 0.90, 1.10),
    )


def smooth_profiles(
    profiles: list[ProsodyProfile],
    intervals: list[tuple[float, float]],
) -> list[ProsodyProfile]:
    """Smooth prosody profiles across neighboring captions.
    
    75% own value, 25% nearby evidence. Never bridges >= 0.5s gaps or > 2.0s distance.
    """
    if len(profiles) != len(intervals):
        raise ValueError("profiles and intervals must have the same length")
    if not profiles:
        return []

    smoothed: list[ProsodyProfile] = []
    for i, prof in enumerate(profiles):
        start_i, end_i = intervals[i]
        neighbors: list[tuple[ProsodyProfile, float]] = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(profiles):
                start_j, end_j = intervals[j]
                gap = max(start_i, start_j) - min(end_i, end_j)
                dist = abs(((start_i + end_i) - (start_j + end_j)) / 2.0)
                if gap < 0.5 and dist < 2.0:
                    weight = profiles[j].confidence * (1.0 - dist / 2.0)
                    neighbors.append((profiles[j], weight))

        total_weight = sum(w for _, w in neighbors)
        if not total_weight:
            smoothed.append(prof)
            continue

        def _blend(own_val: float, key: str) -> float:
            neigh_val = sum(getattr(p, key) * w for p, w in neighbors) / total_weight
            return 0.75 * own_val + 0.25 * neigh_val

        smoothed.append(ProsodyProfile(
            relative_energy=_blend(prof.relative_energy, "relative_energy"),
            relative_pitch=prof.relative_pitch,
            energy_rise=_blend(prof.energy_rise, "energy_rise"),
            pitch_rise=_blend(prof.pitch_rise, "pitch_rise"),
            pitch_slope=prof.pitch_slope,
            pitch_variation=prof.pitch_variation,
            speaking_rate=_blend(prof.speaking_rate, "speaking_rate"),
            relative_rate=_blend(prof.relative_rate, "relative_rate"),
            rate_change=_blend(prof.rate_change, "rate_change"),
            onset_strength=_blend(prof.onset_strength, "onset_strength"),
            pause_strength=_blend(prof.pause_strength, "pause_strength"),
            confidence=prof.confidence,
            pitch_confidence=prof.pitch_confidence,
        ))

    return smoothed
