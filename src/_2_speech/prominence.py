"""Word-level acoustic and semantic prominence scoring."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from src.core.models import CaptionPlan, SemanticFontRole, Word
from .prosody import decode_audio_mono, pitch_hz, robust_baseline


_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
    "from", "he", "her", "him", "his", "i", "in", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "she", "so", "that", "the",
    "their", "them", "they", "this", "to", "us", "was", "we", "were",
    "what", "when", "with", "you", "your",
})


@dataclass(frozen=True)
class WordProsody:
    relative_energy: float = 0.0
    relative_pitch: float | None = None
    relative_duration: float = 0.0
    onset_strength: float = 0.0
    pause_before: float = 0.0
    pause_after: float = 0.0
    confidence: float = 0.0


@dataclass(frozen=True)
class WordProminence:
    word_index: int
    text: str
    score: float
    acoustic_score: float
    semantic_score: float
    phrase_score: float
    role: SemanticFontRole
    selected: bool = False
    reasons: tuple[str, ...] = ()


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def _unit(value: float) -> float:
    return _clamp(0.5 + 0.5 * value)


def _token(text: str) -> str:
    matches = re.findall(r"[a-z0-9]+", text.lower())
    return matches[0] if matches else ""


def _word_intervals(plans: Sequence[CaptionPlan]) -> list[Word]:
    return [word for plan in plans for word in plan.caption.words]


def _extract_word_prosody(
    audio: str | Path | np.ndarray,
    words: Sequence[Word],
    *,
    sample_rate: int,
) -> list[WordProsody]:
    samples = (
        decode_audio_mono(audio, sample_rate=sample_rate)
        if isinstance(audio, (str, Path))
        else np.asarray(audio, dtype=float)
    )
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        return [WordProsody() for _ in words]

    durations = np.array([max(0.0, word.end - word.start) for word in words])
    duration_base = robust_baseline(durations[durations > 0], 0.08)
    energies: list[float] = []
    pitches: list[float] = []
    segments: list[np.ndarray] = []
    for word in words:
        start = max(0, round(word.start * sample_rate))
        end = min(len(samples), round(word.end * sample_rate))
        segment = samples[start:end]
        segments.append(segment)
        rms = float(np.sqrt(np.mean(segment ** 2))) if len(segment) else 0.0
        energies.append(20.0 * math.log10(max(rms, 1e-8)))
        frame_size = min(len(segment), round(0.04 * sample_rate))
        if frame_size >= round(0.025 * sample_rate):
            center = len(segment) // 2
            left = max(0, center - frame_size // 2)
            pitch = pitch_hz(segment[left:left + frame_size], sample_rate)
        else:
            pitch = None
        pitches.append(float(pitch) if pitch is not None else math.nan)

    energy_base = robust_baseline(energies, 3.0)
    finite_pitch = np.asarray(pitches)[np.isfinite(pitches)]
    pitch_base = robust_baseline(
        12.0 * np.log2(np.maximum(finite_pitch, 1e-5)),
        1.8,
    )
    results = []
    for index, (word, segment) in enumerate(zip(words, segments)):
        duration = durations[index]
        energy = (energies[index] - energy_base["median"]) / (3.0 * energy_base["scale"])
        pitch = pitches[index]
        relative_pitch = None
        if math.isfinite(pitch):
            semitone = 12.0 * math.log2(max(pitch, 1e-5))
            relative_pitch = _clamp(
                (semitone - pitch_base["median"]) / (3.0 * pitch_base["scale"]),
                -1.0,
                1.0,
            )
        relative_duration = _clamp(
            (duration - duration_base["median"]) / (3.0 * duration_base["scale"]),
            -1.0,
            1.0,
        )
        half = max(1, len(segment) // 2)
        early = float(np.sqrt(np.mean(segment[:half] ** 2))) if len(segment) else 0.0
        late = float(np.sqrt(np.mean(segment[half:] ** 2))) if len(segment[half:]) else early
        onset = _clamp((early - late) / max(early + late, 1e-8), -1.0, 1.0)
        before = max(0.0, word.start - words[index - 1].end) if index else 0.0
        after = max(0.0, words[index + 1].start - word.end) if index + 1 < len(words) else 0.0
        coverage = min(1.0, len(segment) / max(1, round(duration * sample_rate))) if duration else 0.0
        confidence = _clamp(coverage * min(1.0, duration / 0.18) * _unit(energy))
        results.append(WordProsody(
            relative_energy=_clamp(energy, -1.0, 1.0),
            relative_pitch=relative_pitch,
            relative_duration=relative_duration,
            onset_strength=onset,
            pause_before=_clamp(before / 0.45),
            pause_after=_clamp(after / 0.45),
            confidence=confidence,
        ))
    return results


def _semantic_score(plan: CaptionPlan, index: int, token: str) -> tuple[float, SemanticFontRole]:
    if not token or token in _STOP_WORDS:
        return 0.0, SemanticFontRole.BASE
    role = (
        plan.semantic_font_roles[index]
        if index < len(plan.semantic_font_roles)
        else SemanticFontRole.BASE
    )
    if any(character.isdigit() for character in token):
        return 0.95, SemanticFontRole.NUMERIC
    if role is not SemanticFontRole.BASE:
        return 0.88 if role is not SemanticFontRole.KEYWORD else 0.78, role
    if index in plan.keyword_indices:
        return 0.74, SemanticFontRole.KEYWORD
    return (0.48 if len(token) >= 4 else 0.28), SemanticFontRole.KEYWORD


def _score_plan(
    plan: CaptionPlan,
    signals: Sequence[WordProsody],
) -> tuple[WordProminence, ...]:
    scored = []
    count = len(plan.caption.words)
    for index, (word, signal) in enumerate(zip(plan.caption.words, signals)):
        token = _token(word.text)
        semantic, role = _semantic_score(plan, index, token)
        pitch = _unit(signal.relative_pitch) if signal.relative_pitch is not None else 0.5
        raw_acoustic = (
            0.42 * _unit(signal.relative_energy)
            + 0.18 * pitch
            + 0.18 * _unit(signal.relative_duration)
            + 0.12 * _unit(signal.onset_strength)
            + 0.10 * max(signal.pause_before, signal.pause_after)
        )
        acoustic = 0.5 + signal.confidence * (raw_acoustic - 0.5)
        phrase = _clamp(
            0.55 * signal.pause_after
            + 0.25 * signal.pause_before
            + 0.20 * (index / max(1, count - 1))
        )
        score = _clamp(0.45 * acoustic + 0.40 * semantic + 0.15 * phrase)
        reasons = []
        if semantic >= 0.7:
            reasons.append("semantic")
        if acoustic >= 0.53:
            reasons.append("acoustic")
        if phrase >= 0.55:
            reasons.append("phrase-boundary")
        scored.append(WordProminence(
            word_index=index,
            text=word.text,
            score=score,
            acoustic_score=acoustic,
            semantic_score=semantic,
            phrase_score=phrase,
            role=role,
            reasons=tuple(reasons),
        ))
    return select_caption_prominence(tuple(scored))


def select_caption_prominence(
    scores: Sequence[WordProminence],
    *,
    threshold: float = 0.56,
) -> tuple[WordProminence, ...]:
    """Select at most one meaningful prominent word per caption."""
    eligible = [
        score for score in scores
        if score.semantic_score >= 0.90
        or (score.semantic_score >= 0.70 and score.acoustic_score >= 0.53)
        or (score.semantic_score >= 0.45 and score.acoustic_score >= 0.68)
    ]
    winner = max(eligible, key=lambda score: score.score, default=None)
    if winner is None or winner.score < threshold:
        return tuple(scores)
    return tuple(
        replace(score, selected=score.word_index == winner.word_index)
        for score in scores
    )


def analyze_word_prominence(
    audio: str | Path | np.ndarray,
    plans: Sequence[CaptionPlan],
    *,
    sample_rate: int = 16000,
) -> tuple[tuple[WordProminence, ...], ...]:
    """Score every caption word and enforce a restrained emphasis budget."""
    words = _word_intervals(plans)
    signals = _extract_word_prosody(audio, words, sample_rate=sample_rate)
    results = []
    offset = 0
    for plan in plans:
        count = len(plan.caption.words)
        results.append(_score_plan(plan, signals[offset:offset + count]))
        offset += count
    selected = sorted(
        (
            (caption_index, item)
            for caption_index, caption_scores in enumerate(results)
            for item in caption_scores
            if item.selected
        ),
        key=lambda pair: pair[1].score,
        reverse=True,
    )
    keep = {
        caption_index
        for caption_index, _ in selected[:math.ceil(len(results) * 0.45)]
    }
    results = [
        tuple(replace(item, selected=False) if item.selected and index not in keep else item for item in row)
        for index, row in enumerate(results)
    ]
    return tuple(results)


def apply_word_prominence(
    plans: Sequence[CaptionPlan],
    scores: Sequence[Sequence[WordProminence]],
) -> list[CaptionPlan]:
    """Attach selected prominence without changing caption timing or placement."""
    if len(plans) != len(scores):
        raise ValueError("plans and prominence scores must have the same length")
    resolved = []
    for plan, caption_scores in zip(plans, scores):
        selected = next((item for item in caption_scores if item.selected), None)
        if selected is None:
            resolved.append(plan)
            continue
        roles = list(plan.semantic_font_roles)
        if len(roles) < len(plan.caption.words):
            roles.extend([SemanticFontRole.BASE] * (len(plan.caption.words) - len(roles)))
        roles[selected.word_index] = selected.role
        resolved.append(replace(
            plan,
            v3_hero_index=selected.word_index,
            hero_score=selected.score,
            hero_reason="prominence:" + "+".join(selected.reasons or ("bounded-score",)),
            semantic_font_roles=tuple(roles),
        ))
    return resolved
