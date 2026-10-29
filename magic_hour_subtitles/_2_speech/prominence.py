"""Word-level acoustic and semantic prominence scoring."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from magic_hour_subtitles.core.models import CaptionPlan, SemanticFontRole, Word
from .prosody import decode_audio_mono, pitch_hz, robust_baseline
from .caption_chunker import spoken_phrase_ranges


_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
    "from", "he", "her", "him", "his", "i", "in", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "she", "so", "that", "the",
    "their", "them", "they", "this", "to", "us", "was", "we", "were",
    "what", "when", "with", "you", "your",
})

# Acoustic lead given to a phrase's last content word (default nuclear accent).
NUCLEAR_ACCENT_LEAD = .02

# These can carry contrastive stress, but need stronger evidence than content words.
_STRESS_MARGIN_WORDS = _STOP_WORDS | frozenset({
    "am", "been", "being", "do", "does", "did", "have", "has", "had",
    "here", "there", "these", "those", "who", "which", "how", "all",
    "oh", "let", "don", "can", "could", "would", "should", "will",
    "pretty", "very", "really", "quite", "rather", "just",
    "mam", "ma", "sir", "mr", "mrs", "ms", "miss", "madam",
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
    rms_dbfs: float | None = None
    pitch_rise_semitones: float | None = None
    pitch_peak_semitones: float | None = None
    pitch_median_semitones: float | None = None
    duration_per_syllable: float = 0.0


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
    acoustic_confidence: float = 0.0
    rms_dbfs: float | None = None
    pitch_rise_semitones: float | None = None
    duration_seconds: float = 0.0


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
    acoustic_primary: bool = False,
) -> list[WordProsody]:
    samples = (
        decode_audio_mono(audio, sample_rate=sample_rate)
        if isinstance(audio, (str, Path))
        else np.asarray(audio, dtype=float)
    )
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        return [WordProsody() for _ in words]

    # Words use the normalized media clock; decoded sample zero may start later.
    offset = 0.0
    if acoustic_primary and isinstance(audio, (str, Path)):
        from .alignment import _audio_time_offset
        offset = _audio_time_offset(audio)

    durations = np.array([max(0.0, word.end - word.start) for word in words])
    duration_base = robust_baseline(durations[durations > 0], 0.08)
    energies: list[float] = []
    pitches: list[float] = []
    segments: list[np.ndarray] = []
    for word in words:
        start = max(0, round((word.start - offset) * sample_rate))
        end = max(start, min(len(samples), round((word.end - offset) * sample_rate)))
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
        rise = peak = median = None
        syllables = max(1, len(re.findall(
            r"[aeiouy]+", re.sub(r"e$", "", re.sub(r"[^a-z]", "", word.text.lower())))))
        if acoustic_primary:
            window, hop = round(.04 * sample_rate), round(.01 * sample_rate)
            voiced = [pitch_hz(segment[j:j + window], sample_rate)
                      for j in range(0, max(0, len(segment) - window + 1), hop)]
            semitones = np.array([12.0 * math.log2(p) for p in voiced if p is not None])
            if len(semitones) >= 3:
                third = max(1, len(semitones) // 3)
                rise = float(np.median(semitones[-third:]) - np.median(semitones[:third]))
                peak, median = float(np.percentile(semitones, 90)), float(np.median(semitones))
            confidence = coverage * min(1.0, duration / .08) if energies[index] > -60 else 0.0
        results.append(WordProsody(
            relative_energy=_clamp(energy, -1.0, 1.0),
            relative_pitch=relative_pitch,
            relative_duration=relative_duration,
            onset_strength=onset,
            pause_before=_clamp(before / 0.45),
            pause_after=_clamp(after / 0.45),
            confidence=confidence,
            rms_dbfs=energies[index],
            pitch_rise_semitones=rise,
            pitch_peak_semitones=peak,
            pitch_median_semitones=median,
            duration_per_syllable=duration / syllables,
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


def _phrase_residuals(values: Sequence[float | None]) -> np.ndarray:
    """Remove a linear phrase contour, retaining missing measurements as NaN."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    residuals = np.full(len(values), np.nan)
    if valid.any():
        position = np.arange(len(values), dtype=float)[valid]
        centered = position - position.mean()
        slope = float(centered @ (values[valid] - values[valid].mean()) /
                      (centered @ centered)) if len(position) > 1 else 0.0
        residuals[valid] = values[valid] - (values[valid].mean() + slope * centered)
    return residuals


def _score_acoustic_phrases(
    words: list[Word], signals: Sequence[WordProsody], scores: Sequence[WordProminence],
) -> list[WordProminence]:
    """Rank local stress after removing phrase-level energy/pitch contours.

    Duration per syllable and pitch each contribute 35%, RMS 30%. Pitch uses
    80% detrended peak and 20% within-word rise. Missing pitch is neutral.
    The last content word gets a 0.02 lead, the default English nuclear accent;
    a non-final word must beat it by more. Semantic score breaks exact ties.
    Grammatical/degree/honorific words require a 0.10 acoustic margin over the
    strongest eligible content word.
    """
    result = list(scores)
    for phrase in spoken_phrase_ranges(words):
        energy_residuals = _phrase_residuals([signals[i].rms_dbfs for i in phrase])
        pitch_residuals = _phrase_residuals([signals[i].pitch_peak_semitones for i in phrase])
        energy = robust_baseline(energy_residuals, 3.0)
        duration = robust_baseline([signals[i].duration_per_syllable for i in phrase], .06)
        pitch = robust_baseline(pitch_residuals, 1.8)
        eligible = []
        for i in phrase:
            signal = signals[i]
            elapsed = words[i].end - words[i].start
            trustworthy = words[i].alignment_score is None or words[i].alignment_score >= .1
            valid = (trustworthy and signal.confidence >= .5 and signal.rms_dbfs is not None
                     and math.isfinite(signal.rms_dbfs)
                     and (elapsed >= .12 - 1e-6 or signal.duration_per_syllable >= .08 - 1e-6))
            acoustic = .5
            if valid:
                local = i - phrase.start
                e = _unit((energy_residuals[local] - energy['median']) / (3 * energy['scale']))
                d = _unit((signal.duration_per_syllable - duration['median']) / (3 * duration['scale']))
                p = .5
                if math.isfinite(pitch_residuals[local]):
                    peak = _unit((pitch_residuals[local] - pitch['median']) / (3 * pitch['scale']))
                    rise = _unit(max(0.0, signal.pitch_rise_semitones or 0.0) / 6.0)
                    p = .8 * peak + .2 * rise
                acoustic = .30 * e + .35 * p + .35 * d
                eligible.append(i)
            result[i] = replace(scores[i], score=acoustic, acoustic_score=acoustic,
                acoustic_confidence=signal.confidence if valid else 0.0,
                rms_dbfs=signal.rms_dbfs, pitch_rise_semitones=signal.pitch_rise_semitones,
                duration_seconds=words[i].end - words[i].start, selected=False,
                reasons=('stress:measured' if valid else 'stress:unavailable',))
        content = [i for i in eligible if _token(words[i].text) not in _STRESS_MARGIN_WORDS]
        candidates = eligible
        if content:
            best_content = max(result[i].acoustic_score for i in content)
            candidates = [i for i in eligible if i in content or
                          result[i].acoustic_score >= best_content + .10 - 1e-9]
        if candidates:
            # Compare only the surviving candidates, so a function word cannot
            # escape its 0.10 gate through the nuclear-accent lead.
            nuclear = max(content) if content else None
            winner = max(candidates, key=lambda i: (
                round(result[i].acoustic_score + (NUCLEAR_ACCENT_LEAD if i == nuclear else 0.), 6),
                i == nuclear, result[i].semantic_score, -i))
        else:
            # Preserve phrase coverage when the audio has no eligible evidence.
            trusted = [i for i in phrase if words[i].alignment_score is None or words[i].alignment_score >= .1]
            if not trusted:
                continue  # No accent may certify unsupported words over music.
            fallback_content = [i for i in trusted if _token(words[i].text) not in _STRESS_MARGIN_WORDS]
            winner = max(fallback_content or trusted, key=lambda i: (result[i].semantic_score, -i))
        result[winner] = replace(result[winner], selected=True,
            reasons=(*result[winner].reasons, 'stress:phrase-winner'))
    return result


def analyze_word_prominence(
    audio: str | Path | np.ndarray,
    plans: Sequence[CaptionPlan],
    *,
    sample_rate: int = 16000,
    acoustic_primary: bool = False,
) -> tuple[tuple[WordProminence, ...], ...]:
    """Score words with the generic budget or one acoustic winner per phrase."""
    words = _word_intervals(plans)
    signals = _extract_word_prosody(audio, words, sample_rate=sample_rate,
                                   acoustic_primary=acoustic_primary)
    results = []
    offset = 0
    for plan in plans:
        count = len(plan.caption.words)
        results.append(_score_plan(plan, signals[offset:offset + count]))
        offset += count
    if acoustic_primary:
        scored = _score_acoustic_phrases(words, signals, [s for row in results for s in row])
        offset, results = 0, []
        for plan in plans:
            count = len(plan.caption.words)
            results.append(tuple(scored[offset:offset + count]))
            offset += count
        return tuple(results)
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
            dynamic_hero_index=selected.word_index,
            hero_score=selected.score,
            hero_reason="prominence:" + "+".join(selected.reasons or ("bounded-score",)),
            semantic_font_roles=tuple(roles),
        ))
    return resolved
