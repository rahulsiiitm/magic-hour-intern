"""Production-ready prosody signal models, audio decoding, and bounded motion multipliers.

Acoustic prosody extraction from audio/video tracks providing bounded motion and
intensity modulation without changing placement, typography selection, or caption timing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any
import numpy as np


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def bounded(value: float) -> float:
    return float(np.clip(value, -1.0, 1.0))


def normalized(value: float, baseline: dict[str, float]) -> float:
    scale = baseline.get("scale", 1.0)
    if scale <= 0:
        scale = 1.0
    return bounded((value - baseline.get("median", 0.0)) / (3.0 * scale))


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
    to perceptual safety envelopes [0.90, 1.10].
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

    raw_hero = 1.0 + g * 0.05 * e if has_hero else 1.0
    raw_glow = 1.0 + g * 0.10 * bounded(0.75 * e + 0.25 * rise) if has_hero else 1.0
    raw_entrance = 1.0 - g * 0.09 * bounded(0.65 * r + 0.35 * rise)
    raw_reveal = 1.0 - g * 0.08 * r
    raw_settle = 1.0 + g * 0.08 * bounded(-0.6 * rise + 0.4 * signal.pause_strength)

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


def robust_baseline(values: Any, floor: float) -> dict[str, float]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return {"median": 0.0, "scale": float(floor), "count": 0.0}
    center = float(np.median(vals))
    return {
        "median": center,
        "scale": max(float(floor), float(1.4826 * np.median(abs(vals - center)))),
        "count": float(len(vals)),
    }


def pitch_hz(frame: np.ndarray, sample_rate: int) -> float | None:
    """40 ms normalized autocorrelation; reject aperiodic/constant windows."""
    x = np.asarray(frame, dtype=float)
    x = x - x.mean()
    if np.sqrt(np.mean(x * x)) < 1e-4 or len(x) < sample_rate * 0.035:
        return None
    low, high = max(2, int(sample_rate / 400)), min(len(x) // 2, int(sample_rate / 70))
    spectrum = np.fft.rfft(x, n=2 ** math.ceil(math.log2(2 * len(x))))
    corr = np.fft.irfft(spectrum * spectrum.conj())[:high + 1]
    power = np.concatenate(([0.0], np.cumsum(x * x)))
    lags = np.arange(low, high)
    scores = corr[lags] / np.maximum(np.sqrt(power[len(x) - lags] * (power[-1] - power[lags])), 1e-12)
    peaks = [i for i in range(1, len(scores) - 1) if scores[i] > scores[i - 1] and scores[i] >= scores[i + 1]]
    if not peaks:
        return None
    best = max(scores[i] for i in peaks)
    if best < 0.70:
        return None
    chosen = next(i for i in peaks if scores[i] >= max(0.70, best * 0.95))
    return float(sample_rate / lags[chosen])


def contour(values: Any, times: Any) -> dict[str, float] | None:
    """Median endpoint thirds and median pair slopes on <= 12 temporal bins."""
    valid = np.isfinite(values)
    v, t = np.asarray(values)[valid], np.asarray(times)[valid]
    if len(v) < 5:
        return None
    bins = np.array_split(np.arange(len(v)), min(12, len(v)))
    medians = np.array([np.median(v[b]) for b in bins])
    centers = np.array([np.median(t[b]) for b in bins])
    slopes = [
        (medians[j] - medians[i]) / (centers[j] - centers[i])
        for i in range(len(bins))
        for j in range(i + 1, len(bins))
        if centers[j] - centers[i] >= 0.04
    ]
    third = max(1, len(v) // 3)
    first, last = float(np.median(v[:third])), float(np.median(v[-third:]))
    return dict(
        begin=first,
        end=last,
        median=float(np.median(v)),
        mean=float(np.mean(v)),
        peak=float(np.max(v)),
        peak_time=float(t[np.argmax(v)]),
        rise=last - first,
        slope=float(np.median(slopes)) if slopes else 0.0,
        variation=float(1.4826 * np.median(abs(v - np.median(v)))),
    )


def _word_events(segments: list[Any], words: list[Any] | None = None) -> np.ndarray:
    if words:
        events = []
        for w in words:
            start = w.get("start") if isinstance(w, dict) else getattr(w, "start", None)
            end = w.get("end") if isinstance(w, dict) else getattr(w, "end", None)
            if start is not None and end is not None and math.isfinite(float(start)) and math.isfinite(float(end)):
                events.append((float(start) + float(end)) / 2.0)
        return np.array(sorted(events), dtype=float)
    events = []
    for segment in segments:
        count = segment.get("word_count", 0) if isinstance(segment, dict) else len(getattr(segment, "words", []))
        start = segment.get("start") if isinstance(segment, dict) else getattr(segment, "start", 0.0)
        end = segment.get("end") if isinstance(segment, dict) else getattr(segment, "end", 0.0)
        if count > 0 and end > start:
            events.extend(np.linspace(start, end, count + 2)[1:-1])
    return np.array(sorted(events), dtype=float)


def contextual_speaking_rates(
    segments: list[Any],
    words: list[Any] | None = None,
    recording_bounds: tuple[float, float] | None = None,
    window_seconds: float = 2.5,
) -> list[dict[str, float]]:
    """Count word midpoints in a centered 2.5 s window, clipped at media edges."""
    events = _word_events(segments, words)
    if recording_bounds is None:
        def _get_start(s: Any) -> float:
            return float(s.get("start") if isinstance(s, dict) else getattr(s, "start", 0.0))
        def _get_end(s: Any) -> float:
            return float(s.get("end") if isinstance(s, dict) else getattr(s, "end", 0.0))
        start = min((_get_start(s) for s in segments), default=0.0)
        end = max((_get_end(s) for s in segments), default=start)
    else:
        start, end = map(float, recording_bounds)
    rows: list[dict[str, float]] = []
    half = window_seconds / 2.0
    for segment in segments:
        s_start = float(segment.get("start") if isinstance(segment, dict) else getattr(segment, "start", 0.0))
        s_end = float(segment.get("end") if isinstance(segment, dict) else getattr(segment, "end", 0.0))
        center = (s_start + s_end) / 2.0
        left, right = max(start, center - half), min(end, center + half)
        span = max(0.0, right - left)
        count = int(np.count_nonzero((events >= left) & (events < right)))
        rows.append({
            "rate": count / span if span else 0.0,
            "word_count": float(count),
            "span": span,
            "coverage": min(1.0, span / window_seconds),
        })
    return rows


def audio_time_offset(audio_path: str | Path) -> float:
    """Locate decoded audio sample zero on FFmpeg's normalized media timeline."""
    import av

    with av.open(str(audio_path)) as container:
        origin = (container.start_time or 0) / av.time_base
        first = next(container.decode(audio=0))
        return float((first.pts or 0) * first.time_base) - origin


def decode_audio_mono(audio_path_or_video: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio track from video or audio file to 16kHz mono float array using PyAV."""
    try:
        import av
        path_str = str(audio_path_or_video)
        container = av.open(path_str)
        if not container.streams.audio:
            container.close()
            return np.array([], dtype=np.float32)
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
        chunks: list[np.ndarray] = []
        for packet in container.demux(stream):
            for frame in packet.decode():
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray()[0])
        container.close()
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(chunks)
    except Exception:
        return np.array([], dtype=np.float32)


BEAT_HOP_SAMPLES = 160  # 10 ms at 16 kHz
BEAT_WINDOW_SAMPLES = 1024
BEAT_BAND_HZ = (30., 150.)  # kick and bass, below most of the voice
BEAT_PERIOD_SECONDS = (.3, 1.2)
# Music is judged per stretch of this length (half-overlapping), so a long
# video with music in one part keeps beats only there. Audio up to two
# stretches long is also judged whole: a sparse bed in a short clip may only
# prove steady over its full length.
BEAT_SECTION_SECONDS = 16.
# A music bed repeats its bass hits at the beat period and again at twice it;
# speech onsets do not (measured: music 0.19-0.23 / 0.13, speech at most 0.10 / 0.03).
BEAT_MIN_PERIODICITY = .12
BEAT_MIN_SECOND_PERIODICITY = .08
BEAT_PEAK_MADS = 6.
BEAT_PEAK_RADIUS = 5  # frames either side a hit must top


def music_beats(audio: np.ndarray, sample_rate: int = 16000) -> tuple[float, ...]:
    """Times (s, from the first decoded sample) of strong bass hits where the
    audio carries a steady musical beat; () where it never does.

    Deterministic: positive log-spectral flux in ``BEAT_BAND_HZ`` on a 10 ms
    hop. Audio is musical where its ``BEAT_SECTION_SECONDS`` stretch (or the
    whole track, up to two stretches long) has a steady beat: a flux
    autocorrelation peak within ``BEAT_PERIOD_SECONDS`` that repeats at twice
    that lag. Hits are local maxima more than ``BEAT_PEAK_MADS`` median
    absolute deviations above the median flux, kept inside musical stretches.
    """
    hop = max(1, round(BEAT_HOP_SAMPLES * sample_rate / 16000))
    window = BEAT_WINDOW_SAMPLES * sample_rate // 16000
    if audio.size < window * 4:
        return ()
    padded = np.pad(audio.astype(np.float64), (window // 2, window // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)[::hop]
    freqs = np.fft.rfftfreq(window, 1 / sample_rate)
    band = (freqs >= BEAT_BAND_HZ[0]) & (freqs < BEAT_BAND_HZ[1])
    level = np.log1p(100 * np.abs(np.fft.rfft(frames * np.hanning(window)))[:, band])
    flux = np.r_[0., np.maximum(0., np.diff(level, axis=0)).sum(axis=1)]
    step = hop / sample_rate
    section = round(BEAT_SECTION_SECONDS / step)
    starts = range(0, max(1, len(flux) - section + section // 2), section // 2)
    musical = np.full(len(flux), len(flux) <= 2 * section and _steady_beat(flux, step))
    for start in starts:
        stop = min(len(flux), start + section)
        if _steady_beat(flux[start:stop], step):
            musical[start:stop] = True
    if not musical.any():
        return ()
    median = np.median(flux)
    threshold = median + BEAT_PEAK_MADS * np.median(np.abs(flux - median))
    r = BEAT_PEAK_RADIUS
    return tuple(round(i * step, 3) for i in range(r, len(flux) - r)
                 if musical[i] and flux[i] > threshold and flux[i] == flux[i - r:i + r + 1].max())


def _steady_beat(flux: np.ndarray, step: float) -> bool:
    """Whether ``flux`` repeats at one period in ``BEAT_PERIOD_SECONDS`` and at twice it."""
    centred = flux - flux.mean()
    low, high = (round(seconds / step) for seconds in BEAT_PERIOD_SECONDS)
    if not centred.any() or 2 * high >= len(centred):
        return False
    spectrum = np.fft.rfft(centred, 2 * len(centred))
    correlation = np.fft.irfft(spectrum * np.conj(spectrum))[:len(centred)]
    correlation /= correlation[0]
    lag = low + int(np.argmax(correlation[low:high]))
    return bool(correlation[lag] >= BEAT_MIN_PERIODICITY and correlation[2 * lag] >= BEAT_MIN_SECOND_PERIODICITY)


def extract_audio_prosody(
    audio: str | Path | np.ndarray,
    captions: list[Any],
    words: list[Any] | None = None,
    sample_rate: int = 16000,
    audio_offset: float = 0.0,
) -> list[ProsodyProfile]:
    """Extract continuous acoustic prosody profiles across caption intervals."""
    if not captions:
        return []

    if isinstance(audio, (str, Path)):
        audio_arr = decode_audio_mono(audio, sample_rate=sample_rate)
    else:
        audio_arr = np.asarray(audio, dtype=float)

    if audio_arr.ndim != 1 or len(audio_arr) == 0 or not np.isfinite(audio_arr).all() or sample_rate < 8000:
        return [ProsodyProfile() for _ in captions]

    parsed_captions: list[dict[str, Any]] = []
    for c in captions:
        if isinstance(c, dict):
            c_dict = c
        elif hasattr(c, "start") and hasattr(c, "end"):
            w_count = len(getattr(c, "words", []))
            c_dict = {
                "start": float(c.start),
                "end": float(c.end),
                "text": getattr(c, "text", ""),
                "word_count": w_count,
            }
        elif hasattr(c, "caption"):
            sub = getattr(c, "caption")
            w_count = len(getattr(sub, "words", []))
            c_dict = {
                "start": float(sub.start),
                "end": float(sub.end),
                "text": getattr(sub, "text", ""),
                "word_count": w_count,
            }
        else:
            c_dict = {"start": 0.0, "end": 0.0, "word_count": 0}
        parsed_captions.append(c_dict)

    window = round(0.04 * sample_rate)
    hop = round(0.02 * sample_rate)
    starts = list(range(0, max(0, len(audio_arr) - window + 1), hop))
    if not starts:
        return [ProsodyProfile() for _ in captions]

    times = np.array([s / sample_rate + 0.02 + audio_offset for s in starts])
    rms = np.array([np.sqrt(np.mean(audio_arr[s:s + window] ** 2)) for s in starts])
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))

    pitch = np.array([pitch_hz(audio_arr[s:s + window], sample_rate) or np.nan for s in starts])
    mask = np.zeros(len(times), bool)
    for c in parsed_captions:
        mask |= (times >= c["start"]) & (times < c["end"])

    eb = robust_baseline(db[mask & (rms > 1e-4)], 3.0)
    quiet = max(1e-4, 10.0 ** (eb["median"] / 20.0) * 0.25)
    voiced = np.isfinite(pitch) & (rms > quiet)
    semitones = 12.0 * np.log2(np.maximum(pitch, 1e-5))
    pb = robust_baseline(semitones[mask & voiced], 1.8)

    bounds = (audio_offset, audio_offset + len(audio_arr) / sample_rate)
    contexts = contextual_speaking_rates(parsed_captions, words, bounds)
    rb = robust_baseline([r["rate"] for r in contexts if r["word_count"] >= 2], 0.75)

    profiles: list[ProsodyProfile] = []
    intervals: list[tuple[float, float]] = []

    for i, (c, ctx) in enumerate(zip(parsed_captions, contexts)):
        start, end = float(c["start"]), float(c["end"])
        duration = end - start
        intervals.append((start, end))
        selected = (times >= start) & (times < end)
        t, e_sel, p_sel = times[selected], db[selected], semitones[selected].copy()
        good = voiced[selected]
        p_sel[~good] = np.nan

        finite = p_sel[np.isfinite(p_sel)]
        jumps = float(np.mean(abs(np.diff(finite)) > 6)) if len(finite) > 1 else 1.0
        pc = contour(p_sel, t)
        coverage = float(np.mean(good)) if len(t) else 0.0
        reliable = pc is not None and coverage >= 0.2
        q = min(1.0, coverage / 0.6) * (1.0 - jumps) if reliable else 0.0
        ec = contour(e_sel, t)
        signal_energy = float(np.median(rms[selected])) if len(t) else 0.0
        audio_coverage = max(0.0, min(end, bounds[1]) - max(start, bounds[0])) / max(duration, 1e-9)

        confidence = (
            0.85
            * min(1.0, duration / 0.8)
            * min(1.0, c.get("word_count", 0) / 3.0)
            * ctx["coverage"]
            * min(1.0, ctx["word_count"] / 5.0)
            * min(1.0, signal_energy / max(quiet * 2.0, 1e-4))
            * (0.7 + 0.3 * q)
        )
        if duration < 0.3 or audio_coverage < 0.9 or signal_energy <= 1e-4 or ec is None:
            confidence = 0.0

        after = max(0.0, (parsed_captions[i + 1]["start"] if i + 1 < len(parsed_captions) else end) - end)
        rate_delta = ctx["rate"] - contexts[i - 1]["rate"] if i > 0 else 0.0
        energy_rise = bounded(ec["rise"] / (3.0 * eb["scale"])) if ec else 0.0
        pitch_rise = bounded(pc["rise"] / (3.0 * pb["scale"])) if reliable else 0.0
        previous = db[(times >= start - 0.2) & (times < start)]
        onset = bounded(max(0.0, ec["begin"] - float(np.median(previous))) / (3.0 * eb["scale"])) if ec and len(previous) else 0.0

        profiles.append(
            ProsodyProfile(
                relative_energy=normalized(ec["median"], eb) if ec else 0.0,
                relative_pitch=normalized(pc["median"], pb) if reliable else None,
                energy_rise=energy_rise,
                pitch_rise=pitch_rise,
                pitch_slope=pc["slope"] if reliable else None,
                pitch_variation=pc["variation"] if reliable else None,
                speaking_rate=ctx["rate"],
                relative_rate=normalized(ctx["rate"], rb),
                rate_change=bounded(rate_delta / (3.0 * rb["scale"])),
                onset_strength=onset,
                pause_strength=after / (after + 1.25),
                confidence=confidence,
                pitch_confidence=q,
            )
        )

    return smooth_profiles(profiles, intervals)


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
