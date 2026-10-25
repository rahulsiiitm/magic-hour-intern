"""Voice-based speaker labels for timed words (Layer 2 Speech).

Consecutive words form short speech segments; each segment long enough for
a reliable voice fingerprint is embedded with the local WeSpeaker ResNet34
model (VoxCeleb, CC-BY-4.0, ONNX, CPU) and segments are clustered by cosine
similarity. Words get ``speaker_id`` "voice-1", "voice-2", ... in order of
first appearance; words whose voice is uncertain keep ``None``. Word text
and timing are never changed. Without the model file or audio, labels stay
unset and the caller is told why.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from magic_hour_subtitles.core.models import Word, resolve_bundled_reference

VOICE_MODEL = "assets/models/wespeaker-voxceleb-resnet34-LM/voxceleb_resnet34_LM.onnx"
SAMPLE_RATE = 16000
# Words closer than this join one segment; segments are cut at this length.
SEGMENT_GAP_SECONDS = .3
MAX_SEGMENT_SECONDS = 4.
# Shorter segments carry too little voice to cluster; they are only
# assigned to a found voice when clearly similar.
MIN_EMBED_SECONDS = 1.
# Average-linkage merge threshold, and the bar for assigning short segments.
VOICE_MERGE_SIMILARITY = .45
SHORT_ASSIGN_SIMILARITY = .55
# A close runner-up means a short segment does not identify one voice.
SHORT_ASSIGN_MARGIN = .08
# Interpolation only repairs a local interruption, never a later scene.
MAX_BRIDGE_GAP_SECONDS = .3
# A voice heard for less than this in total is not a reliable speaker.
MIN_VOICE_SECONDS = 2.
# Kaldi fbank settings of the model's training config (config.yaml).
FRAME_LENGTH, FRAME_SHIFT, NUM_MEL_BINS, FFT_SIZE = 400, 160, 80, 512


class VoiceModelUnavailable(RuntimeError):
    pass


def _mel_banks():
    def mel(f):
        return 1127. * np.log(1. + f / 700.)
    low, high = mel(20.), mel(SAMPLE_RATE / 2)
    centres = np.linspace(low, high, NUM_MEL_BINS + 2)
    bins = mel(np.arange(FFT_SIZE // 2) * SAMPLE_RATE / FFT_SIZE)
    banks = np.zeros((NUM_MEL_BINS, FFT_SIZE // 2 + 1))
    for m in range(NUM_MEL_BINS):
        left, centre, right = centres[m:m + 3]
        up, down = (bins - left) / (centre - left), (right - bins) / (right - centre)
        banks[m, :FFT_SIZE // 2] = np.maximum(0., np.minimum(up, down))
    return banks


_MEL_BANKS = _mel_banks()
_WINDOW = (.5 - .5 * np.cos(2 * np.pi * np.arange(FRAME_LENGTH) / (FRAME_LENGTH - 1))) ** .85


def fbank(samples: np.ndarray) -> np.ndarray:
    """Kaldi-style 80-bin log mel filterbank with utterance mean normalisation."""
    wave = np.asarray(samples, dtype=np.float64) * 32768.
    count = 1 + (len(wave) - FRAME_LENGTH) // FRAME_SHIFT
    if count <= 0:
        return np.zeros((0, NUM_MEL_BINS), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(wave, FRAME_LENGTH)[::FRAME_SHIFT][:count].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= .97 * frames[:, :-1]
    frames[:, 0] -= .97 * frames[:, 0]
    power = np.abs(np.fft.rfft(frames * _WINDOW, FFT_SIZE)) ** 2
    feats = np.log(np.maximum(power @ _MEL_BANKS.T, np.finfo(np.float32).eps))
    return (feats - feats.mean(axis=0)).astype(np.float32)


@lru_cache(maxsize=2)
def _session(model_path: str):
    import onnxruntime
    return onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def load_voice_model(reference: str = VOICE_MODEL):
    path = Path(resolve_bundled_reference(reference))
    if not path.is_file():
        raise VoiceModelUnavailable(f"Voice model not found: {reference}")
    return _session(str(path))


def embed(session, samples: np.ndarray) -> np.ndarray:
    feats = fbank(samples)
    if not len(feats):
        raise ValueError("Segment too short to embed")
    output = np.asarray(session.run(None, {session.get_inputs()[0].name: feats[None]})[0][0])
    norm = float(np.linalg.norm(output))
    if output.ndim != 1 or not np.isfinite(output).all() or norm <= 1e-9:
        raise ValueError("Invalid voice embedding")
    return output / norm


def speech_segments(words: list[Word]) -> list[tuple[int, int]]:
    """Word-index spans of continuous speech (end exclusive)."""
    spans, start = [], 0
    for index in range(1, len(words) + 1):
        if (index == len(words) or words[index].start - words[index - 1].end >= SEGMENT_GAP_SECONDS
                or words[index].end - words[start].start > MAX_SEGMENT_SECONDS):
            spans.append((start, index))
            start = index
    return [s for s in spans if s[1] > s[0]]


def cluster_voices(embeddings: np.ndarray, threshold: float = VOICE_MERGE_SIMILARITY,
                   cannot_link: frozenset = frozenset()) -> list[int]:
    """Average-linkage agglomerative clustering on cosine similarity.

    ``cannot_link`` holds index pairs (i, j) that may never share a cluster.
    """
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("Expected finite two-dimensional embeddings")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if (norms <= 1e-9).any():
        raise ValueError("Expected nonzero embeddings")
    embeddings = embeddings / norms
    clusters = {i: [i] for i in range(len(embeddings))}
    similarity = embeddings @ embeddings.T
    allowed = np.ones(similarity.shape, dtype=bool)
    for a, b in cannot_link:
        allowed[a, b] = allowed[b, a] = False
    while len(clusters) > 1:
        active = sorted(clusters)
        scores = similarity[np.ix_(active, active)]
        scores = np.where(np.triu(allowed[np.ix_(active, active)], k=1), scores, -np.inf)
        row, col = np.unravel_index(int(scores.argmax()), scores.shape)
        if scores[row, col] < threshold:
            break
        a, b = active[row], active[col]
        # Average linkage updates by cluster size. No repeated member-pair
        # scans, and a cannot-link constraint propagates through every merge.
        merged = (similarity[a] * len(clusters[a]) + similarity[b] * len(clusters[b])) / (
            len(clusters[a]) + len(clusters[b]))
        similarity[a, :] = similarity[:, a] = merged
        allowed[a, :] &= allowed[b, :]
        allowed[:, a] = allowed[a, :]
        clusters[a] += clusters.pop(b)
    labels = [0] * len(embeddings)
    for label, members in enumerate(clusters.values()):
        for i in members:
            labels[i] = label
    return labels


def label_speakers(words: list[Word], audio: np.ndarray, session) -> tuple[list[Word], dict]:
    """Words with ``speaker_id`` from voice clusters, and a diagnostic report."""
    spans = speech_segments(words)
    long_vectors, long_spans, short = [], [], []
    span_vectors, span_seconds = {}, {}
    for span in spans:
        start, end = words[span[0]].start, words[span[1] - 1].end
        clip = audio[max(0, int(start * SAMPLE_RATE)):max(0, int(end * SAMPLE_RATE))]
        try:
            vector = embed(session, clip)
        except ValueError:
            continue
        span_vectors[span] = vector
        span_seconds[span] = len(clip) / SAMPLE_RATE
        if len(clip) / SAMPLE_RATE >= MIN_EMBED_SECONDS:
            long_vectors.append(vector)
            long_spans.append(span)
        else:
            short.append((span, vector))
    report = dict(segments=len(spans), clustered_segments=len(long_spans))
    if not long_vectors:
        report["status"] = "no segment long enough for a voice fingerprint"
        return words, report
    vectors = np.stack(long_vectors)
    labels = cluster_voices(vectors)
    durations: dict[int, float] = {}
    for span, label in zip(long_spans, labels):
        durations[label] = durations.get(label, 0.) + span_seconds[span]
    kept = sorted({l for l, d in durations.items() if d >= MIN_VOICE_SECONDS},
                  key=lambda l: labels.index(l))
    names = {label: f"voice-{n + 1}" for n, label in enumerate(kept)}
    centroids = {label: vectors[[i for i, l in enumerate(labels) if l == label]].mean(axis=0) for label in kept}
    assigned = {span: names.get(label) for span, label in zip(long_spans, labels)}
    for span, vector in short:
        scores = {label: float(vector @ c / max(float(np.linalg.norm(c)), 1e-9)) for label, c in centroids.items()}
        ranked = sorted(scores, key=lambda label: (-scores[label], label))
        best = ranked[0] if ranked else None
        clear = (len(ranked) < 2 or scores[best] - scores[ranked[1]] >= SHORT_ASSIGN_MARGIN)
        assigned[span] = names[best] if best is not None and clear and scores[best] >= SHORT_ASSIGN_SIMILARITY else None
    # Bridge only local, acoustically supported uncertainty. The surrounding
    # speaker cannot erase a different voice (or fabricate a missing embedding).
    ordered = [assigned.get(span) for span in spans]
    named_centroids = {names[label]: c / max(float(np.linalg.norm(c)), 1e-9)
                       for label, c in centroids.items()}
    for k in range(1, len(spans) - 1):
        local = (words[spans[k][0]].start - words[spans[k - 1][1] - 1].end <= MAX_BRIDGE_GAP_SECONDS
                 and words[spans[k + 1][0]].start - words[spans[k][1] - 1].end <= MAX_BRIDGE_GAP_SECONDS)
        vector = span_vectors.get(spans[k])
        neighbor = ordered[k - 1]
        supported = (vector is not None and neighbor in named_centroids
                     and float(vector @ named_centroids[neighbor]) >= SHORT_ASSIGN_SIMILARITY)
        if (local and supported and ordered[k] is None and neighbor is not None
                and neighbor == ordered[k + 1]):
            ordered[k] = ordered[k - 1]
    labelled = list(words)
    for (a, b), name in zip(spans, ordered):
        for i in range(a, b):
            if words[i].speaker_id is None:
                labelled[i] = replace(words[i], speaker_id=name)
    report.update(status="labelled", voices={names[l]: round(durations[l], 2) for l in kept},
                  unlabelled_words=sum(w.speaker_id is None for w in labelled))
    return labelled, report
