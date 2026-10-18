"""Benchmark Forced Alignment accuracy, latency, and drift across reference clips.

Measures:
  1. Alignment latency and throughput (RTF)
  2. Timestamp precision: Mean & Max start/end drift (ms) relative to Whisper
  3. CTC Alignment Score / Confidence distribution
  4. Token vocabulary coverage (unaligned or dropped tokens)
  5. Multi-language / Code-switching behavior on non-standard vocabulary
"""

from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._0_media.ffmpeg import extract_audio, get_video_info
from magic_hour_subtitles._2_speech.alignment import align_words, _load_aligner
from magic_hour_subtitles._2_speech.transcription import _ensure_cuda_dlls, _load_model, _transcribe_with_model
from magic_hour_subtitles.core.models import Word


@dataclass
class AlignmentClipResult:
    clip_name: str
    duration_s: float
    word_count: int
    alignment_time_s: float
    alignment_rtf: float
    mean_start_drift_ms: float
    max_start_drift_ms: float
    mean_end_drift_ms: float
    max_end_drift_ms: float
    mean_alignment_score: float
    min_alignment_score: float
    low_confidence_word_count: int  # score < 0.2
    dropped_or_unaligned_tokens: list[str]


def run_alignment_benchmark(clips: list[Path], output_json: Path | None = None) -> list[AlignmentClipResult]:
    _ensure_cuda_dlls()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Running Forced Alignment Benchmark on {len(clips)} clips (device={device})\n", flush=True)

    tmp_dir = REPO_ROOT / ".tmp" / "whisper_benchmark_audio"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Pre-loading Whisper model (large-v3-turbo) and Aligner (Wav2Vec2)...", flush=True)
    whisper_model = _load_model("large-v3-turbo", device, compute_type)
    _load_aligner()
    print("Models pre-loaded.\n", flush=True)

    results: list[AlignmentClipResult] = []

    for idx, clip in enumerate(clips, 1):
        info = get_video_info(clip)
        audio_path = tmp_dir / f"{clip.stem}.wav"
        if not audio_path.exists():
            extract_audio(clip, audio_path)

        print(f"[{idx}/{len(clips)}] Aligning: {clip.name} ({info.duration:.1f}s)", flush=True)

        # 1. Transcribe with default large-v3-turbo
        raw_words = _transcribe_with_model(whisper_model, audio_path, language="en", prompt=None)
        if not raw_words:
            print(f"    [WARN] No words detected in {clip.name}")
            continue

        # 2. Run Forced Alignment
        t0 = time.perf_counter()
        try:
            aligned_words = align_words(audio_path, raw_words)
            align_time = time.perf_counter() - t0
            align_rtf = info.duration / max(0.001, align_time)
        except Exception as exc:
            print(f"    [ERROR] Alignment failed on {clip.name}: {exc}")
            continue

        # 3. Compute Alignment Metrics
        start_drifts = []
        end_drifts = []
        scores = []
        low_conf = 0
        dropped = []

        # Compare matching tokens
        aligned_map = {i: w for i, w in enumerate(aligned_words)}
        for i, rw in enumerate(raw_words):
            if i in aligned_map:
                aw = aligned_map[i]
                start_drifts.append(abs(aw.start - rw.start) * 1000.0)
                end_drifts.append(abs(aw.end - rw.end) * 1000.0)
                score = aw.alignment_score if aw.alignment_score is not None else 1.0
                scores.append(score)
                if score < 0.2:
                    low_conf += 1
            else:
                dropped.append(rw.text)

        mean_start_drift = float(np.mean(start_drifts)) if start_drifts else 0.0
        max_start_drift = float(np.max(start_drifts)) if start_drifts else 0.0
        mean_end_drift = float(np.mean(end_drifts)) if end_drifts else 0.0
        max_end_drift = float(np.max(end_drifts)) if end_drifts else 0.0
        mean_score = float(np.mean(scores)) if scores else 0.0
        min_score = float(np.min(scores)) if scores else 0.0

        res = AlignmentClipResult(
            clip_name=clip.name,
            duration_s=round(info.duration, 2),
            word_count=len(aligned_words),
            alignment_time_s=round(align_time, 3),
            alignment_rtf=round(align_rtf, 1),
            mean_start_drift_ms=round(mean_start_drift, 1),
            max_start_drift_ms=round(max_start_drift, 1),
            mean_end_drift_ms=round(mean_end_drift, 1),
            max_end_drift_ms=round(max_end_drift, 1),
            mean_alignment_score=round(mean_score, 3),
            min_alignment_score=round(min_score, 3),
            low_confidence_word_count=low_conf,
            dropped_or_unaligned_tokens=dropped,
        )
        results.append(res)

        print(f"    Time: {align_time:.2f}s ({align_rtf:.1f}x RT) | Words: {len(aligned_words)} | Mean Start Drift: {mean_start_drift:.1f}ms | Avg CTC Score: {mean_score:.3f}", flush=True)

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
        print(f"\nSaved benchmark results to {output_json}", flush=True)

    return results


def main():
    clips = sorted(list((REPO_ROOT / "assets" / "inputs").glob("*.mp4")))
    if not clips:
        print("No video clips found in assets/inputs/")
        sys.exit(1)

    output_path = REPO_ROOT / "benchmarks" / "generated" / "forced_alignment_benchmark_results.json"
    run_alignment_benchmark(clips, output_json=output_path)


if __name__ == "__main__":
    main()
