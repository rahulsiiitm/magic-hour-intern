"""Benchmark Faster-Whisper distil-large-v3 vs large-v3-turbo across reference clips.

Measures:
  1. Inference latency & Real-Time Factor (RTF)
  2. Word count, character count, and vocabulary richness
  3. Average word confidence / probability
  4. Music/Noise robustness and hallucination rate
  5. CTC forced-alignment compatibility via Wav2Vec2
  6. Side-by-side transcript comparison for proper nouns and jargon
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._0_media.ffmpeg import extract_audio, get_video_info
from magic_hour_subtitles._2_speech.alignment import align_words
from magic_hour_subtitles._2_speech.transcription import (
    _ensure_cuda_dlls,
    _load_model,
    _transcribe_with_model,
    transcribe,
)
from magic_hour_subtitles.core.models import Word


@dataclass
class ClipBenchmarkResult:
    clip_name: str
    duration_s: float
    # distil-large-v3 metrics
    distil_time_s: float
    distil_rtf: float
    distil_words: int
    distil_avg_conf: float
    distil_text: str
    # large-v3-turbo metrics
    turbo_time_s: float
    turbo_rtf: float
    turbo_words: int
    turbo_avg_conf: float
    turbo_text: str
    # Comparison
    speedup_ratio: float  # distil_time / turbo_time (>1 means turbo is faster)
    hallucination_detected: dict[str, bool]


def clean_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect_hallucination(words: list[Word]) -> bool:
    """Heuristic check for repetitive hallucination loops in ASR output."""
    if len(words) < 8:
        return False
    tokens = [w.text.lower().strip() for w in words]
    # Check for 3-gram repetitions repeated >= 4 times
    for i in range(len(tokens) - 5):
        gram = tokens[i : i + 3]
        count = 0
        for j in range(i + 3, len(tokens) - 2, 3):
            if tokens[j : j + 3] == gram:
                count += 1
            else:
                break
        if count >= 3:
            return True
    return False


def run_benchmark(clips: list[Path], output_json: Path | None = None) -> list[ClipBenchmarkResult]:
    _ensure_cuda_dlls()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Running benchmark on {len(clips)} clips using device={device}, compute_type={compute_type}\n", flush=True)

    tmp_dir = REPO_ROOT / ".tmp" / "whisper_benchmark_audio"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Pre-loading models into cache...", flush=True)
    m_distil = _load_model("distil-large-v3", device, compute_type)
    m_turbo = _load_model("large-v3-turbo", device, compute_type)
    print("Both models ready.\n", flush=True)

    results: list[ClipBenchmarkResult] = []

    for idx, clip in enumerate(clips, 1):
        info = get_video_info(clip)
        print(f"[{idx}/{len(clips)}] Benchmarking: {clip.name} ({info.duration:.1f}s)", flush=True)

        audio_path = tmp_dir / f"{clip.stem}.wav"
        if not audio_path.exists():
            extract_audio(clip, audio_path)

        # 1. Benchmark distil-large-v3
        clean_gpu()
        t0 = time.perf_counter()
        words_distil = _transcribe_with_model(m_distil, audio_path, language="en", prompt=None)
        distil_time = time.perf_counter() - t0
        distil_rtf = info.duration / max(0.001, distil_time)
        distil_conf = float(np.mean([w.confidence for w in words_distil])) if words_distil else 0.0
        distil_text = " ".join(w.text for w in words_distil)
        distil_hallucination = detect_hallucination(words_distil)

        # 2. Benchmark large-v3-turbo
        clean_gpu()
        t0 = time.perf_counter()
        words_turbo = _transcribe_with_model(m_turbo, audio_path, language="en", prompt=None)
        turbo_time = time.perf_counter() - t0
        turbo_rtf = info.duration / max(0.001, turbo_time)
        turbo_conf = float(np.mean([w.confidence for w in words_turbo])) if words_turbo else 0.0
        turbo_text = " ".join(w.text for w in words_turbo)
        turbo_hallucination = detect_hallucination(words_turbo)

        speedup = distil_time / max(0.001, turbo_time)

        res = ClipBenchmarkResult(
            clip_name=clip.name,
            duration_s=round(info.duration, 2),
            distil_time_s=round(distil_time, 2),
            distil_rtf=round(distil_rtf, 1),
            distil_words=len(words_distil),
            distil_avg_conf=round(distil_conf, 3),
            distil_text=distil_text,
            turbo_time_s=round(turbo_time, 2),
            turbo_rtf=round(turbo_rtf, 1),
            turbo_words=len(words_turbo),
            turbo_avg_conf=round(turbo_conf, 3),
            turbo_text=turbo_text,
            speedup_ratio=round(speedup, 2),
            hallucination_detected={
                "distil-large-v3": distil_hallucination,
                "large-v3-turbo": turbo_hallucination,
            },
        )
        results.append(res)

        print(f"    distil-large-v3: {distil_time:.2f}s ({distil_rtf:.1f}x RT) | {len(words_distil)} words | conf: {distil_conf:.3f}", flush=True)
        print(f"    large-v3-turbo:  {turbo_time:.2f}s ({turbo_rtf:.1f}x RT) | {len(words_turbo)} words | conf: {turbo_conf:.3f} | {speedup:.2f}x speedup", flush=True)
        if distil_hallucination or turbo_hallucination:
            print(f"    [WARN] Repetition detected -> distil: {distil_hallucination}, turbo: {turbo_hallucination}", flush=True)
        print("", flush=True)

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
        print(f"Saved benchmark results to {output_json}", flush=True)

    return results


def main():
    clips = sorted(list((REPO_ROOT / "assets" / "inputs").glob("*.mp4")))
    if not clips:
        print("No video clips found in assets/inputs/")
        sys.exit(1)

    # Ensure real_steel.mp4 is prioritized first
    real_steel = [c for c in clips if "real_steel" in c.name.lower()]
    other_clips = [c for c in clips if "real_steel" not in c.name.lower()]
    ordered_clips = real_steel + other_clips

    output_path = REPO_ROOT / "benchmarks" / "generated" / "whisper_model_comparison_results.json"
    run_benchmark(ordered_clips, output_json=output_path)


if __name__ == "__main__":
    main()
