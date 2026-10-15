"""Evaluation-only benchmark comparing Faster-Whisper (production) vs ARK-ASR 0.6B.

Hardware target: RTX 3050 Laptop GPU (4 GB VRAM, 50W TGP).
Strict GPU isolation: Models are loaded sequentially and unloaded with full VRAM cleanup.
Memory measurement: Process-level NVML memory tracking + PyTorch CUDA statistics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import gc
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

import numpy as np
import pynvml
import torch

try:
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
except Exception:
    pass

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._2_speech.transcription import _ensure_cuda_dlls, _load_model, _transcribe_with_model
from magic_hour_subtitles._2_speech.alignment import align_words
from magic_hour_subtitles.core.models import Word
from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_numeric_words, normalize_transcript_words
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles._2_speech.caption_chunker_v2 import phrase_chunk_words
from magic_hour_subtitles._0_media.ffmpeg import get_video_info


# Default benchmark videos
BENCHMARK_VIDEOS = [
    {
        "id": "bucket_wheel_excavator_01",
        "category": "Technical Narration / Ground Truth",
        "path": "benchmarks/inputs/bucket_wheel_excavator_01.mp4",
        "ground_truth_path": None,
        "ground_truth_text": "Turning this machine off is so insanely expensive that engineers literally leave it running forever. It weighs over fourteen thousand tons and is bigger than most buildings, but it moves so slowly that you could easily outwalk it. The crazy part is, even when there is no work to do, they never hit the off switch. Bringing this massive engine to a full stop and starting it back up burns through so much energy and money that it's actually cheaper to keep it running 365 days a year. That's why the Bagger 293, the largest land vehicle in the world, never sleeps.",
        "key_elements": "Numbers ('fourteen thousand tons', '365'), proper nouns ('Bagger 293'), technical scale, crisp narration",
    },
    {
        "id": "asus_product_tech",
        "category": "Technical / Product Speech",
        "path": "assets/inputs/asus_product_tech.mp4",
        "ground_truth_path": None,
        "key_elements": "Acronyms (ASUS, ROG, OLED, GHz), hardware specs, product tech terminology",
    },
    {
        "id": "tom_holland_social_anxiety_01",
        "category": "Podcast / Fast Conversational Talking Head",
        "path": "assets/inputs/tom_holland_social_anxiety_01.mp4",
        "ground_truth_path": None,
        "key_elements": "Rapid colloquial British speech, conversational fillers, pauses, emotional cadence",
    },
    {
        "id": "podcast_interview_01",
        "category": "Two-Person Interview / Multi-Speaker",
        "path": "benchmarks/inputs/genre_expansion/podcast_interview_01.webm",
        "ground_truth_path": None,
        "key_elements": "Two-person dialogue, turn-taking, room acoustics, proper nouns ('Mumta Ito')",
    },
    {
        "id": "talking_head_explainer_01",
        "category": "Scientific Explainer / Talking Head",
        "path": "benchmarks/inputs/genre_expansion/talking_head_explainer_01.webm",
        "ground_truth_path": None,
        "key_elements": "NASA astrophysics terminology, 'spectral tubes', scientific explainer vocabulary",
    },
    {
        "id": "challenge_ice_bucket_01",
        "category": "Fast Speech / Background Noise & Stunt",
        "path": "benchmarks/inputs/genre_expansion/challenge_ice_bucket_01.webm",
        "ground_truth_path": None,
        "key_elements": "Outdoor acoustics, water splashing, proper nouns ('Matt Damon', 'ALS Association')",
    },
]


import ctypes
from ctypes import wintypes


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_ram_mb() -> float:
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.WorkingSetSize) / (1024.0**2)
    except Exception:
        pass
    return 0.0


class GPUMonitor:
    """Monitors GPU VRAM (NVML) and process RAM every sample_interval seconds."""

    def __init__(self, device_index: int = 0, sample_interval: float = 0.02):
        self.device_index = device_index
        self.sample_interval = sample_interval
        self.running = False
        self.thread: threading.Thread | None = None
        self.peak_nvml_mb = 0.0
        self.start_nvml_mb = 0.0
        self.end_nvml_mb = 0.0
        self.peak_ram_mb = 0.0

    def __enter__(self):
        self.peak_ram_mb = get_process_ram_mb()
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self.start_nvml_mb = float(info.used) / (1024.0**2)
            self.peak_nvml_mb = self.start_nvml_mb
            self.running = True

            def poll():
                while self.running:
                    try:
                        mem = float(pynvml.nvmlDeviceGetMemoryInfo(handle).used) / (1024.0**2)
                        if mem > self.peak_nvml_mb:
                            self.peak_nvml_mb = mem
                    except Exception:
                        pass
                    try:
                        ram = get_process_ram_mb()
                        if ram > self.peak_ram_mb:
                            self.peak_ram_mb = ram
                    except Exception:
                        pass
                    time.sleep(self.sample_interval)

            self.thread = threading.Thread(target=poll, daemon=True)
            self.thread.start()
        except Exception as exc:
            print(f"[GPUMonitor warning] NVML init/poll failed: {exc}", file=sys.stderr)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self.end_nvml_mb = float(info.used) / (1024.0**2)
            if self.end_nvml_mb > self.peak_nvml_mb:
                self.peak_nvml_mb = self.end_nvml_mb
        except Exception:
            pass
        ram = get_process_ram_mb()
        if ram > self.peak_ram_mb:
            self.peak_ram_mb = ram


def cleanup_gpu():
    """Aggressively flushes GPU memory and forces garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    time.sleep(0.5)


def extract_audio_wav(input_path: Path, output_wav_path: Path) -> float:
    """Extract 16kHz mono WAV using ffmpeg and return duration in seconds."""
    from magic_hour_subtitles._0_media.ffmpeg import get_video_info, run_ffmpeg

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav_path),
    )
    video_info = get_video_info(input_path)
    return float(video_info.duration)


def compute_wer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Calculate Word Error Rate (WER) using Levenshtein distance on normalized words."""
    def clean(text: str) -> list[str]:
        # Lowercase, remove punctuation, split into word tokens
        t = re.sub(r"[^\w\s]", "", text.lower())
        return [w for w in t.split() if w]

    ref_words = clean(reference)
    hyp_words = clean(hypothesis)
    n = len(ref_words)
    if n == 0:
        return {"wer": 0.0 if len(hyp_words) == 0 else 1.0, "s": 0, "d": 0, "i": len(hyp_words), "n": 0}

    # Standard dynamic programming matrix for Levenshtein distance
    m = len(hyp_words)
    d = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        d[i, 0] = i
    for j in range(m + 1):
        d[0, j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i, j] = d[i - 1, j - 1]
            else:
                sub = d[i - 1, j - 1] + 1
                ins = d[i, j - 1] + 1
                dele = d[i - 1, j] + 1
                d[i, j] = min(sub, ins, dele)

    total_dist = int(d[n, m])
    wer = float(total_dist) / float(n)
    return {
        "wer": round(wer, 4),
        "wer_percent": round(wer * 100.0, 2),
        "total_edits": total_dist,
        "ref_words": n,
        "hyp_words": m,
    }


# ==============================================================================
# Backend 1: Faster-Whisper (Current Production Configuration)
# ==============================================================================

def run_faster_whisper_benchmark(
    audio_path: Path,
    *,
    speech_timing: bool = False,
    model_size: str = "distil-large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
) -> dict[str, Any]:
    """Executes Faster-Whisper in exact production configuration with GPU monitoring."""
    cleanup_gpu()
    _ensure_cuda_dlls()

    load_start = time.perf_counter()
    with GPUMonitor() as load_mon:
        model = _load_model(model_size, device, compute_type)
    load_time_s = time.perf_counter() - load_start
    load_peak_vram_mb = load_mon.peak_nvml_mb

    timing_options = {"speech_timing": True} if speech_timing else {}
    infer_start = time.perf_counter()
    with GPUMonitor() as infer_mon:
        words = _transcribe_with_model(
            model,
            audio_path,
            language="en",
            prompt=None,
            **timing_options,
        )
    infer_time_s = time.perf_counter() - infer_start
    infer_peak_vram_mb = infer_mon.peak_nvml_mb

    transcript = " ".join(w.text for w in words)

    result = {
        "load_time_s": round(load_time_s, 3),
        "load_peak_vram_mb": round(load_peak_vram_mb, 1),
        "infer_time_s": round(infer_time_s, 3),
        "infer_peak_vram_mb": round(infer_peak_vram_mb, 1),
        "transcript": transcript,
        "word_count": len(words),
        "words": [asdict(w) for w in words],
        "native_timestamps": True,
    }

    # Clear cached model to free GPU completely
    _load_model.cache_clear()
    del model
    cleanup_gpu()
    return result


def _setup_ark_audio_adapter():
    """Provides a soundfile-backed audio loader for ARK-ASR without requiring scipy."""
    import importlib.machinery
    import types
    import numpy as np
    import soundfile as sf

    if "librosa" not in sys.modules:
        m = types.ModuleType("librosa")
        m.__spec__ = importlib.machinery.ModuleSpec("librosa", None)

        def mock_load(path: str, sr: int = 16000, mono: bool = True, offset: float = 0.0, duration: float | None = None):
            data, samplerate = sf.read(str(path))
            if len(data.shape) > 1:
                data = data.mean(axis=1)
            start_sample = int(offset * samplerate)
            if duration is not None:
                end_sample = int((offset + duration) * samplerate)
                data = data[start_sample:end_sample]
            else:
                data = data[start_sample:]
            return np.asarray(data, dtype=np.float32), samplerate

        m.load = mock_load
        sys.modules["librosa"] = m


# ==============================================================================
# Backend 2: ARK-ASR 0.6B (Raw Transcription)
# ==============================================================================

def run_ark_asr_benchmark(
    audio_path: Path,
    audio_duration: float,
    *,
    model_id: str = "Edge0/ARK-ASR-0.6B",
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.float16,
) -> dict[str, Any]:
    """Executes ARK-ASR 0.6B with GPU monitoring and chunk handling for >30s audio."""
    cleanup_gpu()
    _setup_ark_audio_adapter()

    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    load_start = time.perf_counter()
    with GPUMonitor() as load_mon:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
        ).to(device)
        model.eval()
    load_time_s = time.perf_counter() - load_start
    load_peak_vram_mb = load_mon.peak_nvml_mb
    load_peak_torch_mb = float(torch.cuda.max_memory_allocated()) / (1024.0**2) if torch.cuda.is_available() else 0.0

    def build_bad_words_ids(tok):
        eos_ids = tok.eos_token_id
        keep_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
        bad_ids = set(tok.all_special_ids) - keep_ids
        bad_ids.update(
            token_id for token, token_id in tok.get_added_vocab().items()
            if token.startswith("<") and token.endswith(">") and token_id not in keep_ids
        )
        return [[token_id] for token_id in sorted(bad_ids)]

    bad_words_ids = build_bad_words_ids(tokenizer)

    # Audio chunking: Whisper-style audio encoders have a 30s window (30 * 16000 samples)
    # If duration > 30s, chunk the audio into 30s segments
    import soundfile as sf
    import tempfile

    data, samplerate = sf.read(str(audio_path))
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    max_chunk_sec = 30.0
    chunk_samples = int(max_chunk_sec * samplerate)
    total_samples = len(data)

    chunks: list[np.ndarray] = []
    if total_samples <= chunk_samples:
        chunks = [data]
    else:
        for start_idx in range(0, total_samples, chunk_samples):
            end_idx = min(start_idx + chunk_samples, total_samples)
            chunks.append(data[start_idx:end_idx])

    transcripts: list[str] = []
    infer_start = time.perf_counter()
    with GPUMonitor() as infer_mon:
        with tempfile.TemporaryDirectory(prefix="ark_chunks_") as tmp_dir:
            for idx, chunk in enumerate(chunks):
                chunk_file = Path(tmp_dir) / f"chunk_{idx}.wav"
                sf.write(str(chunk_file), chunk, samplerate)

                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "path": str(chunk_file)},
                            {"type": "text", "text": "Please transcribe this audio."},
                        ],
                    }
                ]
                inputs = processor.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    sampling_rate=16000,
                    audio_padding="longest",
                    text_kwargs={"padding": "longest"},
                    audio_max_length=30 * 16000,
                )
                inputs = inputs.to(device)
                if "audios" in inputs:
                    inputs["audios"] = inputs["audios"].to(dtype=torch_dtype)

                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=256,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        bad_words_ids=bad_words_ids,
                    )
                decoded = tokenizer.batch_decode(
                    outputs[:, inputs.input_ids.shape[1]:],
                    skip_special_tokens=True,
                )
                if decoded:
                    text_chunk = decoded[0].strip()
                    if text_chunk:
                        transcripts.append(text_chunk)

    infer_time_s = time.perf_counter() - infer_start
    infer_peak_vram_mb = infer_mon.peak_nvml_mb
    infer_peak_torch_mb = float(torch.cuda.max_memory_allocated()) / (1024.0**2) if torch.cuda.is_available() else 0.0
    infer_peak_torch_reserved_mb = float(torch.cuda.max_memory_reserved()) / (1024.0**2) if torch.cuda.is_available() else 0.0

    full_transcript = " ".join(transcripts)

    result = {
        "load_time_s": round(load_time_s, 3),
        "load_peak_vram_mb": round(load_peak_vram_mb, 1),
        "load_peak_torch_mb": round(load_peak_torch_mb, 1),
        "infer_time_s": round(infer_time_s, 3),
        "infer_peak_vram_mb": round(infer_peak_vram_mb, 1),
        "infer_peak_torch_mb": round(infer_peak_torch_mb, 1),
        "infer_peak_torch_reserved_mb": round(infer_peak_torch_reserved_mb, 1),
        "transcript": full_transcript,
        "chunk_count": len(chunks),
        "native_timestamps": False,
    }

    del model, processor, tokenizer
    cleanup_gpu()
    return result


# ==============================================================================
# Backend 3: Legitimate Forced Alignment Adapter for ARK-ASR
# ==============================================================================

def run_ark_forced_alignment(
    audio_path: Path,
    ark_transcript_text: str,
) -> dict[str, Any]:
    """Runs legitimate forced alignment on ARK-ASR transcript text using Wav2Vec2 CTC.

    Does NOT fabricate preliminary timestamps. Constructs explicit unaligned Word tokens
    and evaluates whether the existing full-transcript CTC aligner can align ARK text.
    """
    cleanup_gpu()

    # Tokenize raw transcript into words
    tokens = [t.strip() for t in ark_transcript_text.split() if t.strip()]
    if not tokens:
        return {
            "success": False,
            "error": "Empty ARK transcript",
            "alignment_time_s": 0.0,
            "words": [],
        }

    # Legitimate unaligned word tokens with explicit provenance
    initial_words = [
        Word(
            text=t,
            start=0.0,
            end=0.0,
            confidence=1.0,
            asr_start=None,
            asr_end=None,
            alignment_source="ark_unaligned",
        )
        for t in tokens
    ]

    align_start = time.perf_counter()
    with GPUMonitor() as mon:
        try:
            aligned_words = align_words(audio_path, initial_words, language="en")
            success = True
            error = None
        except Exception as exc:
            success = False
            error = f"{exc.__class__.__name__}: {exc}"
            aligned_words = []

    align_time_s = time.perf_counter() - align_start
    peak_vram_mb = mon.peak_nvml_mb

    result = {
        "success": success,
        "error": error,
        "alignment_time_s": round(align_time_s, 3),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "aligned_word_count": len(aligned_words),
        "words": [asdict(w) for w in aligned_words] if success else [],
        "mean_confidence": round(float(np.mean([w.alignment_score for w in aligned_words if w.alignment_score is not None])), 3) if aligned_words else 0.0,
    }

    cleanup_gpu()
    return result


# ==============================================================================
# Downstream Contract Compatibility Verification
# ==============================================================================

def test_downstream_contracts(words_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Passes Word tokens through the downstream speech pipeline contracts:

    normalization -> acronym merging -> caption chunking -> creative planning.
    """
    if not words_dicts:
        return {
            "status": "FAILED",
            "reason": "No words provided (empty word list)",
            "normalization_ok": False,
            "chunking_ok": False,
            "creative_planning_ok": False,
        }

    words = [Word(**d) for d in words_dicts]

    # Invariant check: start <= end, non-negative
    invalid_timings = [w for w in words if w.start > w.end or w.start < 0.0]
    if invalid_timings:
        return {
            "status": "FAILED",
            "reason": f"Found {len(invalid_timings)} words with invalid timing (start > end or start < 0)",
            "normalization_ok": False,
            "chunking_ok": False,
            "creative_planning_ok": False,
        }

    # 1. Normalization
    try:
        norm_words = normalize_numeric_words(words)
        norm_words = normalize_transcript_words(norm_words)
        norm_ok = True
        norm_err = None
    except Exception as exc:
        norm_ok = False
        norm_err = str(exc)
        norm_words = words

    # 2. Chunking
    chunking_ok = True
    chunking_err = None
    captions = []
    try:
        captions = chunk_words(norm_words)
        if not captions:
            chunking_ok = False
            chunking_err = "Chunker produced 0 captions from non-empty word list"
        for cap in captions:
            if cap.start > cap.end:
                chunking_ok = False
                chunking_err = f"Caption start > end: {cap.start} > {cap.end}"
                break
    except Exception as exc:
        chunking_ok = False
        chunking_err = str(exc)

    # 3. Caption Analysis & Planning
    planning_ok = True
    planning_err = None
    plans = []
    try:
        if captions:
            from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
            plans = analyze_captions(captions)
            if not plans:
                planning_ok = False
                planning_err = "analyze_captions produced 0 caption plans"
        else:
            planning_ok = False
            planning_err = "Cannot run caption planning with 0 captions"
    except Exception as exc:
        planning_ok = False
        planning_err = str(exc)

    return {
        "status": "PASSED" if (norm_ok and chunking_ok and planning_ok) else "FAILED",
        "normalization_ok": norm_ok,
        "normalization_error": norm_err,
        "chunking_ok": chunking_ok,
        "chunking_error": chunking_err,
        "caption_count": len(captions),
        "creative_planning_ok": planning_ok,
        "creative_planning_error": planning_err,
        "plan_count": len(plans),
    }


# ==============================================================================
# Benchmark Orchestrator
# ==============================================================================

def run_benchmark(video_filter: str | None = None) -> dict[str, Any]:
    output_dir = REPO_ROOT / "benchmarks" / "reports" / "asr_benchmark_data"
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_audio_dir = output_dir / "temp_audio"
    temp_audio_dir.mkdir(parents=True, exist_ok=True)

    videos = BENCHMARK_VIDEOS
    if video_filter:
        videos = [v for v in videos if video_filter.lower() in v["id"].lower()]

    benchmark_results: list[dict[str, Any]] = []

    for idx, video in enumerate(videos, 1):
        vid_id = video["id"]
        vid_path = REPO_ROOT / video["path"]
        print(f"\n=======================================================")
        print(f"[{idx}/{len(videos)}] Benchmarking: {vid_id}")
        print(f"Path: {vid_path}")
        print(f"Category: {video['category']}")
        print(f"=======================================================")

        if not vid_path.is_file():
            print(f"[ERROR] Video file not found: {vid_path}", file=sys.stderr)
            continue

        # Extract 16kHz mono WAV
        audio_wav = temp_audio_dir / f"{vid_id}.wav"
        duration = extract_audio_wav(vid_path, audio_wav)
        print(f"Audio extracted: {audio_wav} (Duration: {duration:.2f}s)")

        # Read ground truth if present
        ground_truth_text = video.get("ground_truth_text")
        if not ground_truth_text and video.get("ground_truth_path"):
            gt_path = REPO_ROOT / video["ground_truth_path"]
            if gt_path.is_file():
                ground_truth_text = gt_path.read_text(encoding="utf-8").strip()

        video_record: dict[str, Any] = {
            "video_id": vid_id,
            "category": video["category"],
            "key_elements": video["key_elements"],
            "duration_s": round(duration, 2),
            "ground_truth": ground_truth_text,
        }

        # ------------------------------------------------------------------
        # 1. Faster-Whisper (Production Baseline)
        # ------------------------------------------------------------------
        print("\n--- Running Faster-Whisper (Production distil-large-v3, FP16) ---")
        fw_res = run_faster_whisper_benchmark(audio_wav, speech_timing=False)
        fw_rtf = round(fw_res["infer_time_s"] / duration, 3)
        fw_throughput = round(duration / fw_res["infer_time_s"], 2) if fw_res["infer_time_s"] > 0 else 0.0
        fw_res["rtf"] = fw_rtf
        fw_res["throughput"] = fw_throughput
        fw_downstream = test_downstream_contracts(fw_res["words"])
        fw_res["downstream_compatibility"] = fw_downstream

        if ground_truth_text:
            fw_res["wer_metrics"] = compute_wer(ground_truth_text, fw_res["transcript"])
            print(f"Faster-Whisper WER: {fw_res['wer_metrics']['wer_percent']}%")

        print(f"Faster-Whisper Time: {fw_res['infer_time_s']}s (RTF: {fw_rtf}x, Throughput: {fw_throughput}x real-time)")
        print(f"Faster-Whisper Peak VRAM: {fw_res['infer_peak_vram_mb']} MB")
        print(f"Faster-Whisper Transcript: {fw_res['transcript'][:120]}...")
        video_record["faster_whisper"] = fw_res

        # ------------------------------------------------------------------
        # 2. Faster-Whisper + Production CTC Alignment (speech_timing=True)
        # ------------------------------------------------------------------
        print("\n--- Running Faster-Whisper + Production CTC Alignment ---")
        fw_align_start = time.perf_counter()
        with GPUMonitor() as fw_align_mon:
            fw_words_aligned = align_words(audio_wav, [Word(**w) for w in fw_res["words"]], language="en")
        fw_align_time_s = time.perf_counter() - fw_align_start
        cleanup_gpu()

        fw_aligned_record = {
            "alignment_time_s": round(fw_align_time_s, 3),
            "total_end_to_end_time_s": round(fw_res["infer_time_s"] + fw_align_time_s, 3),
            "end_to_end_rtf": round((fw_res["infer_time_s"] + fw_align_time_s) / duration, 3),
            "peak_vram_mb": round(fw_align_mon.peak_nvml_mb, 1),
            "words": [asdict(w) for w in fw_words_aligned],
            "downstream_compatibility": test_downstream_contracts([asdict(w) for w in fw_words_aligned]),
        }
        video_record["faster_whisper_production_aligned"] = fw_aligned_record

        # ------------------------------------------------------------------
        # 3. ARK-ASR 0.6B (Raw Transcription)
        # ------------------------------------------------------------------
        print("\n--- Running ARK-ASR 0.6B (Edge0/ARK-ASR-0.6B, FP16) ---")
        ark_res = run_ark_asr_benchmark(audio_wav, duration)
        ark_rtf = round(ark_res["infer_time_s"] / duration, 3)
        ark_throughput = round(duration / ark_res["infer_time_s"], 2) if ark_res["infer_time_s"] > 0 else 0.0
        ark_res["rtf"] = ark_rtf
        ark_res["throughput"] = ark_throughput

        if ground_truth_text:
            ark_res["wer_metrics"] = compute_wer(ground_truth_text, ark_res["transcript"])
            print(f"ARK-ASR 0.6B WER: {ark_res['wer_metrics']['wer_percent']}%")

        print(f"ARK-ASR 0.6B Time: {ark_res['infer_time_s']}s (RTF: {ark_rtf}x, Throughput: {ark_throughput}x real-time)")
        print(f"ARK-ASR 0.6B Peak VRAM (NVML): {ark_res['infer_peak_vram_mb']} MB (PyTorch: {ark_res['infer_peak_torch_mb']} MB)")
        print(f"ARK-ASR 0.6B Transcript: {ark_res['transcript'][:120]}...")
        # Raw ARK has no word timestamps -> downstream caption planning cannot construct timed captions!
        ark_res["downstream_compatibility"] = {
            "status": "FAILED",
            "reason": "ARK-ASR 0.6B emits raw text only without native word timestamps; chunking and creative planning cannot run without word timings.",
            "normalization_ok": False,
            "chunking_ok": False,
            "creative_planning_ok": False,
        }
        video_record["ark_asr_raw"] = ark_res

        # ------------------------------------------------------------------
        # 4. ARK-ASR 0.6B + Forced Alignment Adapter
        # ------------------------------------------------------------------
        print("\n--- Running ARK-ASR 0.6B + Forced Alignment Adapter ---")
        ark_fa_res = run_ark_forced_alignment(audio_wav, ark_res["transcript"])
        ark_total_time = round(ark_res["infer_time_s"] + ark_fa_res["alignment_time_s"], 3)
        ark_total_rtf = round(ark_total_time / duration, 3)
        ark_fa_res["total_end_to_end_time_s"] = ark_total_time
        ark_fa_res["end_to_end_rtf"] = ark_total_rtf

        if ark_fa_res["success"]:
            ark_fa_downstream = test_downstream_contracts(ark_fa_res["words"])
        else:
            ark_fa_downstream = {
                "status": "FAILED",
                "reason": f"Forced alignment failed: {ark_fa_res['error']}",
                "normalization_ok": False,
                "chunking_ok": False,
                "creative_planning_ok": False,
            }
        ark_fa_res["downstream_compatibility"] = ark_fa_downstream

        print(f"ARK + Forced Alignment: Success={ark_fa_res['success']} (Time: {ark_fa_res['alignment_time_s']}s, Total: {ark_total_time}s, Total RTF: {ark_total_rtf}x)")
        if not ark_fa_res["success"]:
            print(f"  Alignment Error: {ark_fa_res['error']}")
        video_record["ark_asr_forced_aligned"] = ark_fa_res

        benchmark_results.append(video_record)

        # Save incremental JSON results
        results_file = output_dir / "asr_benchmark_results.json"
        results_file.write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")

    print(f"\n[DONE] Benchmark complete across {len(benchmark_results)} videos!")
    print(f"Results saved to: {output_dir / 'asr_benchmark_results.json'}")
    return {"results": benchmark_results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Faster-Whisper vs ARK-ASR 0.6B")
    parser.add_argument("--filter", type=str, default=None, help="Filter video by ID substring")
    args = parser.parse_args()
    run_benchmark(args.filter)
