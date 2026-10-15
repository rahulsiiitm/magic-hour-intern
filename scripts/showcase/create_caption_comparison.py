"""Create deterministic, timestamp-aligned visual caption comparison reports.

Each child directory of ``--input-dir`` must contain ``source.mp4`` and may
contain any number of rendered MP4 outputs. Output filenames become system
identifiers (``magic_hour.mp4`` -> ``MAGIC HOUR``); no vendor list is hardcoded.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe


SCHEMA_VERSION = 1
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FACE_MODEL_PATH = REPOSITORY_ROOT / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
DEFAULT_FRAME_COUNT = 10
CAPTION_PRESENCE_THRESHOLD = 0.72
SIGNIFICANT_DURATION_SECONDS = 1.0
MAX_OFFSET_SECONDS = 3.0
MAX_AUTO_OFFSET_SECONDS = 30.0
DISPLAY_LONG_EDGE = 900
COMPETITOR_DISPLAY_LONG_EDGE = 1000
PANEL_PADDING = 28
LABEL_HEIGHT = 54
HEADER_HEIGHT = 118
NEUTRAL_BG = (28, 28, 28)
PANEL_BG = (12, 12, 12)
TEXT_COLOR = (238, 238, 238)
MUTED_COLOR = (180, 180, 180)
COMPETITOR_GRID_SYSTEMS = (
    ("MAGIC HOUR", "magic_hour"),
    ("VEED", "veed"),
    ("OPUSCLIP", "opusclip"),
    ("SUBMAGIC", "submagic"),
)


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    duration_seconds: float
    fps: float
    width: int
    height: int
    frame_count: int
    audio_present: bool


@dataclass(frozen=True)
class Alignment:
    system: str
    offset_seconds: float
    method: str
    confidence: float | None
    status: str
    duration_delta_seconds: float
    notes: list[str]


def system_label(path: Path) -> str:
    """Turn an output filename into a stable display label."""
    label = re.sub(r"[-_]+", " ", path.stem).strip().upper()
    return label or "OUTPUT"


def format_timestamp(seconds: float, *, filename: bool = False) -> str:
    milliseconds = max(0, round(seconds * 1000))
    minutes, remainder = divmod(milliseconds, 60_000)
    secs, millis = divmod(remainder, 1000)
    separator = "-" if filename else ":"
    return f"{minutes:02d}{separator}{secs:02d}{separator if filename else '.'}{millis:03d}"


def _run_ffmpeg(arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
    return subprocess.run(
        [get_ffmpeg_exe(), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        creationflags=creationflags,
    )


def _audio_present(path: Path) -> bool:
    result = _run_ffmpeg(["-i", str(path), "-map", "0:a:0", "-frames:a", "1", "-f", "null", "-"])
    return result.returncode == 0


def probe_video(path: Path) -> VideoMetadata:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    duration = frame_count / fps if fps > 0 else 0.0
    capture.release()
    if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Incomplete video metadata for: {path}")
    return VideoMetadata(
        path=str(path.resolve()), duration_seconds=round(duration, 6), fps=round(fps, 6),
        width=width, height=height, frame_count=frame_count,
        audio_present=_audio_present(path),
    )


def discover_cases(input_dir: Path, selected_video: str | None = None) -> list[Path]:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory not found: {input_dir}")
    cases = [item for item in sorted(input_dir.iterdir(), key=lambda p: p.name.lower())
             if item.is_dir() and (item / "source.mp4").is_file()]
    if selected_video:
        cases = [item for item in cases if item.name == selected_video]
        if not cases:
            raise ValueError(f"Video case not found or missing source.mp4: {selected_video}")
    if not cases:
        raise ValueError(f"No case directories containing source.mp4 found in: {input_dir}")
    return cases


def discover_outputs(case_dir: Path) -> list[Path]:
    preferred_order = {stem: index for index, (_, stem) in enumerate(COMPETITOR_GRID_SYSTEMS)}
    outputs = sorted(
        (path for path in case_dir.glob("*.mp4") if path.name.lower() != "source.mp4"),
        key=lambda path: (
            preferred_order.get(path.stem.lower(), len(preferred_order)),
            path.stem.lower(),
        ),
    )
    labels = [system_label(path) for path in outputs]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Output filenames in {case_dir} produce duplicate display labels: {labels}")
    return outputs


def _decode_audio_envelope(path: Path, sample_hz: int = 50) -> np.ndarray | None:
    """Decode a compact amplitude envelope suitable for constant-offset matching."""
    audio_rate = 4000
    result = _run_ffmpeg([
        "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
        "-ar", str(audio_rate), "-f", "s16le", "-",
    ])
    if result.returncode != 0 or not result.stdout:
        return None
    samples = np.frombuffer(result.stdout, dtype="<i2").astype(np.float32)
    window = audio_rate // sample_hz
    samples = samples[: len(samples) - len(samples) % window]
    if samples.size < window * sample_hz:
        return None
    envelope = np.sqrt(np.mean(samples.reshape(-1, window) ** 2, axis=1))
    envelope -= float(np.mean(envelope))
    std = float(np.std(envelope))
    return envelope / std if std > 1e-6 else None


def _lagged_correlation(reference: np.ndarray, candidate: np.ndarray, lag: int) -> float:
    # Positive lag means the matching candidate content occurs later.
    if lag >= 0:
        a, b = reference[: min(len(reference), len(candidate) - lag)], candidate[lag:]
    else:
        a, b = reference[-lag:], candidate[: min(len(candidate), len(reference) + lag)]
    length = min(len(a), len(b))
    if length < 100:
        return -1.0
    a, b = a[:length], b[:length]
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-9 else -1.0


def align_audio(
    source: Path,
    output: Path,
    *,
    sample_hz: int = 50,
    max_offset_seconds: float = MAX_OFFSET_SECONDS,
) -> tuple[float, float] | None:
    reference = _decode_audio_envelope(source, sample_hz)
    candidate = _decode_audio_envelope(output, sample_hz)
    if reference is None or candidate is None:
        return None
    max_lag = round(max_offset_seconds * sample_hz)
    correlations = [
        (_lagged_correlation(reference, candidate, lag), lag)
        for lag in range(-max_lag, max_lag + 1)
    ]
    confidence, lag = max(correlations)
    if confidence < 0.35:
        return None
    return lag / sample_hz, confidence


@lru_cache(maxsize=128)
def read_frame(path: Path, timestamp: float) -> np.ndarray | None:
    """Extract one frame on FFmpeg's presentation timeline (safe for VFR video)."""
    capture = cv2.VideoCapture(str(path))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.release()
    result = _run_ffmpeg([
        "-v", "error", "-ss", f"{max(0.0, timestamp):.6f}", "-i", str(path),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ])
    expected = width * height * 3
    if result.returncode != 0 or len(result.stdout) < expected:
        return None
    return np.frombuffer(result.stdout[:expected], dtype=np.uint8).reshape(height, width, 3).copy()


def sample_video_frames(
    path: Path, metadata: VideoMetadata, sample_hz: int = 4, long_side: int = 480,
) -> dict[float, np.ndarray]:
    """Decode a low-resolution, presentation-time sample stream in one pass."""
    scale = min(1.0, long_side / max(metadata.width, metadata.height))
    width = max(2, round(metadata.width * scale / 2) * 2)
    height = max(2, round(metadata.height * scale / 2) * 2)
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
    process = subprocess.Popen(
        [get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vf", f"fps={sample_hz},scale={width}:{height}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=creationflags,
    )
    if process.stdout is None:
        return {}
    frame_size = width * height * 3
    result: dict[float, np.ndarray] = {}
    index = 0
    while True:
        data = process.stdout.read(frame_size)
        if len(data) != frame_size:
            break
        result[round(index / sample_hz, 4)] = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy()
        index += 1
    stderr = process.stderr.read() if process.stderr is not None else b""
    return_code = process.wait()
    if return_code != 0:
        raise ValueError(f"FFmpeg sampling failed for {path}: {stderr.decode(errors='ignore').strip()}")
    return result


def _sampled_frame(frames: dict[float, np.ndarray], timestamp: float, sample_hz: int = 4) -> np.ndarray | None:
    return frames.get(round(max(0.0, timestamp) * sample_hz) / sample_hz)


def sample_video_signatures(
    path: Path, metadata: VideoMetadata, sample_hz: int = 25, long_side: int = 160,
) -> dict[float, np.ndarray]:
    """Stream compact visual signatures without retaining decoded frames."""
    scale = min(1.0, long_side / max(metadata.width, metadata.height))
    width = max(2, round(metadata.width * scale / 2) * 2)
    height = max(2, round(metadata.height * scale / 2) * 2)
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
    process = subprocess.Popen(
        [get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vf", f"fps={sample_hz},scale={width}:{height}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=creationflags,
    )
    if process.stdout is None:
        return {}
    frame_size = width * height * 3
    signatures: dict[float, np.ndarray] = {}
    index = 0
    while True:
        data = process.stdout.read(frame_size)
        if len(data) != frame_size:
            break
        frame = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        signatures[round(index / sample_hz, 4)] = _visual_signature(frame)
        index += 1
    stderr = process.stderr.read() if process.stderr is not None else b""
    return_code = process.wait()
    if return_code != 0:
        raise ValueError(f"FFmpeg signature sampling failed for {path}: {stderr.decode(errors='ignore').strip()}")
    return signatures


def _visual_signature(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    active_rows = np.mean(gray > 14, axis=1) >= 0.12
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, active in enumerate([*active_rows, False]):
        if active and start is None:
            start = index
        elif not active and start is not None:
            runs.append((start, index))
            start = None
    if runs:
        top, bottom = max(runs, key=lambda run: run[1] - run[0])
        if bottom - top >= gray.shape[0] * 0.15:
            gray = gray[top:bottom]
    small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= float(np.mean(small))
    norm = float(np.linalg.norm(small))
    return small.ravel() / norm if norm > 1e-6 else small.ravel()


def align_visual(
    source: Path, output: Path, duration: float,
    source_meta: VideoMetadata, output_meta: VideoMetadata,
    *, max_offset_seconds: float = MAX_OFFSET_SECONDS,
) -> tuple[float, float] | None:
    """Estimate a constant offset from low-resolution presentation-time samples."""
    sample_hz = 25
    reference_signatures = sample_video_signatures(source, source_meta, sample_hz)
    output_signatures = sample_video_signatures(output, output_meta, sample_hz)
    reference_times = np.linspace(max(1.0, duration * 0.05), max(1.0, duration * 0.95), 24)
    reference = [
        (float(timestamp), signature)
        for timestamp in reference_times
        if (signature := reference_signatures.get(round(max(0.0, float(timestamp)) * sample_hz) / sample_hz)) is not None
    ]
    if len(reference) < 4:
        return None
    scores: list[tuple[float, float]] = []
    for offset in np.arange(-max_offset_seconds, max_offset_seconds + 0.001, 1 / sample_hz):
        matches = []
        for timestamp, signature in reference:
            output_signature = output_signatures.get(
                round(max(0.0, timestamp + float(offset)) * sample_hz) / sample_hz
            )
            if output_signature is not None:
                matches.append(float(np.dot(signature, output_signature)))
        if len(matches) >= 4:
            scores.append((float(np.median(matches)), float(offset)))
    if not scores:
        return None
    confidence, offset = max(scores)
    return (round(offset, 3), confidence) if confidence >= 0.45 else None


def determine_alignment(
    source: Path, output: Path, source_meta: VideoMetadata, output_meta: VideoMetadata,
) -> Alignment:
    notes: list[str] = []
    duration_delta = output_meta.duration_seconds - source_meta.duration_seconds
    significant_limit = max(SIGNIFICANT_DURATION_SECONDS, source_meta.duration_seconds * 0.01)
    # A trimmed screen recording can have a real offset larger than the normal
    # search window. Use the duration mismatch as bounded evidence to widen the
    # search instead of silently falling back to an unverified zero offset.
    max_offset_seconds = min(
        MAX_AUTO_OFFSET_SECONDS,
        max(MAX_OFFSET_SECONDS, abs(duration_delta) + 1.0),
    )
    if abs(duration_delta) > significant_limit:
        notes.append(
            f"Duration differs by {duration_delta:+.3f}s, exceeding the {significant_limit:.3f}s threshold."
        )
    match = (
        align_audio(source, output, max_offset_seconds=max_offset_seconds)
        if source_meta.audio_present and output_meta.audio_present
        else None
    )
    if match:
        offset, confidence = match
        method = "audio_envelope_cross_correlation"
    else:
        match = align_visual(
            source, output, min(source_meta.duration_seconds, output_meta.duration_seconds),
            source_meta, output_meta, max_offset_seconds=max_offset_seconds,
        )
        if match:
            offset, confidence = match
            method = "visual_content_band_similarity"
            notes.append("Audio alignment was unavailable or inconclusive; visual fallback used.")
        else:
            offset, confidence, method = 0.0, None, "unresolved_assumed_zero"
            notes.append("No reliable constant offset was detected; zero offset is explicit and unverified.")
    if abs(offset) < 0.5 / max(source_meta.fps, output_meta.fps):
        offset = 0.0
    status = "warning" if notes or abs(duration_delta) > significant_limit else "aligned"
    return Alignment(
        system=system_label(output), offset_seconds=round(offset, 4), method=method,
        confidence=round(confidence, 4) if confidence is not None else None,
        status=status, duration_delta_seconds=round(duration_delta, 4), notes=notes,
    )


def _edge_density(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.Canny(gray, 80, 180) > 0))


@lru_cache(maxsize=8)
def _face_detector(width: int, height: int):
    if not FACE_MODEL_PATH.is_file():
        raise ValueError(
            f"YuNet face detector model is missing: {FACE_MODEL_PATH}. "
            "Restore the repository model asset before using automatic selection."
        )
    if not hasattr(cv2, "FaceDetectorYN"):
        raise ValueError(
            "The installed OpenCV build does not provide FaceDetectorYN. "
            "Install the project dependencies from pyproject.toml."
        )
    return cv2.FaceDetectorYN.create(
        str(FACE_MODEL_PATH), "", (width, height), 0.60, 0.3, 5000,
    )


def _detect_faces(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    detector = _face_detector(width, height)
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    # Reject tiny UI avatars/icons that YuNet can classify as faces. A benchmark
    # subject face must occupy a meaningful portion of the source composition.
    minimum_area = width * height * 0.001
    return faces[(faces[:, 2] * faces[:, 3]) >= minimum_area]


def _face_count(frame: np.ndarray) -> int:
    return int(len(_detect_faces(frame)))


def _spatial_face_reasons(frame: np.ndarray, previous: np.ndarray | None = None) -> tuple[list[str], int]:
    faces = _detect_faces(frame)
    count = int(len(faces))
    if count == 0:
        return [], 0
    reasons: list[str] = []
    if count >= 2:
        reasons.append("multiple_faces")
    centers = (faces[:, 0] + faces[:, 2] / 2) / frame.shape[1]
    primary = float(centers[np.argmax(faces[:, 2] * faces[:, 3])])
    if primary <= 0.38:
        reasons.append("face_left")
    elif primary >= 0.62:
        reasons.append("face_right")
    else:
        reasons.append("central_subject_occupancy")
    if previous is not None:
        previous_faces = _detect_faces(previous)
        if len(previous_faces):
            previous_centers = (previous_faces[:, 0] + previous_faces[:, 2] / 2) / previous.shape[1]
            previous_primary = float(previous_centers[np.argmax(previous_faces[:, 2] * previous_faces[:, 3])])
            if abs(primary - previous_primary) >= 0.08:
                reasons.append("subject_movement")
    return reasons, count


def _caption_like_score(frame: np.ndarray) -> float:
    """Heuristic for compact high-contrast glyph regions; used only for selection."""
    height, width = frame.shape[:2]
    frame = frame[round(height * 0.15):round(height * 0.85), round(width * 0.06):round(width * 0.94)]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 720 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    mask = (gradient > 65).astype(np.uint8) * 255
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    count = 0
    for _, _, width, height in map(lambda c: cv2.boundingRect(c), cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]):
        if 8 <= width <= gray.shape[1] * 0.8 and 3 <= height <= gray.shape[0] * 0.15 and width * height >= 20:
            count += 1
    return min(1.0, count / 12.0)


def _overlay_edge_mask(
    source: np.ndarray, rendered: np.ndarray,
) -> tuple[np.ndarray, int, int, int, int] | None:
    """Return novel rendered edges within the fitted source-content region."""
    source_height, source_width = source.shape[:2]
    output_height, output_width = rendered.shape[:2]
    scale = min(output_width / source_width, output_height / source_height)
    fitted_width, fitted_height = round(source_width * scale), round(source_height * scale)
    fitted = cv2.resize(source, (fitted_width, fitted_height), interpolation=cv2.INTER_AREA)
    x = (output_width - fitted_width) // 2
    y = (output_height - fitted_height) // 2
    actual = rendered[y:y + fitted_height, x:x + fitted_width]
    if actual.shape != fitted.shape:
        return None
    fitted_gray = cv2.cvtColor(fitted, cv2.COLOR_BGR2GRAY)
    actual_gray = cv2.cvtColor(actual, cv2.COLOR_BGR2GRAY)
    reference_edges = cv2.Canny(fitted_gray, 70, 170)
    rendered_edges = cv2.Canny(actual_gray, 70, 170)
    nearby_reference = cv2.dilate(reference_edges, np.ones((5, 5), np.uint8))
    mask = cv2.bitwise_and(rendered_edges, cv2.bitwise_not(nearby_reference))
    margin_x, margin_y = max(2, fitted_width // 50), max(2, fitted_height // 50)
    mask[:margin_y] = 0
    mask[-margin_y:] = 0
    mask[:, :margin_x] = 0
    mask[:, -margin_x:] = 0
    return mask, x, y, fitted_width, fitted_height


def _overlay_difference_score(source: np.ndarray, rendered: np.ndarray) -> float | None:
    """Estimate added overlay area after fitting the original into the export.

    Returns ``None`` when the export appears to use a materially different crop
    or composition, in which case selection falls back to the text heuristic.
    """
    result = _overlay_edge_mask(source, rendered)
    if result is None:
        return None
    mask, _, _, _, _ = result
    changed_ratio = float(np.mean(mask > 0))
    if changed_ratio > 0.12:
        return None
    return min(1.0, changed_ratio / 0.006)


def _frame_difference(first: np.ndarray, second: np.ndarray) -> float:
    a = cv2.resize(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.cvtColor(second, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.absdiff(a, b)) / 255.0)


def score_candidate(
    source_frames: dict[float, np.ndarray], output_frames: dict[str, dict[float, np.ndarray]],
    outputs: list[Path], alignments: dict[str, Alignment], timestamp: float,
) -> dict[str, Any] | None:
    frame = _sampled_frame(source_frames, timestamp)
    before = _sampled_frame(source_frames, timestamp - 0.25)
    if frame is None or before is None:
        return None
    brightness = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) / 255.0)
    if brightness < 0.035:
        return None
    detail = _edge_density(frame)
    composition_change = _frame_difference(before, frame)
    spatial_reasons, face_count = _spatial_face_reasons(frame, before)
    caption_scores: list[float] = []
    stability_scores: list[float] = []
    for output in outputs:
        offset = alignments[output.name].offset_seconds
        cached = output_frames[output.name]
        current = _sampled_frame(cached, timestamp + offset)
        earlier = _sampled_frame(cached, timestamp + offset - 0.25)
        later = _sampled_frame(cached, timestamp + offset + 0.25)
        if current is None:
            continue
        overlay_score = _overlay_difference_score(frame, current)
        heuristic_score = _caption_like_score(current)
        caption_scores.append(overlay_score if overlay_score is not None else heuristic_score)
        if earlier is not None and later is not None:
            stability_scores.append(1.0 - min(1.0, (_frame_difference(earlier, current) + _frame_difference(current, later)) / 0.18))
    if not caption_scores or max(caption_scores) < CAPTION_PRESENCE_THRESHOLD:
        return None
    caption_score = float(np.mean(caption_scores))
    stability = float(np.mean(stability_scores)) if stability_scores else 0.5
    score = caption_score * 2.0 + stability * 0.7 + min(detail / 0.12, 1.0) * 0.8
    score += min(composition_change / 0.15, 1.0)
    score += min(face_count, 2) * 0.35
    if "face_left" in spatial_reasons or "face_right" in spatial_reasons:
        score += 1.2
    if "multiple_faces" in spatial_reasons:
        score += 1.4
    if "central_subject_occupancy" in spatial_reasons:
        score += 0.8
    if "subject_movement" in spatial_reasons:
        score += 0.8
    reasons = ["caption_present", "stable_caption_state"]
    reasons.extend(spatial_reasons)
    if detail >= 0.08:
        reasons.append("visually_crowded")
    if composition_change >= 0.08:
        reasons.append("composition_change")
    return {"timestamp": round(timestamp, 3), "score": score, "selection_reason": reasons}


def select_timestamps(
    source: Path, outputs: list[Path], alignments: dict[str, Alignment], duration: float, count: int,
    source_meta: VideoMetadata, output_meta: dict[str, VideoMetadata],
) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("--frames must be at least 1")
    start, end = min(1.0, duration * 0.05), max(0.0, duration - min(1.0, duration * 0.05))
    raw_step = max(0.5, duration / max(count * 10, 1))
    sample_step = max(0.5, round(raw_step * 4) / 4)
    sample_times = [round(float(value) * 4) / 4 for value in np.arange(start, end, sample_step)]
    source_frames = sample_video_frames(source, source_meta)
    output_frames = {path.name: sample_video_frames(path, output_meta[path.name]) for path in outputs}
    candidates = []
    for timestamp in sample_times:
        candidate = score_candidate(source_frames, output_frames, outputs, alignments, timestamp)
        if candidate:
            candidates.append(candidate)
    if not candidates:
        raise ValueError("Automatic selection found no stable caption-bearing frames; provide manual timestamps.")
    # First cover distinct spatial-placement challenges, then fill by score.
    selected: list[dict[str, Any]] = []
    minimum_gap = max(1.0, duration / max(count * 2.2, 1))
    placement_priorities = (
        "multiple_faces", "face_left", "face_right", "central_subject_occupancy",
        "subject_movement", "composition_change", "visually_crowded",
    )
    ranked = sorted(candidates, key=lambda item: (-item["score"], item["timestamp"]))
    for reason in placement_priorities:
        candidate = next((
            item for item in ranked
            if reason in item["selection_reason"]
            and all(abs(item["timestamp"] - chosen["timestamp"]) >= minimum_gap for chosen in selected)
        ), None)
        if candidate is not None:
            selected.append(candidate)
            if len(selected) == count:
                break
    for candidate in ranked:
        if candidate in selected:
            continue
        if all(abs(candidate["timestamp"] - item["timestamp"]) >= minimum_gap for item in selected):
            selected.append(candidate)
            if len(selected) == count:
                break
    if len(selected) < count:
        for candidate in ranked:
            if candidate not in selected:
                selected.append(candidate)
                if len(selected) == count:
                    break
    return sorted(selected, key=lambda item: item["timestamp"])


def _fit_frame(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_height, target_width, 3), PANEL_BG, dtype=np.uint8)
    x = (target_width - resized.shape[1]) // 2
    y = (target_height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def _put_text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float, color: tuple[int, int, int] = TEXT_COLOR, thickness: int = 2) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_comparison(
    case_name: str, index: int, total: int, timestamp: float,
    videos: list[tuple[str, Path]], alignments: dict[str, Alignment], output_path: Path,
) -> None:
    frames: list[tuple[str, np.ndarray]] = []
    for label, path in videos:
        offset = 0.0 if label == "ORIGINAL" else alignments[path.name].offset_seconds
        frame = read_frame(path, timestamp + offset)
        if frame is None:
            raise ValueError(f"Could not extract {label} at aligned time {timestamp + offset:.3f}s")
        frames.append((label, frame))
    portrait = sum(frame.shape[0] > frame.shape[1] for _, frame in frames) >= len(frames) / 2
    cell_height = DISPLAY_LONG_EDGE if portrait else round(DISPLAY_LONG_EDGE * 0.62)
    cell_width = round(cell_height * (9 / 16 if portrait else 16 / 9))
    # Keep readable cells: at most three columns, with Original alone when five panels exist.
    columns = min(3, len(frames))
    rows = math.ceil(len(frames) / columns)
    if len(frames) == 5:
        columns, rows = 2, 3
    width = PANEL_PADDING + columns * (cell_width + PANEL_PADDING)
    height = HEADER_HEIGHT + rows * (LABEL_HEIGHT + cell_height + PANEL_PADDING)
    canvas = np.full((height, width, 3), NEUTRAL_BG, dtype=np.uint8)
    _put_text(canvas, case_name.replace("_", " ").upper(), (PANEL_PADDING, 40), 0.9)
    _put_text(canvas, f"Timestamp: {format_timestamp(timestamp)}    Benchmark Frame: {index:02d}/{total:02d}", (PANEL_PADDING, 82), 0.68, MUTED_COLOR, 1)
    for position, (label, frame) in enumerate(frames):
        row, column = divmod(position, columns)
        if len(frames) == 5 and position == 0:
            column = 0
        x = PANEL_PADDING + column * (cell_width + PANEL_PADDING)
        y = HEADER_HEIGHT + row * (LABEL_HEIGHT + cell_height + PANEL_PADDING)
        _put_text(canvas, label, (x, y + 34), 0.72, TEXT_COLOR, 2)
        canvas[y + LABEL_HEIGHT:y + LABEL_HEIGHT + cell_height, x:x + cell_width] = _fit_frame(frame, cell_width, cell_height)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 4]):
        raise ValueError(f"Could not write comparison image: {output_path}")


def render_competitor_grid(
    case_name: str, index: int, total: int, timestamp: float,
    outputs: list[Path], alignments: dict[str, Alignment], output_path: Path,
) -> None:
    """Render the explicit, filename-driven 2x2 proposal comparison."""
    by_stem = {path.stem.lower(): path for path in outputs}
    panels: list[tuple[str, np.ndarray | None]] = []
    for label, stem in COMPETITOR_GRID_SYSTEMS:
        path = by_stem.get(stem)
        frame = None
        if path is not None:
            frame = read_frame(path, timestamp + alignments[path.name].offset_seconds)
            if frame is None:
                raise ValueError(f"Could not extract {label} at its aligned benchmark timestamp.")
        panels.append((label, frame))
    available = [frame for _, frame in panels if frame is not None]
    portrait = bool(available) and sum(frame.shape[0] > frame.shape[1] for frame in available) >= len(available) / 2
    cell_height = COMPETITOR_DISPLAY_LONG_EDGE if portrait else round(COMPETITOR_DISPLAY_LONG_EDGE * 0.62)
    cell_width = round(cell_height * (9 / 16 if portrait else 16 / 9))
    width = PANEL_PADDING + 2 * (cell_width + PANEL_PADDING)
    height = HEADER_HEIGHT + 2 * (LABEL_HEIGHT + cell_height + PANEL_PADDING)
    canvas = np.full((height, width, 3), NEUTRAL_BG, dtype=np.uint8)
    _put_text(canvas, case_name.replace("_", " ").upper(), (PANEL_PADDING, 40), 0.9)
    _put_text(canvas, f"Timestamp: {format_timestamp(timestamp)}    Benchmark Frame: {index:02d}/{total:02d}", (PANEL_PADDING, 82), 0.68, MUTED_COLOR, 1)
    for position, (label, frame) in enumerate(panels):
        row, column = divmod(position, 2)
        x = PANEL_PADDING + column * (cell_width + PANEL_PADDING)
        y = HEADER_HEIGHT + row * (LABEL_HEIGHT + cell_height + PANEL_PADDING)
        _put_text(canvas, label, (x, y + 34), 0.72)
        if frame is None:
            panel = np.full((cell_height, cell_width, 3), PANEL_BG, dtype=np.uint8)
            text = "NOT PROVIDED"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0]
            _put_text(panel, text, ((cell_width - text_size[0]) // 2, (cell_height + text_size[1]) // 2), 0.72, MUTED_COLOR, 2)
        else:
            panel = _fit_frame(frame, cell_width, cell_height)
        canvas[y + LABEL_HEIGHT:y + LABEL_HEIGHT + cell_height, x:x + cell_width] = panel
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 4]):
        raise ValueError(f"Could not write competitor comparison image: {output_path}")


def _source_observations(frame: np.ndarray, previous: np.ndarray | None) -> list[str]:
    reasons, _ = _spatial_face_reasons(frame, previous)
    observations: list[str] = []
    if "multiple_faces" in reasons:
        observations.append("Multiple faces are visible in the source frame.")
    if "face_left" in reasons:
        observations.append("The primary detected face occupies the left side of the source frame.")
    elif "face_right" in reasons:
        observations.append("The primary detected face occupies the right side of the source frame.")
    elif "central_subject_occupancy" in reasons:
        observations.append("The primary detected face occupies the central region of the source frame.")
    if "subject_movement" in reasons:
        observations.append("The primary detected face changes horizontal position near this moment.")
    if previous is not None and _frame_difference(previous, frame) >= 0.08:
        observations.append("The source composition changes substantially near this moment.")
    if _edge_density(frame) >= 0.08:
        observations.append("The source frame contains high visual-edge density.")
    return observations


def _caption_region_observation(label: str, source: np.ndarray, rendered: np.ndarray) -> str | None:
    result = _overlay_edge_mask(source, rendered)
    if result is None or (_overlay_difference_score(source, rendered) or 0.0) < CAPTION_PRESENCE_THRESHOLD:
        return None
    mask, _, _, width, height = result
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, max(9, width // 40)), np.uint8))
    contours = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    boxes = [cv2.boundingRect(contour) for contour in contours]
    boxes = [box for box in boxes if box[2] * box[3] >= width * height * 0.0001]
    if not boxes:
        return None
    x, y, box_width, box_height = max(boxes, key=lambda box: box[2] * box[3])
    center_x = (x + box_width / 2) / width
    center_y = (y + box_height / 2) / height
    horizontal = "left" if center_x < 0.38 else "right" if center_x > 0.62 else "center"
    vertical = "upper" if center_y < 0.38 else "lower" if center_y > 0.68 else "middle"
    return f"{label} detected caption overlay is concentrated in the {vertical}-{horizontal} region."


def _configured_observations(configured: Any, timestamp: float) -> list[str]:
    if not isinstance(configured, dict):
        return []
    observation_map = configured.get("observations", {})
    if not isinstance(observation_map, dict):
        raise ValueError("Per-video 'observations' must be an object keyed by timestamp.")
    for key, value in observation_map.items():
        try:
            matches = abs(float(key) - timestamp) <= 0.0005
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Observation timestamp key must be numeric: {key!r}") from exc
        if matches:
            if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
                raise ValueError(f"Observations for timestamp {key} must be a list of non-empty strings.")
            return [item.strip() for item in value]
    return []


def create_contact_sheets(
    image_paths: list[Path], case_output: Path, per_page: int = 4, prefix: str = "contact_sheet",
) -> list[Path]:
    pages: list[Path] = []
    for page_index in range(0, len(image_paths), per_page):
        images = [cv2.imread(str(path)) for path in image_paths[page_index:page_index + per_page]]
        images = [image for image in images if image is not None]
        if not images:
            continue
        target_width = 1400
        scaled = [cv2.resize(image, (target_width, round(image.shape[0] * target_width / image.shape[1])), interpolation=cv2.INTER_AREA) for image in images]
        gap = 22
        sheet = np.full((sum(image.shape[0] for image in scaled) + gap * (len(scaled) + 1), target_width + gap * 2, 3), NEUTRAL_BG, np.uint8)
        y = gap
        for image in scaled:
            sheet[y:y + image.shape[0], gap:gap + target_width] = image
            y += image.shape[0] + gap
        name = f"{prefix}.png" if len(image_paths) <= per_page else f"{prefix}_{len(pages) + 1:02d}.png"
        path = case_output / name
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_PNG_COMPRESSION, 4])
        pages.append(path)
    return pages


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read benchmark config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Benchmark config must be a JSON object keyed by video name.")
    return payload


def _manual_selections(values: Iterable[float], duration: float) -> list[dict[str, Any]]:
    selections = []
    for value in values:
        timestamp = float(value)
        if timestamp < 0 or timestamp >= duration:
            raise ValueError(f"Manual timestamp {timestamp} is outside source duration 0-{duration:.3f}s")
        selections.append({"timestamp": timestamp, "selection_reason": ["manual_override"]})
    if not selections:
        raise ValueError("Manual timestamp list cannot be empty.")
    return selections


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def render_html(output_dir: Path, cases: list[dict[str, Any]], alignment_report: dict[str, Any]) -> None:
    sections = []
    for case in cases:
        name = html.escape(case["video"])
        metadata = alignment_report["videos"][case["video"]]
        rows = "".join(
            f"<tr><td>{html.escape(item['system'])}</td><td>{item['metadata']['duration_seconds']:.3f}s</td>"
            f"<td>{item['metadata']['fps']:.3f}</td><td>{item['metadata']['width']}x{item['metadata']['height']}</td>"
            f"<td>{item['metadata']['frame_count']}</td><td>{item['alignment']['offset_seconds']:+.3f}s</td>"
            f"<td>{html.escape(item['alignment']['method'])}</td><td>{html.escape(item['alignment']['status'])}</td></tr>"
            for item in metadata["outputs"]
        )
        moment_parts = []
        for frame in case["frames"]:
            timestamp = html.escape(frame["timestamp_display"])
            full_image = html.escape(frame["comparison_image"])
            competitor_image = html.escape(frame["competitor_comparison_image"])
            observations = "".join(
                f"<li>{html.escape(observation)}</li>" for observation in frame["observations"]
            )
            moment_parts.append(
                f"<article><h3>{timestamp}</h3>"
                f"<h4>Original + all available outputs</h4>"
                f"<a href=\"{full_image}\"><img loading=\"lazy\" src=\"{full_image}\" alt=\"{name} full comparison at {timestamp}\"></a>"
                f"<h4>Competitor placement grid</h4>"
                f"<a href=\"{competitor_image}\"><img loading=\"lazy\" src=\"{competitor_image}\" alt=\"{name} competitor comparison at {timestamp}\"></a>"
                f"<div class=\"observations\"><h4>Observable facts</h4><ul>{observations}</ul></div>"
                f"<p class=\"selection\">Selection signals: {html.escape(', '.join(frame['selection_reason']))}</p></article>"
            )
        moments = "".join(moment_parts)
        sections.append(f"<section><h2>{name}</h2><p>Source: {metadata['source']['duration_seconds']:.3f}s, {metadata['source']['fps']:.3f} FPS, {metadata['source']['width']}x{metadata['source']['height']}</p><table><thead><tr><th>System</th><th>Duration</th><th>FPS</th><th>Resolution</th><th>Frames</th><th>Offset</th><th>Method</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table>{moments}</section>")
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Caption visual benchmark</title><style>
body{{background:#171717;color:#eee;font:16px system-ui,sans-serif;margin:0 auto;max-width:1500px;padding:28px}}h1,h2,h3,h4{{font-weight:600}}section{{margin:42px 0}}table{{border-collapse:collapse;width:100%;margin:18px 0 32px}}th,td{{border:1px solid #444;padding:9px;text-align:left}}th{{background:#292929}}article{{border-top:1px solid #3d3d3d;margin:42px 0;padding-top:20px}}article img{{display:block;max-width:100%;height:auto;border:1px solid #444;margin-bottom:24px}}a{{color:#b9d8ff}}p{{color:#bbb}}.observations{{background:#222;border-left:3px solid #777;padding:10px 18px;margin-top:20px}}.observations h4{{margin:4px 0 8px}}.observations li{{margin:5px 0}}.selection{{font-size:14px}}
</style></head><body><h1>Caption Visual Benchmark</h1><p>Clean evidence at source-aligned timestamps. Click any image for full resolution.</p>{''.join(sections)}</body></html>"""
    (output_dir / "benchmark_report.html").write_text(document, encoding="utf-8")


def process_case(
    case_dir: Path, output_dir: Path, config: dict[str, Any], cli_timestamps: list[float] | None, frame_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = case_dir / "source.mp4"
    outputs = discover_outputs(case_dir)
    if not outputs:
        raise ValueError(f"No rendered outputs found beside {source}")
    source_meta = probe_video(source)
    output_meta = {path.name: probe_video(path) for path in outputs}
    alignments = {
        path.name: determine_alignment(source, path, source_meta, output_meta[path.name])
        for path in outputs
    }
    for path in outputs:
        alignment = alignments[path.name]
        if alignment.status == "warning":
            print(f"WARNING {case_dir.name}/{path.name}: {' '.join(alignment.notes)}", file=sys.stderr)
    configured = config.get(case_dir.name, {})
    configured_timestamps = configured.get("timestamps") if isinstance(configured, dict) else None
    if cli_timestamps is not None:
        selections = _manual_selections(cli_timestamps, source_meta.duration_seconds)
    elif configured_timestamps is not None:
        selections = _manual_selections(configured_timestamps, source_meta.duration_seconds)
    else:
        selections = select_timestamps(
            source, outputs, alignments, source_meta.duration_seconds, frame_count,
            source_meta, output_meta,
        )
    case_output = output_dir / case_dir.name
    case_output.mkdir(parents=True, exist_ok=True)
    # A rerun must not leave frames or pages from an older timestamp set.
    for pattern in ("frame_*.png", "contact_sheet*.png", "competitor_contact_sheet*.png"):
        for stale_path in case_output.glob(pattern):
            stale_path.unlink()
    videos = [("ORIGINAL", source), *[(system_label(path), path) for path in outputs]]
    frame_records = []
    image_paths = []
    competitor_image_paths = []
    for index, selection in enumerate(selections, 1):
        timestamp = float(selection["timestamp"])
        filename = f"frame_{index:02d}_{format_timestamp(timestamp, filename=True)}.png"
        image_path = case_output / filename
        render_comparison(case_dir.name, index, len(selections), timestamp, videos, alignments, image_path)
        competitor_path = case_output / f"frame_{index:02d}_{format_timestamp(timestamp, filename=True)}_competitors.png"
        render_competitor_grid(
            case_dir.name, index, len(selections), timestamp, outputs, alignments, competitor_path,
        )
        image_paths.append(image_path)
        competitor_image_paths.append(competitor_path)
        source_frame = read_frame(source, timestamp)
        previous_source = read_frame(source, max(0.0, timestamp - 0.25))
        if source_frame is None:
            raise ValueError(f"Could not extract source observations at {timestamp:.3f}s")
        observations = _source_observations(source_frame, previous_source)
        for path in outputs:
            rendered = read_frame(path, timestamp + alignments[path.name].offset_seconds)
            if rendered is not None:
                observation = _caption_region_observation(system_label(path), source_frame, rendered)
                if observation is not None:
                    observations.append(observation)
        observations.extend(_configured_observations(configured, timestamp))
        observations = list(dict.fromkeys(observations))
        if not observations:
            observations.append("No additional spatial condition was recorded for this manually selected moment.")
        frame_records.append({
            "video": case_dir.name,
            "timestamp_seconds": round(timestamp, 3),
            "timestamp_display": format_timestamp(timestamp),
            "selection_reason": selection["selection_reason"],
            "available_outputs": [label for label, _ in videos],
            "alignment_offsets": {system_label(path): alignments[path.name].offset_seconds for path in outputs},
            "comparison_image": image_path.relative_to(output_dir).as_posix(),
            "competitor_comparison_image": competitor_path.relative_to(output_dir).as_posix(),
            "observations": observations,
        })
    contact_sheets = create_contact_sheets(image_paths, case_output)
    competitor_contact_sheets = create_contact_sheets(
        competitor_image_paths, case_output, prefix="competitor_contact_sheet",
    )
    manifest_case = {
        "video": case_dir.name,
        "frames": frame_records,
        "contact_sheets": [path.relative_to(output_dir).as_posix() for path in contact_sheets],
        "competitor_contact_sheets": [
            path.relative_to(output_dir).as_posix() for path in competitor_contact_sheets
        ],
    }
    report_case = {
        "source": asdict(source_meta),
        "outputs": [
            {"system": system_label(path), "filename": path.name, "metadata": asdict(output_meta[path.name]), "alignment": asdict(alignments[path.name])}
            for path in outputs
        ],
    }
    read_frame.cache_clear()
    return manifest_case, report_case


def run(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    config = _load_config(Path(args.config).resolve() if args.config else None)
    cases = discover_cases(input_dir, args.video)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests: list[dict[str, Any]] = []
    alignment_videos: dict[str, Any] = {}
    for case in cases:
        print(f"Benchmarking {case.name}...")
        manifest_case, report_case = process_case(case, output_dir, config, args.timestamps, args.frames)
        manifests.append(manifest_case)
        alignment_videos[case.name] = report_case
    alignment_report = {
        "schema_version": SCHEMA_VERSION,
        "offset_definition": "output_timestamp = source_timestamp + offset_seconds",
        "significant_duration_threshold": "max(1.0 second, 1 percent of source duration)",
        "videos": alignment_videos,
    }
    manifest = {"schema_version": SCHEMA_VERSION, "videos": manifests}
    write_json(output_dir / "alignment_report.json", alignment_report)
    write_json(output_dir / "benchmark_manifest.json", manifest)
    render_html(output_dir, manifests, alignment_report)
    print(f"Wrote benchmark to {output_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="benchmark_inputs", help="Directory containing one subdirectory per source video")
    parser.add_argument("--output-dir", default="benchmark_outputs", help="Destination for reports and comparison images")
    parser.add_argument("--config", help="Optional benchmark_config.json with per-video timestamps")
    parser.add_argument("--video", help="Process only one case directory")
    parser.add_argument("--timestamps", nargs="+", type=float, help="Exact source timestamps; overrides config and automatic selection")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAME_COUNT, help="Automatic frame count (default: 10)")
    parser.add_argument("--auto-select", action="store_true", help="Compatibility flag; automatic selection is already the default")
    return parser


def main() -> int:
    try:
        return run(build_parser().parse_args())
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
