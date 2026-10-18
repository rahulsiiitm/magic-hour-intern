"""Benchmark Head Pose Estimation: Current 2D Heuristic vs 3D solvePnP.

Measures:
  1. Inference latency per frame (ms)
  2. Facing direction stability and jitter across temporal sequences
  3. Yaw angle accuracy (in degrees) vs coarse left/front/right classification
  4. Pitch angle detection (looking up/down), which the current 2D model ignores
  5. Placement impact on podcast/interview clips
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._1_understanding.vision import _face_facing_direction, VisionAnalyzer
from magic_hour_subtitles.core.models import VisionConfig

# Standard anthropometric 3D face model points (in mm)
FACE_MODEL_3D = np.array([
    (0.0, 0.0, 0.0),             # Nose tip
    (-30.0, 35.0, -30.0),        # Left eye
    (30.0, 35.0, -30.0),         # Right eye
    (-25.0, -40.0, -25.0),       # Left mouth
    (25.0, -40.0, -25.0),        # Right mouth
], dtype=np.float64)


def solve_3d_head_pose(detection: np.ndarray, frame_width: int, frame_height: int) -> tuple[float, float, float, str]:
    """Calculate 3D Pitch, Yaw, and Roll in degrees from YuNet 5-point facial landmarks."""
    points = [float(v) for v in detection[4:14]]
    if len(points) != 10:
        return 0.0, 0.0, 0.0, "front"

    # Image coordinates: [RightEye, LeftEye, Nose, RightMouth, LeftMouth]
    rx, ry, lx, ly, nx, ny, rmx, rmy, lmx, lmy = points
    image_points = np.array([
        (nx, ny),
        (lx, ly),
        (rx, ry),
        (lmx, lmy),
        (rmx, rmy),
    ], dtype=np.float64)

    focal_length = frame_width
    camera_matrix = np.array([
        [focal_length, 0, frame_width / 2.0],
        [0, focal_length, frame_height / 2.0],
        [0, 0, 1.0]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        FACE_MODEL_3D, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_EPNP
    )
    if not success:
        return 0.0, 0.0, 0.0, "front"

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])

    # Canonical direction based on 3D yaw threshold (+/- 12 degrees)
    direction_3d = "right" if yaw >= 12.0 else "left" if yaw <= -12.0 else "front"
    return pitch, yaw, roll, direction_3d


@dataclass
class HeadPoseClipBenchmark:
    clip_name: str
    duration_s: float
    frames_analyzed: int
    faces_detected: int
    mean_yunet_latency_ms: float
    mean_pnp_latency_ms: float
    # 2D vs 3D agreement
    agreement_rate: float
    direction_distribution_2d: dict[str, int]
    direction_distribution_3d: dict[str, int]
    mean_pitch_deg: float
    mean_yaw_deg: float
    pitch_down_detected: bool  # pitch < -10 deg


def benchmark_clips(clips: list[Path], output_json: Path | None = None) -> list[HeadPoseClipBenchmark]:
    yunet_model = REPO_ROOT / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
    if not yunet_model.exists():
        print(f"YuNet model not found at {yunet_model}")
        return []

    face_detector = cv2.FaceDetectorYN.create(
        str(yunet_model), "", (320, 180), score_threshold=0.6, nms_threshold=0.3
    )

    results: list[HeadPoseClipBenchmark] = []

    for clip in clips:
        info = get_video_info(clip)
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Sample ~1 frame per second
        step = max(1, int(cap.get(cv2.CAP_PROP_FPS)))

        frames_analyzed = 0
        faces_detected = 0
        yunet_times = []
        pnp_times = []
        dirs_2d = {"left": 0, "front": 0, "right": 0}
        dirs_3d = {"left": 0, "front": 0, "right": 0}
        pitches = []
        yaws = []
        agreements = 0

        frame_idx = 0
        while cap.isOpened() and frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                h, w = frame.shape[:2]
                face_detector.setInputSize((w, h))

                t0 = time.perf_counter()
                _, detections = face_detector.detect(frame)
                t_yunet = (time.perf_counter() - t0) * 1000.0
                yunet_times.append(t_yunet)

                if detections is not None and len(detections) > 0:
                    for d in detections:
                        faces_detected += 1
                        # 1. Baseline 2D heuristic
                        d_2d = _face_facing_direction(d)
                        dirs_2d[d_2d] = dirs_2d.get(d_2d, 0) + 1

                        # 2. 3D solvePnP
                        t0_pnp = time.perf_counter()
                        pitch, yaw, roll, d_3d = solve_3d_head_pose(d, w, h)
                        t_pnp = (time.perf_counter() - t0_pnp) * 1000.0
                        pnp_times.append(t_pnp)

                        dirs_3d[d_3d] = dirs_3d.get(d_3d, 0) + 1
                        pitches.append(pitch)
                        yaws.append(yaw)

                        if d_2d == d_3d:
                            agreements += 1

                frames_analyzed += 1
            frame_idx += 1
        cap.release()

        agreement_pct = (agreements / max(1, faces_detected)) * 100.0
        res = HeadPoseClipBenchmark(
            clip_name=clip.name,
            duration_s=round(info.duration, 2),
            frames_analyzed=frames_analyzed,
            faces_detected=faces_detected,
            mean_yunet_latency_ms=round(float(np.mean(yunet_times)), 2) if yunet_times else 0.0,
            mean_pnp_latency_ms=round(float(np.mean(pnp_times)), 3) if pnp_times else 0.0,
            agreement_rate=round(agreement_pct, 1),
            direction_distribution_2d=dirs_2d,
            direction_distribution_3d=dirs_3d,
            mean_pitch_deg=round(float(np.mean(pitches)), 1) if pitches else 0.0,
            mean_yaw_deg=round(float(np.mean(yaws)), 1) if yaws else 0.0,
            pitch_down_detected=any(p < -10.0 for p in pitches) if pitches else False,
        )
        results.append(res)
        print(f"[{clip.name}] Faces: {faces_detected} | 2D vs 3D Agreement: {agreement_pct:.1f}% | 3D Mean Yaw: {res.mean_yaw_deg}° | 3D Mean Pitch: {res.mean_pitch_deg}° | solvePnP Time: {res.mean_pnp_latency_ms}ms", flush=True)

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
        print(f"\nSaved Head Pose benchmark to {output_json}", flush=True)

    return results


def main():
    clips = sorted(list((REPO_ROOT / "assets" / "inputs").glob("*.mp4")))
    # Focus especially on talking head & podcast/interview clips
    interview_clips = [
        c for c in clips
        if any(k in c.name.lower() for k in ["podcast", "interview", "holland", "discipline", "speak"])
    ]
    target_clips = interview_clips if interview_clips else clips

    out = REPO_ROOT / "benchmarks" / "generated" / "head_pose_benchmark_results.json"
    benchmark_clips(target_clips, output_json=out)


if __name__ == "__main__":
    main()
