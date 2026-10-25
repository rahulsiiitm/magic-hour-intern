"""Measure production YuNet facing-direction distribution and latency.

Uses the exact production pose classifier and frame-coordinate intrinsics.
No labeled pose ground truth is supplied, so this does not measure accuracy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._1_understanding.vision import _face_facing_direction
from magic_hour_subtitles.core.models import resolve_bundled_reference


def benchmark_clips(clips: list[Path], output_json: Path | None = None) -> list[dict]:
    model = resolve_bundled_reference("assets/models/face_detection_yunet_2023mar.onnx")
    detector = cv2.FaceDetectorYN.create(str(model), "", (320, 180), score_threshold=.6, nms_threshold=.3)
    results = []
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {clip}")
        detector_times, pose_times = [], []
        directions = dict(left=0, front=0, right=0)
        frame_index = 0
        step = max(1, round(cap.get(cv2.CAP_PROP_FPS)))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index % step == 0:
                    h, w = frame.shape[:2]
                    detector.setInputSize((w, h))
                    started = time.perf_counter()
                    _, detections = detector.detect(frame)
                    detector_times.append((time.perf_counter()-started)*1000)
                    for detection in detections if detections is not None else ():
                        started = time.perf_counter()
                        direction = _face_facing_direction(detection, w, h)
                        pose_times.append((time.perf_counter()-started)*1000)
                        directions[direction] += 1
                frame_index += 1
        finally:
            cap.release()
        if not detector_times:
            raise ValueError(f"No frames decoded: {clip}")
        result = dict(clip=str(clip), frames_analyzed=len(detector_times), faces_detected=len(pose_times),
                      mean_yunet_latency_ms=float(np.mean(detector_times)),
                      mean_pose_latency_ms=float(np.mean(pose_times)) if pose_times else None,
                      direction_distribution=directions, accuracy_measured=False)
        results.append(result)
        print(json.dumps(result), flush=True)
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/generated/head_pose/results.json"))
    args = parser.parse_args()
    benchmark_clips(args.clips, args.output)


if __name__ == "__main__":
    main()
