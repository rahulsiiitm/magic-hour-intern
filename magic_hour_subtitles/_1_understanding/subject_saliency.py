"""Salient subject masks for sampled frames (Layer 1 Understanding).

Focus-aware placement needs to know what the viewer looks at, including in
illustrations, where the person and foreground detectors find nothing: a drawn
character, the bed they lie in, a clock. BiRefNet (dichotomous image
segmentation, the local ``assets/models/BiRefNet-matting`` weights already used
by the person matte) separates that subject from scenery such as walls and
floorboards. Only a few frames per shot are segmented, once, and the model is
released afterwards. Weights load from disk only; nothing is downloaded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .person_matte import BIREFNET_DIR

# Square input size and the alpha above which a pixel is subject.
INPUT_SIZE = 1024
SUBJECT_THRESHOLD = .5
# Frames segmented per shot (evenly spread over its analysed frames).
FRAMES_PER_SHOT = 3


def subject_masks(video_path, timestamps, width) -> dict[float, np.ndarray]:
    """BiRefNet subject mask (bool, ``width`` pixels wide) at each timestamp.

    Raises FileNotFoundError without local weights and ValueError when the
    video cannot be decoded; callers decide the fallback.
    """
    import cv2
    import torch
    from transformers import AutoModelForImageSegmentation
    from magic_hour_subtitles.core.models import resolve_bundled_reference
    weights = Path(resolve_bundled_reference(BIREFNET_DIR))
    if not weights.exists():
        raise FileNotFoundError(f"Subject masks need local weights at assets/models/{BIREFNET_DIR}")
    from magic_hour_subtitles._0_media.frames import open_video_capture
    capture = open_video_capture(video_path)
    if not capture.isOpened():
        raise ValueError(f"Cannot decode frames for subject masks: {video_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageSegmentation.from_pretrained(str(weights), trust_remote_code=True).to(device).eval()
    if device.type == "cuda":
        model.half()
    masks = {}
    try:
        for timestamp in sorted(set(timestamps)):
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
            rgb = (rgb - (.485, .456, .406)) / (.229, .224, .225)
            tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32)).to(device)
            if device.type == "cuda":
                tensor = tensor.half()
            with torch.inference_mode():
                alpha = model(tensor)[-1].sigmoid()[0, 0].float().cpu().numpy()
            height = max(1, round(width * frame.shape[0] / frame.shape[1]))
            masks[timestamp] = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_AREA) >= SUBJECT_THRESHOLD
    finally:
        capture.release()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return masks


def shot_sample_times(analyses, per_shot=FRAMES_PER_SHOT, block_times=()) -> list[float]:
    """Up to ``per_shot`` analysed timestamps per shot (cuts from ``scene_cut``),
    plus the analysed frame nearest each of ``block_times`` (caption middles)."""
    shots, current = [], []
    for frame in sorted(analyses, key=lambda f: f.timestamp):
        if frame.scene_cut and current:
            shots.append(current)
            current = []
        current.append(frame.timestamp)
    if current:
        shots.append(current)
    times = {shot[round(k * (len(shot) - 1) / max(1, per_shot - 1))]
             for shot in shots for k in range(min(per_shot, len(shot)))}
    every = [t for shot in shots for t in shot]
    times.update(min(every, key=lambda t: abs(t - moment)) for moment in block_times if every)
    return sorted(times)
