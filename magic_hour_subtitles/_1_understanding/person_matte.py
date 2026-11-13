"""Full-resolution person matte, segmented on every output frame (Layer 1 Understanding).

The sampled analysis keeps 160 px person maps a few times per second: enough to
plan placement, too coarse to draw type behind a speaker. Upscaled 12x and
interpolated between samples, their edges leave a band of background around
hair and shoulders and trail behind movement. This matte decodes each
requested frame and segments the people in it with one of two backends:

- ``yolo`` (default): the bundled YOLO model at ``SEGMENT_SIZE`` with
  full-resolution masks, its edge snapped to the frame's own luminance with a
  guided filter. Every frame is segmented on its own.
- ``sam2``: SAM 2.1 Hiera-T (tiny) video propagation, prompted with YOLO's person
  boxes on the first frame of each shot (cuts come from the sampled
  analysis), so the target and its outline stay stable from frame to frame.
  The edge is re-estimated by BiRefNet matting on a crop around the tracked
  mask, and lightly smoothed over time inside the edge band. Foreground BiRefNet
  finds touching the person (a microphone in front of them) stays in front. Several times
  slower; needs the ``sam2`` package and local weights in ``assets/models``.

Frames are read forward only; timestamps must not decrease.
"""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import numpy as np

PERSON_CLASS = 0
SEGMENT_SIZE = 640
SEGMENT_CONFIDENCE = .25
MODEL_NAME = "yolo11n-seg.pt"
# Guided-filter radius as a share of frame height, and its regularisation.
EDGE_RADIUS_RATIO = .006
EDGE_EPSILON = 1e-3

BACKENDS = ("yolo", "sam2")
# Tiny (39M parameters, 78 MB) rather than Hiera-L (224M, 898 MB): BiRefNet
# redraws the outline, and Skyline on solo_podcast_short looked the same
# with it while the render took 584 s instead of 885 s (2026-11-04).
SAM2_CHECKPOINT = "sam2.1_t.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
# YOLO boxes that start a SAM 2 track; weaker detections are left untracked.
PROMPT_CONFIDENCE = .5
MAX_TRACKED_PEOPLE = 3
# SAM 2 reads its 6 previous memory frames and 16 object pointers; older
# per-frame outputs are dropped so a long shot does not fill the GPU.
SAM2_KEPT_FRAMES = 16
# Frames tracked (and discarded) before the first frame requested after a gap.
PREROLL_FRAMES = 3
BIREFNET_DIR = "BiRefNet-matting"
# 512 rather than BiRefNet's native 1024: 3.1x faster (0.74 s against 2.32 s a
# frame on a 4 GB RTX 3050), masks at IoU 0.98 with 1024's, edges slightly
# softer (solo_podcast_short, 2026-11-04).
BIREFNET_SIZE = 512
# Crop margin around the tracked mask, as a share of its larger side.
CROP_MARGIN = .12
# BiRefNet decides alpha only within this band (share of frame height) around
# the SAM outline; inside it is the person, outside it is background.
EDGE_BAND_RATIO = .02
# Edge-band pixels that change by less than this blend with the previous
# frame's alpha; larger changes are motion and are taken as they are.
TEMPORAL_WEIGHT = .35
TEMPORAL_MAX_CHANGE = .25


def guided_filter(guide: np.ndarray, source: np.ndarray, radius: int, epsilon: float) -> np.ndarray:
    """He et al. guided filter: ``source`` edges follow ``guide`` (both float32 0-1)."""
    import cv2
    size = (2 * radius + 1, 2 * radius + 1)

    def mean(x):
        return cv2.boxFilter(x, -1, size, borderType=cv2.BORDER_REFLECT)

    mean_i, mean_p = mean(guide), mean(source)
    covariance = mean(guide * source) - mean_i * mean_p
    variance = mean(guide * guide) - mean_i * mean_i
    a = covariance / (variance + epsilon)
    b = mean_p - a * mean_i
    return mean(a) * guide + mean(b)


def refine_edge_band(tracked: np.ndarray, matte: np.ndarray, band: int) -> tuple[np.ndarray, np.ndarray]:
    """(alpha, edge band): ``tracked`` (bool) inside and outside its outline, ``matte`` within ``band`` px of it."""
    import cv2
    binary = tracked.astype(np.uint8)
    inner = cv2.distanceTransform(binary, cv2.DIST_L2, 3) > band
    outer = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 3) <= band
    alpha = np.where(outer, matte, 0.).astype(np.float32)
    alpha[inner] = 1.
    return alpha, outer & ~inner


def attach_foreground(tracked: np.ndarray, matte: np.ndarray) -> np.ndarray:
    """``tracked`` plus every region of ``matte`` (> .5) that touches it.

    SAM tracks the person alone; a microphone, mug or hand-held object in front
    of them is a separate object to it, so the card would show through it.
    BiRefNet keeps such objects with the person, as VEED's cutout does.
    """
    import cv2
    count, labels = cv2.connectedComponents((matte > .5).astype(np.uint8), connectivity=8)
    touching = np.unique(labels[tracked])
    touching = touching[touching > 0]
    return tracked | np.isin(labels, touching) if len(touching) and count > 1 else tracked


def smooth_edge_band(alpha: np.ndarray, previous: np.ndarray | None, band: np.ndarray) -> np.ndarray:
    """Blend small edge-band changes with ``previous`` to settle frame-to-frame shimmer."""
    if previous is None or previous.shape != alpha.shape:
        return alpha
    steady = band & (np.abs(alpha - previous) < TEMPORAL_MAX_CHANGE)
    smoothed = alpha.copy()
    smoothed[steady] = (1. - TEMPORAL_WEIGHT) * alpha[steady] + TEMPORAL_WEIGHT * previous[steady]
    return smoothed


class _StreamedFrames:
    """SAM 2 ``images`` fed one frame at a time instead of a whole decoded video."""

    def __init__(self, length: int) -> None:
        self.length, self.frames = length, {}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        return self.frames[index]

    def push(self, index: int, tensor) -> None:
        self.frames = {i: f for i, f in self.frames.items() if i >= index - 1}
        self.frames[index] = tensor


def missing_matte_weights(backend: str) -> list[str]:
    """Local weight files ``backend`` needs that are not installed.

    Ultralytics would download a missing YOLO checkpoint by name, so callers
    that must not fetch models (plan replay) check here first.
    """
    from magic_hour_subtitles.core.models import resolve_bundled_reference
    names = [MODEL_NAME] + ([SAM2_CHECKPOINT, BIREFNET_DIR] if backend == "sam2" else [])
    return [name for name in names if not Path(resolve_bundled_reference(name)).exists()]


class DensePersonMatte:
    """``mask_at(t)`` person alpha (uint8, output size) for increasing timestamps."""

    def __init__(self, source_video: str | Path, *, output_width: int, output_height: int,
                 backend: str = "yolo", scene_cuts=(), device=None, frame_interval: float | None = None) -> None:
        import cv2
        from magic_hour_subtitles.core.models import resolve_bundled_reference
        if backend not in BACKENDS:
            raise ValueError(f"Unknown person matte backend {backend!r}; expected one of {BACKENDS}")
        self.output_width, self.output_height, self.backend = output_width, output_height, backend
        from magic_hour_subtitles._0_media.frames import open_video_capture
        self._capture = open_video_capture(source_video)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open video for the person matte: {source_video}")
        self._frame, self._pending, self._last_request = None, None, float("-inf")
        import torch
        from ultralytics import YOLO
        self._device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self._model = YOLO(resolve_bundled_reference(MODEL_NAME))
        self._cuts = sorted(scene_cuts)
        # Requests further apart than this restart tracking with a pre-roll.
        self._frame_interval = frame_interval
        self._track = self._previous_alpha = None
        if backend == "sam2":
            self._load_sam2()

    def scene_cut_between(self, start: float, end: float) -> bool:
        # YOLO segments every frame on its own; no temporal state crosses a cut.
        if self.backend == "yolo":
            return False
        if end < start:
            start, end = end, start
        return bisect_right(self._cuts, end) > bisect_right(self._cuts, start)

    def _frame_at(self, timestamp: float):
        """The decoded frame on screen at ``timestamp``, by its own presentation time.

        Sources may have a variable frame rate, so a frame index times the
        nominal rate can point at a frame from the previous shot.
        """
        import cv2
        if timestamp < self._last_request - 1e-6:
            raise ValueError("Person matte timestamps must not decrease")
        self._last_request = timestamp
        while True:
            if self._pending is None:
                if not self._capture.grab():
                    return self._frame
                ok, frame = self._capture.retrieve()
                if not ok:
                    return self._frame
                self._pending = (self._capture.get(cv2.CAP_PROP_POS_MSEC) / 1000., frame)
            shown_at, frame = self._pending
            if self._frame is not None and shown_at > timestamp + 1e-3:
                return self._frame
            self._frame, self._pending = frame, None

    def mask_at(self, timestamp: float) -> np.ndarray | None:
        import cv2
        previous_request = self._last_request
        if self.backend == "sam2":
            if self.scene_cut_between(previous_request, timestamp):
                self._track = self._previous_alpha = None
            elif (self._frame_interval and previous_request > float("-inf")
                    and timestamp - previous_request > 1.5 * self._frame_interval):
                self._preroll(previous_request, timestamp)
        frame = self._frame_at(timestamp)
        if frame is None:
            return None
        if self.backend == "sam2":
            alpha = self._tracked_alpha(frame)
        else:
            alpha = self._yolo_alpha(frame)
        matte = np.rint(alpha * 255).astype(np.uint8)
        if matte.shape != (self.output_height, self.output_width):
            matte = cv2.resize(matte, (self.output_width, self.output_height), interpolation=cv2.INTER_LINEAR)
        return matte

    def _preroll(self, previous_request: float, timestamp: float) -> None:
        """After a gap in requests, re-seed tracking a few frames early so the
        first requested frame is not the track's first.

        The pre-roll never reaches back to the previous request or across a cut.
        """
        self._track = self._previous_alpha = None
        for k in range(PREROLL_FRAMES, 0, -1):
            moment = timestamp - k * self._frame_interval
            if moment > previous_request + 1e-6 and not self.scene_cut_between(moment, timestamp):
                if (frame := self._frame_at(moment)) is not None:
                    self._tracked_alpha(frame)

    def _detect(self, frame):
        return self._model.predict(source=frame, classes=[PERSON_CLASS], conf=SEGMENT_CONFIDENCE,
                                   imgsz=SEGMENT_SIZE, retina_masks=True, device=self._device,
                                   verbose=False)[0]

    def _yolo_alpha(self, frame) -> np.ndarray:
        import cv2
        result = self._detect(frame)
        height, width = frame.shape[:2]
        if result.masks is None or not len(result.masks):
            coarse = np.zeros((height, width), dtype=np.float32)
        else:
            masks = result.masks.data.cpu().numpy()
            coarse = masks.max(axis=0).astype(np.float32)
            if coarse.shape != (height, width):
                coarse = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
        guide = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.
        radius = max(1, round(height * EDGE_RADIUS_RATIO))
        return np.clip(guided_filter(guide, coarse, radius, EDGE_EPSILON), 0., 1.)

    # SAM 2 + BiRefNet backend.

    def _load_sam2(self) -> None:
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        from transformers import AutoModelForImageSegmentation
        from magic_hour_subtitles.core.models import resolve_bundled_reference
        checkpoint = Path(resolve_bundled_reference(SAM2_CHECKPOINT))
        birefnet = Path(resolve_bundled_reference(BIREFNET_DIR))
        for path in (checkpoint, birefnet):
            if not path.exists():
                raise FileNotFoundError(f"The sam2 person matte needs local weights at assets/models/{path.name}")
        self._torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._autocast = dict(device_type=self._torch_device.type,
                              dtype=torch.bfloat16 if self._torch_device.type == "cuda" else torch.float32,
                              enabled=self._torch_device.type == "cuda")
        self._sam2 = build_sam2_video_predictor(SAM2_CONFIG, str(checkpoint), device=self._torch_device)
        if self._torch_device.type == "cuda":
            # It already runs under bfloat16 autocast; bfloat16 weights save
            # ~0.8 GB of VRAM (masks match fp32 weights at IoU >= 0.99).
            self._sam2.to(torch.bfloat16)
        # BiRefNet ships its architecture as model code next to the weights.
        self._birefnet = AutoModelForImageSegmentation.from_pretrained(
            str(birefnet), trust_remote_code=True).to(self._torch_device).eval()
        if self._torch_device.type == "cuda":
            self._birefnet.half()
        import cv2
        # Containers without a frame count (browser recordings) report zero or less.
        count = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._frame_budget = 2 * count + 10 if count > 0 else 10_000_000

    def _sam2_tensor(self, frame):
        import cv2
        import torch
        size = self._sam2.image_size
        rgb = cv2.cvtColor(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.
        mean = torch.tensor((.485, .456, .406))[:, None, None]
        std = torch.tensor((.229, .224, .225))[:, None, None]
        return ((tensor - mean) / std).to(self._torch_device)

    def _start_track(self, frame):
        """Prompt SAM 2 with this frame's YOLO person boxes; None without a person."""
        from unittest import mock

        import sam2.sam2_video_predictor as predictor_module
        import torch
        boxes = self._detect(frame).boxes
        prompts = [box for box, confidence in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())
                   if confidence >= PROMPT_CONFIDENCE][:MAX_TRACKED_PEOPLE]
        if not prompts:
            return None
        frames = _StreamedFrames(self._frame_budget)
        frames.push(0, self._sam2_tensor(frame))
        height, width = frame.shape[:2]
        # init_state decodes a whole video; hand it the streamed frames instead.
        with mock.patch.object(predictor_module, "load_video_frames",
                               lambda **_: (frames, height, width)), \
                torch.inference_mode(), torch.autocast(**self._autocast):
            state = self._sam2.init_state(video_path=None, offload_video_to_cpu=True)
            for object_id, box in enumerate(prompts):
                self._sam2.add_new_points_or_box(state, frame_idx=0, obj_id=object_id, box=box)
        return dict(state=state, frames=frames, index=0, outputs=self._sam2.propagate_in_video(state))

    def _tracked_mask(self, frame) -> np.ndarray | None:
        import torch
        if self._track is None:
            self._track = self._start_track(frame)
            if self._track is None:
                return None
        else:
            self._track["index"] += 1
            self._track["frames"].push(self._track["index"], self._sam2_tensor(frame))
        track = self._track
        with torch.autocast(**self._autocast):
            index, _, logits = next(track["outputs"])
        assert index == track["index"]
        for outputs in track["state"]["output_dict_per_obj"].values():
            stale = [i for i in outputs["non_cond_frame_outputs"] if i < index - SAM2_KEPT_FRAMES]
            for i in stale:
                del outputs["non_cond_frame_outputs"][i]
        mask = (logits > 0).any(dim=0)[0].cpu().numpy()
        if not mask.any():
            # Target lost; prompt again from YOLO on the next frame.
            self._track = None
        return mask

    def _birefnet_alpha(self, frame, box) -> np.ndarray:
        """BiRefNet matte (0-1) of the ``box`` crop of ``frame``, at crop size."""
        import cv2
        import torch
        left, top, right, bottom = box
        crop = frame[top:bottom, left:right]
        rgb = cv2.cvtColor(cv2.resize(crop, (BIREFNET_SIZE, BIREFNET_SIZE), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
        rgb = (rgb - (.485, .456, .406)) / (.229, .224, .225)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32)).to(self._torch_device)
        if self._torch_device.type == "cuda":
            tensor = tensor.half()
        with torch.inference_mode():
            matte = self._birefnet(tensor)[-1].sigmoid()[0, 0].float().cpu().numpy()
        return cv2.resize(matte, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)

    def _tracked_alpha(self, frame) -> np.ndarray:
        height, width = frame.shape[:2]
        mask = self._tracked_mask(frame)
        if mask is None or not mask.any():
            self._previous_alpha = None
            return np.zeros((height, width), dtype=np.float32)
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        margin = round(CROP_MARGIN * max(rows[-1] - rows[0], cols[-1] - cols[0]))
        box = (max(0, cols[0] - margin), max(0, rows[0] - margin),
               min(width, cols[-1] + 1 + margin), min(height, rows[-1] + 1 + margin))
        matte = np.zeros((height, width), dtype=np.float32)
        matte[box[1]:box[3], box[0]:box[2]] = self._birefnet_alpha(frame, box)
        mask = attach_foreground(mask, matte)
        alpha, edge = refine_edge_band(mask, matte, max(1, round(height * EDGE_BAND_RATIO)))
        alpha = smooth_edge_band(alpha, self._previous_alpha, edge)
        self._previous_alpha = alpha
        return alpha

    def close(self) -> None:
        self._capture.release()


# ---------------------------------------------------------------------------
# Persistent matte cache: a restyle of the same video reuses its person cut-out.
# ---------------------------------------------------------------------------

# Total size of the matte cache before the least recently used entries go.
MATTE_CACHE_LIMIT_MB = 2048


def person_matte_provider(source_video, *, output_width: int, output_height: int, backend: str,
                          scene_cuts=(), frame_interval: float | None = None):
    """A ``DensePersonMatte``, served from the matte cache when this exact cut-out was made before."""
    from magic_hour_subtitles.core.models import cache_directory

    def build():
        return DensePersonMatte(source_video, output_width=output_width, output_height=output_height,
                                backend=backend, scene_cuts=scene_cuts, frame_interval=frame_interval)
    folder = cache_directory("person_mattes")
    if folder is None:
        return build()
    key = _matte_cache_key(source_video, output_width, output_height, backend, scene_cuts, frame_interval)
    return CachedPersonMatte(folder, key, build, output_width=output_width, output_height=output_height,
                             backend=backend, scene_cuts=scene_cuts)


def _matte_cache_key(source_video, width, height, backend, scene_cuts, frame_interval) -> str:
    """Video bytes, matte settings, this module's code, weight files and libraries."""
    import hashlib
    import importlib.metadata
    import json
    import sys
    import torch
    from magic_hour_subtitles._0_media.identity import media_sha256
    from magic_hour_subtitles.core.models import resolve_bundled_reference, source_fingerprint

    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return "missing"

    def weights(name):
        path = Path(resolve_bundled_reference(name))
        files = sorted(path.rglob("*")) if path.is_dir() else [path] if path.is_file() else []
        return [(f.name, f.stat().st_size) for f in files if f.is_file()]
    manifest = {
        "format": "person-matte-cache.v1", "source": media_sha256(source_video),
        "size": [width, height], "backend": backend, "cuts": [round(c, 6) for c in sorted(scene_cuts)],
        "frame_interval": frame_interval, "code": source_fingerprint(sys.modules[__name__]),
        "weights": {n: weights(n) for n in ([MODEL_NAME] + ([SAM2_CHECKPOINT, BIREFNET_DIR] if backend == "sam2" else []))},
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "libraries": {p: version(p) for p in ("torch", "ultralytics", "sam2", "transformers", "opencv-python")},
    }
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


class CachedPersonMatte:
    """``DensePersonMatte``'s interface over cached masks, computing only what is missing.

    A mask depends on every earlier request (tracking, pre-roll after gaps), so
    an entry serves a run only while that run's requests repeat the entry's
    exactly. On the first different request a live matte is built, fed every
    earlier request to rebuild its tracking state, and continues: the masks
    always equal a run without the cache; an entry that cannot be read
    mid-run is dropped the same way. ``close()`` stores a run that computed
    anything as a new entry and prunes the folder to MATTE_CACHE_LIMIT_MB
    (``MAGIC_HOUR_MATTE_CACHE_MB``). The cache never fails a render: storing
    or pruning problems (a full disk, another worker pruning) are logged.
    """

    def __init__(self, folder: Path, key: str, build, *, output_width: int, output_height: int,
                 backend: str, scene_cuts=()) -> None:
        self.output_width, self.output_height = output_width, output_height
        self._folder, self._key, self._build = folder, key, build
        self._backend, self._cuts = backend, sorted(scene_cuts)
        self._requests: list[float] = []
        self._encoded: list[bytes | None] = []
        self._live = None
        self._candidates = []
        for path in sorted(folder.glob(f"{key}-*.npz")):
            try:
                entry = np.load(path)
                self._candidates.append((path, entry, entry["timestamps"], entry["present"]))
            except Exception:  # Unreadable entry (any zip/numpy error): a miss, never a failure.
                _discard(path)

    @property
    def computed(self) -> bool:
        """Whether this run needed the live matte for any frame."""
        return self._live is not None

    def scene_cut_between(self, start: float, end: float) -> bool:
        if self._backend == "yolo":
            return False
        if end < start:
            start, end = end, start
        return bisect_right(self._cuts, end) > bisect_right(self._cuts, start)

    def mask_at(self, timestamp: float) -> np.ndarray | None:
        import cv2
        index = len(self._requests)
        self._requests.append(timestamp)
        if self._live is None:
            self._candidates = [c for c in self._candidates
                                if index < len(c[2]) and abs(float(c[2][index]) - timestamp) < 1e-6]
            if self._candidates:
                path, entry, _times, present = self._candidates[0]
                try:
                    encoded = bytes(entry[f"m{index}"]) if present[index] else None
                    mask = None if encoded is None else cv2.imdecode(
                        np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE)
                    if encoded is not None and mask is None:
                        raise ValueError("undecodable mask")
                except Exception:  # Damaged entry: compute live from here, as on a miss.
                    self._release_candidates()
                    _discard(path)
                else:
                    self._encoded.append(encoded)
                    return mask
            self._live = self._build()
            for earlier in self._requests[:-1]:
                self._live.mask_at(earlier)  # Rebuild the tracking state a full run would have.
        mask = self._live.mask_at(timestamp)
        self._encoded.append(None if mask is None else cv2.imencode(".png", mask)[1].tobytes())
        return mask

    def _release_candidates(self) -> None:
        for _path, entry, _times, _present in self._candidates:
            try:
                entry.close()
            except Exception:
                pass
        self._candidates = []

    def close(self) -> None:
        import logging
        import os
        log = logging.getLogger(__name__)
        log.info("Person matte: %s %d frames.", "computed" if self._live is not None else "reused the cached",
                 len(self._requests))
        if self._live is None:
            for path, *_entry in self._candidates:
                try:
                    os.utime(path)  # Recently used entries survive pruning.
                except OSError:
                    pass
        self._release_candidates()
        if self._live is None:
            return
        self._live.close()
        if len(self._encoded) != len(self._requests):
            return  # A request failed mid-way; nothing trustworthy to store.
        try:
            self._store()
        except Exception as exc:  # The render already has its masks; only the cache is lost.
            log.warning("Person matte cache not stored (%s: %s); the next restyle recomputes it.",
                        type(exc).__name__, exc)

    def _store(self) -> None:
        import hashlib
        import os
        import tempfile
        from magic_hour_subtitles.core.models import cache_limit_bytes, prune_cache_folder
        self._folder.mkdir(parents=True, exist_ok=True)
        sequence = hashlib.sha256(np.asarray(self._requests, np.float64).tobytes()).hexdigest()[:16]
        name = f"{self._key}-{sequence}"
        arrays = {f"m{i}": np.frombuffer(e, np.uint8) for i, e in enumerate(self._encoded) if e is not None}
        # Hidden while written, so a concurrent prune never takes it for an entry.
        handle, temporary = tempfile.mkstemp(dir=self._folder, prefix=".", suffix=".npz")
        os.close(handle)
        try:
            np.savez(temporary, timestamps=np.asarray(self._requests, np.float64),
                     present=np.asarray([e is not None for e in self._encoded]), **arrays)
            os.replace(temporary, self._folder / f"{name}.npz")
        finally:
            Path(temporary).unlink(missing_ok=True)
        prune_cache_folder(self._folder, cache_limit_bytes("MAGIC_HOUR_MATTE_CACHE_MB", MATTE_CACHE_LIMIT_MB),
                           keep=name)


def _discard(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # Held open by another worker (Windows); it stays a miss here.
