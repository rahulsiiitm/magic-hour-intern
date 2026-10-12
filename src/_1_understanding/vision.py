"""Sampled person, clutter, and motion analysis for smart caption placement (Layer 1 Understanding)."""

from __future__ import annotations

import gc
import importlib.util
import time
from math import isfinite
from collections import OrderedDict
from pathlib import Path
from typing import Any

from src._1_understanding.analysis_cache import (
    MANIFEST_SCHEMA_VERSION,
    AnalysisManifest,
    AnalysisCache,
    build_analysis_manifest,
)
from src.core.models import FrameAnalysis, FrameChromaticEvidence, VideoInfo, VisionConfig


def derive_upper_person_region(person_map: Any) -> Any:
    """Return a weighted upper-body mask for each connected person component.

    Isolates the top 40 % of each detected person blob and applies a
    horizontal center-weighting (peak 1.0 at center, min 0.65 at edges)
    so the protected region better reflects head/torso geometry.

    This is the single canonical implementation owned by Layer 1.
    Layer 3 placement modules (placement.py, placement_policy.py,
    podcast_placement.py) import this function rather than maintaining a
    local copy.

    Uses np.clip before dtype casting to prevent overflow on integer masks.
    """
    import cv2
    import numpy as np

    if person_map.size == 0:
        return person_map
    maximum = 255.0 if np.issubdtype(person_map.dtype, np.integer) else 1.0
    binary = np.where(person_map.astype(np.float32) >= maximum * 0.5, 1, 0).astype(
        np.uint8
    )
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    result = np.zeros_like(person_map)
    for label in range(1, component_count):
        x, y, width, height, area = stats[label]
        if area <= 0:
            continue
        protected_height = max(1, int(round(height * 0.40)))
        protected = labels[y:y + protected_height, x:x + width] == label
        horizontal = np.linspace(-1.0, 1.0, width, dtype=np.float32)
        center_weight = 0.65 + 0.35 * (1.0 - np.abs(horizontal))
        source = person_map[y:y + protected_height, x:x + width].astype(
            np.float32
        )
        weighted = np.where(
            protected,
            source * center_weight[None, :],
            0.0,
        )
        target = result[y:y + protected_height, x:x + width]
        np.maximum(
            target,
            np.clip(weighted, 0.0, maximum).astype(person_map.dtype),
            out=target,
        )
    return result


def smart_placement_dependencies_available() -> bool:
    """Cheap capability check used before policy-driven automatic activation."""
    return all(
        importlib.util.find_spec(module) is not None
        for module in ("cv2", "numpy", "torch", "ultralytics")
    )


class VisionAnalyzer:
    """Analyze reduced frames without retaining decoded video or model tensors."""

    _cache: OrderedDict[tuple, tuple[list[FrameAnalysis], str, int]] = OrderedDict()
    CACHE_MAX_BYTES = 128 * 1024 * 1024
    CACHE_MAX_ENTRIES = 3

    @classmethod
    def clear_memory_cache(cls) -> None:
        """Release only process-local analysis results; disk replay is untouched."""
        cls._cache.clear()

    @classmethod
    def clear_cache(cls) -> None:
        """Backward-compatible MEMORY-ONLY alias for :meth:`clear_memory_cache`."""
        cls.clear_memory_cache()

    def _remember(self, key: tuple, frames: list[FrameAnalysis]) -> None:
        size = sum(
            getattr(frame_map, 'nbytes', 0)
            for frame in frames
            for frame_map in (frame.person_map, frame.foreground_map,
                              frame.clutter_map, frame.motion_map,
                              frame.face_map, frame.product_map, frame.gray_map,
                              frame.text_gray_map)
        )
        self._cache.pop(key, None)
        if size > self.CACHE_MAX_BYTES:
            return  # Large jobs remain usable without being retained afterward.
        while self._cache and (
            len(self._cache) >= self.CACHE_MAX_ENTRIES
            or sum(entry[2] for entry in self._cache.values()) + size > self.CACHE_MAX_BYTES
        ):
            self._cache.popitem(last=False)
        self._cache[key] = (frames, self.device, size)

    def __init__(
        self,
        config: VisionConfig,
        *,
        analysis_cache: AnalysisCache | None = None,
    ) -> None:
        self.config = config
        self.device = "unknown"
        self.elapsed_seconds = 0.0
        self.cache_hit = False
        self.analysis_cache = analysis_cache or AnalysisCache()
        self.analysis_manifest: AnalysisManifest | None = None
        self.analysis_cache_diagnostics: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "key": "",
            "hit": False,
            "path": "",
            "load_seconds": 0.0,
            "write_seconds": 0.0,
            "invalidation_reason": "not_run",
            "frame_count": 0,
        }

    def analyze(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
    ) -> list[FrameAnalysis]:
        path = Path(video_path)
        manifest = build_analysis_manifest(path, video_info, self.config)
        self.analysis_manifest = manifest
        cache_key = (manifest.key,)
        cache_path = self.analysis_cache.data_path(manifest.key)
        cached = self._cache.get(cache_key)
        if cached is not None:
            frames, self.device, _size = cached
            self._cache.move_to_end(cache_key)
            self.elapsed_seconds = 0.0
            self.cache_hit = True
            self.analysis_cache_diagnostics = {
                "schema_version": manifest.schema_version,
                "key": manifest.key,
                "hit": True,
                "path": str(cache_path.resolve()),
                "load_seconds": 0.0,
                "write_seconds": 0.0,
                "invalidation_reason": None,
                "frame_count": len(frames),
                "source": "memory",
            }
            return frames

        persistent = self.analysis_cache.load(manifest)
        if persistent.hit:
            frames = list(persistent.frames or ())
            self.device = persistent.producer_device
            self.elapsed_seconds = 0.0
            self.cache_hit = True
            self._remember(cache_key, frames)
            self.analysis_cache_diagnostics = {
                "schema_version": manifest.schema_version,
                "key": manifest.key,
                "hit": True,
                "path": str(persistent.path.resolve()),
                "load_seconds": round(persistent.load_seconds, 6),
                "write_seconds": 0.0,
                "invalidation_reason": None,
                "frame_count": len(frames),
                "source": "persistent",
            }
            return frames

        self.cache_hit = False

        try:
            import cv2
            import numpy as np
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Smart placement requires ultralytics, opencv-python-headless, and numpy."
            ) from exc

        started = time.perf_counter()
        requested_device = self.config.device
        if requested_device is None:
            requested_device = 0 if torch.cuda.is_available() else "cpu"
        self.device = (
            f"cuda:{requested_device}" if isinstance(requested_device, int)
            else str(requested_device)
        )
        model = YOLO(self.config.model_name)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            del model
            raise RuntimeError(f"Could not open video for visual analysis: {path}")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or video_info.fps or 30.0)
        target_fps = min(max(0.1, self.config.analysis_fps), source_fps)

        analysis_width, analysis_height = _scaled_size(
            video_info.width,
            video_info.height,
            self.config.long_side,
        )
        map_width, map_height = _scaled_size(
            video_info.width,
            video_info.height,
            self.config.map_long_side,
        )
        analyses: list[FrameAnalysis] = []
        previous_gray = None
        previous_histogram = None
        previous_sampled_gray = None
        frame_index = -1
        last_timestamp = -1.0
        next_sample = 0.0

        face_detector = None
        if self.config.face_detection:
            model_path = Path(self.config.face_model_path)
            if model_path.exists():
                try:
                    face_detector = cv2.FaceDetectorYN.create(
                        str(model_path.resolve()),
                        "",
                        (analysis_width, analysis_height),
                        float(self.config.face_confidence),
                        0.3,
                        5000,
                    )
                except Exception as exc:
                    import logging
                    logging.getLogger("src._1_understanding.vision").warning(
                        "Failed to initialize YuNet face detector from %s: %s", model_path, exc
                    )
                    face_detector = None
            else:
                import logging
                logging.getLogger("src._1_understanding.vision").warning(
                    "YuNet face model not found at %s. Using conservative upper-person fallback.", model_path
                )

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                # Frame count / average FPS is not the media clock on VFR clips.
                timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                if not isfinite(timestamp) or timestamp <= last_timestamp:
                    timestamp = max(frame_index / source_fps, last_timestamp + 1 / source_fps)
                last_timestamp = timestamp
                reduced = cv2.resize(
                    frame,
                    (analysis_width, analysis_height),
                    interpolation=cv2.INTER_AREA,
                )
                gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
                histogram = cv2.calcHist([cv2.cvtColor(reduced, cv2.COLOR_BGR2HSV)],
                                        [0, 1], None, [24, 16], [0, 180, 0, 256])
                cv2.normalize(histogram, histogram)
                scene_cut = False
                if previous_gray is not None:
                    difference = float(cv2.absdiff(gray, previous_gray).mean()) / 255.0
                    scene_cut = (difference >= self.config.scene_cut_threshold
                                 or (difference >= .08 and cv2.compareHist(
                                     previous_histogram, histogram, cv2.HISTCMP_BHATTACHARYYA
                                 ) >= self.config.scene_cut_threshold))
                previous_gray, previous_histogram = gray, histogram
                # Cuts must be analyzed at their exact decoded frame, even
                # between the regular, more expensive segmentation samples.
                if timestamp + 1e-6 < next_sample and not scene_cut:
                    continue
                next_sample = timestamp + 1 / target_fps
                classes_to_predict = list(set([0] + list(self.config.foreground_class_ids) + list(self.config.product_class_ids)))
                result = model.predict(
                    source=reduced,
                    classes=classes_to_predict,
                    conf=self.config.confidence,
                    imgsz=self.config.long_side,
                    device=requested_device,
                    verbose=False,
                )[0]
                person, foreground, confidence, foreground_type, product, product_boxes = (
                    _extract_foreground_and_products(
                        result,
                        analysis_width,
                        analysis_height,
                        self.config.person_dilation,
                        set(self.config.foreground_class_ids),
                        set(self.config.product_class_ids),
                        self.config.foreground_min_area_ratio,
                        cv2,
                        np,
                    )
                )
                face_directions = []
                face_mask, face_boxes = _extract_face_and_head_evidence(
                    reduced,
                    person,
                    face_detector,
                    self.config.face_confidence,
                    self.config.face_margin_x,
                    self.config.face_margin_y,
                    cv2,
                    np,
                    face_directions_out=face_directions,
                )
                clutter = cv2.Canny(gray, 100, 200)
                if previous_sampled_gray is None or scene_cut:
                    motion = np.zeros_like(gray)
                else:
                    motion = cv2.absdiff(gray, previous_sampled_gray)
                previous_sampled_gray = gray

                chroma = _extract_chromatic_evidence(reduced, person, cv2, np)

                analyses.append(FrameAnalysis(
                    timestamp=timestamp,
                    frame_index=frame_index,
                    map_width=map_width,
                    map_height=map_height,
                    person_map=_reduce_map(person, map_width, map_height, cv2),
                    foreground_map=_reduce_map(
                        foreground,
                        map_width,
                        map_height,
                        cv2,
                    ),
                    foreground_type=foreground_type,
                    clutter_map=_reduce_map(clutter, map_width, map_height, cv2),
                    motion_map=_reduce_map(motion, map_width, map_height, cv2),
                    person_confidence=confidence,
                    scene_cut=scene_cut,
                    face_map=_reduce_map(face_mask, map_width, map_height, cv2),
                    face_boxes=face_boxes,
                    product_map=_reduce_map(product, map_width, map_height, cv2),
                    product_boxes=tuple(product_boxes),
                    gray_map=_reduce_map(gray, map_width, map_height, cv2),
                    text_gray_map=cv2.cvtColor(cv2.resize(frame, _scaled_size(
                        video_info.width, video_info.height, 960),
                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY),
                    chroma=chroma,
                    face_directions=tuple(face_directions),
                ))
        finally:
            capture.release()
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not analyses:
            raise RuntimeError("Visual analysis produced no sampled frames.")
        self.elapsed_seconds = time.perf_counter() - started
        self._remember(cache_key, analyses)
        written = self.analysis_cache.write(
            manifest, analyses, producer_device=self.device
        )
        self.analysis_cache_diagnostics = {
            "schema_version": manifest.schema_version,
            "key": manifest.key,
            "hit": False,
            "path": str(written.path.resolve()),
            "load_seconds": round(persistent.load_seconds, 6),
            "write_seconds": round(written.write_seconds, 6),
            "invalidation_reason": persistent.invalidation_reason,
            "frame_count": len(analyses),
            "source": "computed",
        }
        if written.error is not None:
            self.analysis_cache_diagnostics["write_error"] = written.error
        return analyses


def _scaled_size(width: int, height: int, long_side: int) -> tuple[int, int]:
    scale = min(1.0, max(1, long_side) / max(width, height))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _combined_foreground_masks(
    result,
    width: int,
    height: int,
    person_dilation: int,
    foreground_class_ids: set[int],
    min_area_ratio: float,
    cv2,
    np,
):
    """Split one YOLO result into person-only and useful-foreground unions (legacy 4-tuple)."""
    person, foreground, confidence, foreground_type, _product, _boxes = (
        _extract_foreground_and_products(
            result,
            width,
            height,
            person_dilation,
            foreground_class_ids,
            set(),
            min_area_ratio,
            cv2,
            np,
        )
    )
    return person, foreground, confidence, foreground_type


def _extract_foreground_and_products(
    result,
    width: int,
    height: int,
    person_dilation: int,
    foreground_class_ids: set[int],
    product_class_ids: set[int],
    min_area_ratio: float,
    cv2,
    np,
) -> tuple[np.ndarray, np.ndarray, float, str, np.ndarray, list[tuple[float, float, float, float]]]:
    """Split YOLO detections into person, foreground, product channels, and product boxes."""
    person = np.zeros((height, width), dtype=np.uint8)
    foreground = np.zeros((height, width), dtype=np.uint8)
    product = np.zeros((height, width), dtype=np.uint8)
    product_boxes: list[tuple[float, float, float, float]] = []
    confidence = 0.0
    has_person = False
    has_product = False
    has_object = False

    if (
        result.masks is not None
        and len(result.masks.data)
        and result.boxes is not None
        and len(result.boxes.cls)
    ):
        masks = result.masks.data.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        confidences = result.boxes.conf.detach().cpu().numpy()
        xyxyn = getattr(result.boxes, "xyxyn", None)
        xyxyn_arr = xyxyn.detach().cpu().numpy() if xyxyn is not None else None

        for idx, (mask, class_id, detection_confidence) in enumerate(zip(
            masks,
            classes,
            confidences,
        )):
            resized = cv2.resize(
                mask,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            binary = (resized >= 0.5).astype(np.uint8) * 255
            area_ratio = float(np.count_nonzero(binary)) / max(1, binary.size)
            if class_id == 0:
                person = np.maximum(person, binary)
                confidence = max(confidence, float(detection_confidence))
                has_person = True
            if class_id in foreground_class_ids and (
                class_id == 0 or area_ratio >= min_area_ratio
            ):
                foreground = np.maximum(foreground, binary)
                if class_id != 0:
                    has_object = True
            if class_id in product_class_ids and area_ratio >= min_area_ratio:
                product = np.maximum(product, binary)
                has_product = True
                if xyxyn_arr is not None and idx < len(xyxyn_arr):
                    b = xyxyn_arr[idx]
                    product_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                else:
                    ys, xs = np.where(binary > 0)
                    if len(xs) > 0:
                        product_boxes.append((
                            float(xs.min()) / width,
                            float(ys.min()) / height,
                            float(xs.max() + 1) / width,
                            float(ys.max() + 1) / height,
                        ))

    if person_dilation > 0 and person.any():
        size = max(1, int(person_dilation))
        kernel = np.ones((size, size), dtype=np.uint8)
        person_dilated = cv2.dilate(person, kernel, iterations=1)
    else:
        person_dilated = person

    foreground = np.maximum(foreground, person_dilated)
    foreground = np.maximum(foreground, product)

    foreground_type = (
        "product" if has_product and not has_person
        else "mixed" if has_person and (has_object or has_product)
        else "person" if has_person
        else "object" if has_object
        else "none"
    )
    return person_dilated, foreground, confidence, foreground_type, product, product_boxes


def _extract_face_and_head_evidence(
    reduced_bgr: np.ndarray,
    person_mask: np.ndarray,
    face_detector: Any,
    face_confidence: float,
    face_margin_x: float,
    face_margin_y: float,
    cv2: Any,
    np: Any,
    *,
    face_directions_out: list | None = None,
) -> tuple[np.ndarray, tuple[tuple[float, float, float, float], ...]]:
    """Produce protected face evidence through per-person hybrid matching.
    
    For each visible person:
    - If a reliable YuNet face exists near that person, use the expanded real face box.
    - If no face was detected for that person, use conservative upper-person fallback only for that person.
    - Any reliable faces detected without a matched person body are also protected.
    """
    h, w = reduced_bgr.shape[:2]
    face_mask = np.zeros((h, w), dtype=np.uint8)
    protected_boxes: list[tuple[float, float, float, float]] = []

    yunet_faces: list[tuple[float, float, float, float, float, float, float]] = []
    if face_detector is not None:
        try:
            face_detector.setInputSize((w, h))
            _, detections = face_detector.detect(reduced_bgr)
            if detections is not None:
                for d in detections:
                    score = float(d[-1])
                    if score >= face_confidence:
                        fx, fy, fw, fh = float(d[0]), float(d[1]), float(d[2]), float(d[3])
                        if fw <= 0 or fh <= 0:
                            continue
                        mw = fw * face_margin_x
                        mh = fh * face_margin_y
                        ex0 = max(0.0, fx - mw)
                        ey0 = max(0.0, fy - mh)
                        ex1 = min(float(w), fx + fw + mw)
                        ey1 = min(float(h), fy + fh + mh)
                        fcx = fx + fw / 2.0
                        fcy = fy + fh / 2.0
                        yunet_faces.append((ex0, ey0, ex1, ey1, fcx, fcy, score))
                        if face_directions_out is not None and len(d) >= 15:
                            from src.core.models import FaceDirectionEvidence
                            facing = _face_facing_direction(d)
                            face_directions_out.append(FaceDirectionEvidence(
                                (ex0/w, ey0/h, ex1/w, ey1/h), facing, score))
        except Exception as exc:
            import logging
            logging.getLogger("src._1_understanding.vision").warning(
                "YuNet face detection failed; using conservative fallback: %s", exc
            )
            yunet_faces.clear()
            if face_directions_out is not None:
                face_directions_out.clear()

    matched_face_indices: set[int] = set()

    if person_mask is not None and person_mask.any():
        binary_person = np.where(person_mask >= 128, 1, 0).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_person, connectivity=8
        )
        total_pixels = w * h

        # 1. Collect substantial connected person components
        components: list[dict[str, Any]] = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area <= 0 or (area / total_pixels) < 0.005:
                continue
            px = int(stats[i, cv2.CC_STAT_LEFT])
            py = int(stats[i, cv2.CC_STAT_TOP])
            pw = int(stats[i, cv2.CC_STAT_WIDTH])
            ph = int(stats[i, cv2.CC_STAT_HEIGHT])
            components.append({
                "label": i,
                "px": px,
                "py": py,
                "pw": pw,
                "ph": ph,
                "area": area,
                "cx": px + pw / 2.0,
                "cy": py + ph / 2.0,
            })

        # 2. Match real YuNet faces to components
        comp_matched_faces: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        for comp in components:
            px, py, pw, ph = comp["px"], comp["py"], comp["pw"], comp["ph"]
            matched = []
            for f_idx, (ex0, ey0, ex1, ey1, fcx, fcy, score) in enumerate(yunet_faces):
                if (px - 20 <= fcx <= px + pw + 20) and (py - 20 <= fcy <= py + ph * 0.75):
                    matched.append((f_idx, (ex0, ey0, ex1, ey1)))
                    matched_face_indices.add(f_idx)
            comp_matched_faces[comp["label"]] = matched

        # 3. Process components: use real faces or evaluate relative fallback eligibility
        for comp in components:
            lbl = comp["label"]
            px, py, pw, ph = comp["px"], comp["py"], comp["pw"], comp["ph"]
            matched = comp_matched_faces[lbl]

            if matched:
                for f_idx, (ex0, ey0, ex1, ey1) in matched:
                    cv2.rectangle(
                        face_mask,
                        (int(round(ex0)), int(round(ey0))),
                        (int(round(ex1)), int(round(ey1))),
                        255,
                        -1,
                    )
                    protected_boxes.append((ex0 / w, ey0 / h, ex1 / w, ey1 / h))
            else:
                # No face detected for this component; evaluate fallback eligibility
                is_eligible = True

                # Rule 1: Real face dominance / proximity
                # If a real face already exists in the same or nearby vertical column above this component,
                # this component is a lower torso, arm, lap, or knee belonging to that person.
                for f_idx, (ex0, ey0, ex1, ey1, fcx, fcy, score) in enumerate(yunet_faces):
                    h_tolerance = max(40.0, 0.6 * pw)
                    if (px - h_tolerance <= fcx <= px + pw + h_tolerance) and (fcy < py + 0.20 * ph):
                        is_eligible = False
                        break

                # Rule 2: Topmost substantial component in region
                # If another substantial person component exists above this component with significant horizontal overlap,
                # this component is a lower body part (e.g. arm/knee below torso), NOT a head.
                if is_eligible:
                    for other in components:
                        if other["label"] == lbl:
                            continue
                        x_left = max(px, other["px"])
                        x_right = min(px + pw, other["px"] + other["pw"])
                        overlap_w = max(0, x_right - x_left)
                        min_w = max(1, min(pw, other["pw"]))
                        if (overlap_w / min_w > 0.20) and (other["py"] < py - 10):
                            is_eligible = False
                            break

                # Rule 3: Plausible geometry (reject thin horizontal boundary slivers)
                if is_eligible and (ph < 15 or (pw / max(1, ph)) > 4.5):
                    is_eligible = False

                if is_eligible:
                    comp_mask = (labels == lbl).astype(np.uint8) * 255
                    comp_head = derive_upper_person_region(comp_mask)
                    face_mask = np.maximum(face_mask, comp_head)
                    protected_boxes.append((
                        px / w,
                        py / h,
                        (px + pw) / w,
                        min(1.0, (py + ph * 0.40) / h),
                    ))

    # Protect any detected face not matched to a person
    for f_idx, (ex0, ey0, ex1, ey1, fcx, fcy, score) in enumerate(yunet_faces):
        if f_idx not in matched_face_indices:
            cv2.rectangle(
                face_mask,
                (int(round(ex0)), int(round(ey0))),
                (int(round(ex1)), int(round(ey1))),
                255,
                -1,
            )
            protected_boxes.append((ex0 / w, ey0 / h, ex1 / w, ey1 / h))

    return face_mask, tuple(protected_boxes)


def _face_facing_direction(detection):
    """Coarse yaw from existing YuNet eye/nose landmarks in screen space.

    Frontal/degenerate evidence stays unknown for side preference. This does
    not estimate gaze, infer an active speaker, or run another model.
    """
    from math import hypot, isfinite
    points = [float(v) for v in detection[4:10]]
    if len(points) != 6 or not all(isfinite(v) for v in points):
        return "front"
    ax, ay, bx, by, nx, ny = points
    eye_width = hypot(bx-ax, by-ay)
    if eye_width < 2 or not (detection[0] <= nx <= detection[0]+detection[2]
                            and detection[1] <= ny <= detection[1]+detection[3]):
        return "front"
    offset = (nx-(ax+bx)/2)/eye_width
    return "right" if offset >= .15 else "left" if offset <= -.15 else "front"


def _reduce_map(frame_map, width: int, height: int, cv2):
    reduced = cv2.resize(frame_map, (width, height), interpolation=cv2.INTER_AREA)
    return reduced.astype("uint8", copy=False)


def generate_subject_mask(
    person_mask: np.ndarray,
    target_shape: tuple[int, int] | None = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """Generate a clean binary matte for the primary subject."""
    import cv2
    import numpy as np

    if person_mask is None:
        h, w = target_shape if target_shape is not None else (100, 100)
        return np.zeros((h, w), dtype=np.uint8)

    mask = person_mask.copy()
    if target_shape is not None and mask.shape[:2] != target_shape:
        mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)

    # Handle float masks in [0.0, 1.0]
    if np.issubdtype(mask.dtype, np.floating):
        binary = np.where(mask >= threshold, 255, 0).astype(np.uint8)
    else:
        # For integer/uint8: check if maximum value is <= 1 (binary 0/1 tensor)
        max_val = int(mask.max()) if mask.size > 0 else 0
        if max_val <= 1:
            binary = np.where(mask >= 1, 255, 0).astype(np.uint8)
        else:
            thresh_val = int(threshold * 255) if threshold <= 1.0 else int(threshold)
            binary = np.where(mask >= thresh_val, 255, 0).astype(np.uint8)

    return binary


def generate_subject_outline(
    frame: np.ndarray,
    subject_mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
    fill_alpha: float = 0.18,
) -> np.ndarray:
    """Render a clean contour and optional subtle semi-transparent fill around the subject."""
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    binary = generate_subject_mask(subject_mask, target_shape=(h, w))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output = frame.copy()
    if not contours:
        return output

    if fill_alpha > 0.0:
        overlay = output.copy()
        cv2.drawContours(overlay, contours, -1, color, -1)
        cv2.addWeighted(overlay, fill_alpha, output, 1.0 - fill_alpha, 0, output)

    cv2.drawContours(output, contours, -1, color, thickness, cv2.LINE_AA)
    return output


def generate_foreground_cutout(
    frame: np.ndarray,
    subject_mask: np.ndarray,
    feather_radius: int = 5,
) -> np.ndarray:
    """Generate a 4-channel BGRA transparent PNG cutout of the detected subject."""
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    binary = generate_subject_mask(subject_mask, target_shape=(h, w))

    if feather_radius > 0:
        ksize = feather_radius * 2 + 1
        alpha = cv2.GaussianBlur(binary, (ksize, ksize), 0)
    else:
        alpha = binary

    return np.dstack([frame, alpha])


def composite_text_behind_subject(
    background_frame: np.ndarray,
    subject_cutout_bgra: np.ndarray,
    text_layer_bgr_or_bgra: np.ndarray,
) -> np.ndarray:
    """Composite text behind the foreground subject."""
    import numpy as np

    h, w = background_frame.shape[:2]
    bg_with_text = background_frame.copy()

    # Composite text onto background
    if text_layer_bgr_or_bgra.shape[2] == 4:
        text_alpha = text_layer_bgr_or_bgra[:, :, 3].astype(np.float32) / 255.0
        text_bgr = text_layer_bgr_or_bgra[:, :, :3].astype(np.float32)
        text_alpha_3c = np.dstack([text_alpha, text_alpha, text_alpha])
        bg_with_text = (
            text_bgr * text_alpha_3c + bg_with_text.astype(np.float32) * (1.0 - text_alpha_3c)
        ).astype(np.uint8)
    else:
        text_mask = (text_layer_bgr_or_bgra > 0).any(axis=2)
        bg_with_text[text_mask] = text_layer_bgr_or_bgra[text_mask]

    # Composite foreground cutout over bg_with_text
    cutout_bgr = subject_cutout_bgra[:, :, :3].astype(np.float32)
    fg_alpha = subject_cutout_bgra[:, :, 3].astype(np.float32) / 255.0
    fg_alpha_3c = np.dstack([fg_alpha, fg_alpha, fg_alpha])

    composite = (
        cutout_bgr * fg_alpha_3c + bg_with_text.astype(np.float32) * (1.0 - fg_alpha_3c)
    ).astype(np.uint8)

    return composite


def _extract_chromatic_evidence(
    reduced_bgr: Any,
    person_mask: Any | None,
    cv2: Any,
    np: Any,
) -> FrameChromaticEvidence:
    """Extract compact perceptual color and saturation evidence from reduced frame."""
    h, w = reduced_bgr.shape[:2]
    target_w, target_h = 160, 90
    if (w, h) != (target_w, target_h):
        small = cv2.resize(reduced_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        small = reduced_bgr

    # 1. Perceptual Lightness & Warm/Cool tendency via CIE Lab
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0].astype(np.float32)
    a_channel = lab[:, :, 1].astype(np.float32) - 128.0
    b_channel = lab[:, :, 2].astype(np.float32) - 128.0

    mean_lightness = float(np.mean(l_channel)) * (100.0 / 255.0)
    # b > 0 is yellow/amber (warm), b < 0 is blue (cool); a > 0 is magenta/red (warm)
    warm_signal = np.mean(b_channel * 0.75 + a_channel * 0.25)
    warm_cool_score = float(np.clip(warm_signal / 35.0, -1.0, 1.0))

    # 2. Saturation via HSV
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1].astype(np.float32) / 255.0
    mean_saturation = float(np.mean(s_channel))

    # 3. Colorfulness (Hasler-Süsstrunk metric)
    r = small[:, :, 2].astype(np.float32)
    g = small[:, :, 1].astype(np.float32)
    b = small[:, :, 0].astype(np.float32)
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    colorfulness = float(
        np.sqrt(np.var(rg) + np.var(yb)) + 0.3 * np.sqrt(np.mean(rg)**2 + np.mean(yb)**2)
    )

    # 4. Dominant Colors (Background-prioritized, quantized)
    if person_mask is not None:
        person_small = cv2.resize(person_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        valid_mask = (person_small == 0) & (l_channel > 20) & (l_channel < 240)
    else:
        valid_mask = (l_channel > 20) & (l_channel < 240)

    if np.count_nonzero(valid_mask) < 200:
        valid_mask = (l_channel > 15) & (l_channel < 245)

    if np.count_nonzero(valid_mask) < 50:
        pixels = small.reshape(-1, 3)
    else:
        pixels = small[valid_mask]

    # Deterministic color quantization (4-bit per channel: 16 bins per channel = 4096 bins)
    r_pix = pixels[:, 2] // 16
    g_pix = pixels[:, 1] // 16
    b_pix = pixels[:, 0] // 16
    bin_ids = (r_pix.astype(np.int32) << 8) | (g_pix.astype(np.int32) << 4) | b_pix.astype(np.int32)
    counts = np.bincount(bin_ids, minlength=4096)
    top_bins = np.argsort(counts)[::-1]

    dominant_colors: list[str] = []
    for bin_id in top_bins:
        if counts[bin_id] == 0:
            break
        in_bin = (bin_ids == bin_id)
        if not np.any(in_bin):
            continue
        bin_pixels = pixels[in_bin]
        med_bgr = np.median(bin_pixels, axis=0).astype(int)
        hex_code = f"#{med_bgr[2]:02x}{med_bgr[1]:02x}{med_bgr[0]:02x}".upper()
        if not any(hex_code == d for d in dominant_colors):
            dominant_colors.append(hex_code)
        if len(dominant_colors) >= 4:
            break

    return FrameChromaticEvidence(
        mean_lightness=round(mean_lightness, 2),
        mean_saturation=round(mean_saturation, 4),
        warm_cool_score=round(warm_cool_score, 4),
        colorfulness=round(colorfulness, 2),
        dominant_colors=tuple(dominant_colors),
    )
