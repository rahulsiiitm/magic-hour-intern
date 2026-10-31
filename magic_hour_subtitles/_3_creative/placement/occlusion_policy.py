"""Behind-subject decisions and dense temporal person-mask utilities."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, replace
from math import ceil

import cv2
import numpy as np

from magic_hour_subtitles.core.models import (
    CaptionPlan,
    FrameAnalysis,
    OcclusionDecision,
    PlacementPlan,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)
from .placement import region_score


MIN_TEXT_INTERSECTION = 0.02
SWEET_SPOT_MIN = 0.08
SWEET_SPOT_MAX = 0.28
MAX_DEMO_OPPORTUNITIES = 6
OCCLUSION_HEAD_TOLERANCE = 0.05
MAX_DILATION_RADIUS = 4
MAX_FEATHER_KERNEL = 9
MAX_DROPOUT_FRAMES = 2


@dataclass
class MaskStabilizationStats:
    """Runtime-only diagnostics populated while dense masks are consumed."""

    requested_frames: int = 0
    available_frames: int = 0
    reused_frames: int = 0
    fallback_frames: int = 0
    malformed_frames: int = 0


def decide_occlusion(
    caption_plan: CaptionPlan,
    *,
    has_mask: bool,
    person_overlap: float,
    caption_occlusion: float,
    min_overlap: float,
    max_occlusion: float,
    meaningful_word_count: int | None = None,
    placement_opportunity_score: float = 0.0,
    foreground_overlap: float | None = None,
    foreground_type: str = "person",
    head_overlap: float = 0.0,
    max_head_overlap: float = OCCLUSION_HEAD_TOLERANCE,
) -> OcclusionDecision:
    """Apply conservative readability gates to one caption."""
    meaningful_count = (
        _meaningful_word_count(caption_plan)
        if meaningful_word_count is None
        else meaningful_word_count
    )
    activation_overlap = (
        person_overlap if foreground_overlap is None else foreground_overlap
    )
    opportunity_score = occlusion_opportunity_score(
        activation_overlap,
        caption_occlusion,
        meaningful_count,
        placement_opportunity_score,
    )
    rejection_code = ""
    if not has_mask:
        enabled = False
        reason = "no-foreground"
        rejection_code = "mask_unavailable"
    elif head_overlap > max_head_overlap:
        enabled = False
        reason = "protected-head-region"
        rejection_code = "head_overlap"
    elif activation_overlap < min_overlap:
        enabled = False
        reason = "overlap-too-low"
        rejection_code = "low_overlap"
    elif caption_occlusion < MIN_TEXT_INTERSECTION:
        enabled = False
        reason = "overlap-too-low"
        rejection_code = "low_overlap"
    elif caption_occlusion > max_occlusion:
        enabled = False
        reason = f"overlap-too-high ({caption_occlusion:.0%} hidden)"
        rejection_code = "high_occlusion"
    elif meaningful_count < 2 and caption_occlusion < 0.14:
        enabled = False
        reason = "caption too short for a visible controlled overlap"
        rejection_code = "too_short"
    else:
        enabled = True
        reason = (
            "natural-overlap-sweet-spot"
            if SWEET_SPOT_MIN <= caption_occlusion <= SWEET_SPOT_MAX
            else "natural-readable-overlap"
        )
    return OcclusionDecision(
        caption_plan=caption_plan,
        enabled=enabled,
        person_overlap=float(person_overlap),
        caption_occlusion=float(caption_occlusion),
        reason=reason,
        opportunity_score=opportunity_score,
        rejection_code=rejection_code,
        foreground_overlap=float(activation_overlap),
        foreground_type=foreground_type if has_mask else "none",
        head_overlap=float(head_overlap),
        head_safe=head_overlap <= max_head_overlap,
    )


def occlusion_opportunity_score(
    person_overlap: float,
    text_occlusion: float,
    meaningful_word_count: int,
    placement_score: float = 0.0,
) -> float:
    """Score visible, readable partial overlaps without relaxing hard gates."""
    if SWEET_SPOT_MIN <= text_occlusion <= SWEET_SPOT_MAX:
        text_score = 1.0
    elif MIN_TEXT_INTERSECTION <= text_occlusion < SWEET_SPOT_MIN:
        text_score = (
            (text_occlusion - MIN_TEXT_INTERSECTION)
            / (SWEET_SPOT_MIN - MIN_TEXT_INTERSECTION)
        )
    elif SWEET_SPOT_MAX < text_occlusion <= 0.45:
        text_score = 1.0 - (
            (text_occlusion - SWEET_SPOT_MAX) / (0.45 - SWEET_SPOT_MAX)
        )
    else:
        text_score = 0.0

    if 0.10 <= person_overlap <= 0.30:
        person_score = 1.0
    elif person_overlap < 0.10:
        person_score = max(0.0, person_overlap / 0.10)
    else:
        person_score = max(0.0, 1.0 - (person_overlap - 0.30) / 0.30)
    length_score = 1.0 if meaningful_word_count >= 3 else (
        0.85 if meaningful_word_count == 2 else 0.35
    )
    return float(np.clip(
        0.65 * text_score
        + 0.15 * person_score
        + 0.10 * length_score
        + 0.10 * np.clip(placement_score, 0.0, 1.0),
        0.0,
        1.0,
    ))


class TemporalMaskProvider:
    """Interpolate sampled reduced person masks and clean them at output size."""

    def __init__(
        self,
        analyses: list[FrameAnalysis],
        *,
        output_width: int,
        output_height: int,
        dilate: int = 2,
        blur: int = 5,
        mask_kind: str = "foreground",
        min_confidence: float = 0.0,
    ) -> None:
        self.analyses = sorted(analyses, key=lambda frame: frame.timestamp)
        self.timestamps = [frame.timestamp for frame in self.analyses]
        self.output_width = output_width
        self.output_height = output_height
        self.dilate = max(0, int(dilate))
        self.blur = max(0, int(blur))
        self.mask_kind = mask_kind
        self.min_confidence = min_confidence

    def reduced_mask_at(self, timestamp: float) -> np.ndarray | None:
        if not self.analyses:
            return None
        if timestamp <= self.timestamps[0]:
            return _available_mask(self._frame_mask(self.analyses[0]))
        if timestamp >= self.timestamps[-1]:
            return _available_mask(self._frame_mask(self.analyses[-1]))

        right_index = bisect_right(self.timestamps, timestamp)
        left = self.analyses[right_index - 1]
        right = self.analyses[right_index]
        left_mask = _available_mask(self._frame_mask(left))
        right_mask = _available_mask(self._frame_mask(right))
        if left_mask is None and right_mask is None:
            return None
        if left_mask is None or right_mask is None:
            # A sampled dropout owns the nearer half of its interval. Dense
            # output applies the bounded two-frame retention rule below.
            nearest_left = timestamp - left.timestamp <= right.timestamp - timestamp
            return left_mask if nearest_left else right_mask
        if right_mask.shape != left_mask.shape:
            right_mask = cv2.resize(
                right_mask,
                (left_mask.shape[1], left_mask.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        if right.scene_cut or right.timestamp <= left.timestamp:
            return left_mask if timestamp - left.timestamp <= right.timestamp - timestamp else right_mask

        weight = (timestamp - left.timestamp) / (right.timestamp - left.timestamp)
        blended = (
            left_mask.astype(np.float32) * (1.0 - weight)
            + right_mask.astype(np.float32) * weight
        )
        return np.rint(np.clip(blended, 0, 255)).astype(np.uint8)

    def mask_at(self, timestamp: float) -> np.ndarray | None:
        reduced = self.reduced_mask_at(timestamp)
        if reduced is None:
            return None
        try:
            return clean_person_mask(
                reduced,
                self.output_width,
                self.output_height,
                dilate=self.dilate,
                blur=self.blur,
            )
        except (ValueError, cv2.error):
            return None

    def scene_cut_between(self, start: float, end: float) -> bool:
        """Return whether stabilization state must reset in this interval."""
        if end < start:
            start, end = end, start
        first = bisect_right(self.timestamps, start)
        last = bisect_right(self.timestamps, end)
        return any(frame.scene_cut for frame in self.analyses[first:last])

    def _frame_mask(self, frame: FrameAnalysis):
        if self.min_confidence and (not np.isfinite(frame.person_confidence)
                                   or frame.person_confidence < self.min_confidence):
            return None
        if self.mask_kind == "person":
            return frame.person_map
        foreground = frame.foreground_map
        if isinstance(foreground, np.ndarray) and foreground.size:
            return foreground
        return frame.person_map


class OcclusionPlanner:
    """Estimate actual rendered-text occlusion for every placed caption."""

    def __init__(
        self,
        video: VideoInfo,
        style: StyleConfig,
        analyses: list[FrameAnalysis],
        *,
        min_overlap: float = 0.10,
        max_occlusion: float = 0.45,
    ) -> None:
        self.video = video
        # Load rasterization only when planning occlusion, after module setup.
        from ..._5_render.renderer import SubtitleRenderer
        self.renderer = SubtitleRenderer(video, style)
        self.analyses = analyses
        self.min_overlap = min_overlap
        self.max_occlusion = max_occlusion
        self.provider = TemporalMaskProvider(
            analyses,
            output_width=video.width,
            output_height=video.height,
            dilate=0,
            blur=0,
        )

    def plan(
        self,
        placements: list[PlacementPlan],
        representative_states: list[SubtitleState],
    ) -> list[OcclusionDecision]:
        if len(placements) != len(representative_states):
            raise ValueError("Every placement requires one representative subtitle state.")
        decisions: list[OcclusionDecision] = []
        for placement_plan, state in zip(placements, representative_states):
            decisions.append(self._plan_one(placement_plan, state))
        return self._prefer_meaningful_opportunities(decisions)

    @staticmethod
    def _prefer_meaningful_opportunities(
        decisions: list[OcclusionDecision],
    ) -> list[OcclusionDecision]:
        enabled_indices = [
            index for index, decision in enumerate(decisions) if decision.enabled
        ]
        limit = min(
            MAX_DEMO_OPPORTUNITIES,
            max(1, int(ceil(len(decisions) * 0.30))),
        )
        ranked = sorted(
            enabled_indices,
            key=lambda index: (
                _meaningful_word_count(decisions[index].caption_plan) >= 2,
                decisions[index].opportunity_score,
            ),
            reverse=True,
        )
        selected = set(ranked[:limit])
        return [
            decision
            if not decision.enabled or index in selected
            else replace(
                decision,
                enabled=False,
                reason="stronger readable opportunity preferred",
                rejection_code="lower_ranked",
            )
            for index, decision in enumerate(decisions)
        ]

    def _plan_one(
        self,
        placement_plan: PlacementPlan,
        state: SubtitleState,
    ) -> OcclusionDecision:
        plan = placement_plan.caption_plan
        duration = max(0.0, plan.caption.end - plan.caption.start)
        timestamps = [
            plan.caption.start + duration * fraction
            for fraction in (0.25, 0.50, 0.75)
        ]
        alpha = np.asarray(self.renderer.render(state), dtype=np.uint8)[:, :, 3]
        overlaps: list[float] = []
        text_occlusions: list[float] = []
        available_masks = 0

        for timestamp in timestamps:
            person = self.provider.reduced_mask_at(timestamp)
            if person is None or not np.any(person):
                continue
            available_masks += 1
            overlaps.append(region_score(person, placement_plan.placement, self.video))
            text_alpha = cv2.resize(
                alpha,
                (person.shape[1], person.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            text_pixels = text_alpha > 8
            text_count = int(np.count_nonzero(text_pixels))
            if text_count:
                hidden = np.count_nonzero(text_pixels & (person >= 128))
                text_occlusions.append(hidden / text_count)

        foreground_overlap = _robust(overlaps)
        person_overlap = placement_plan.person_overlaps.get(
            placement_plan.placement.name,
            0.0,
        )
        head_overlap = placement_plan.head_overlaps.get(
            placement_plan.placement.name,
            0.0,
        )
        caption_occlusion = _robust(text_occlusions)
        return decide_occlusion(
            plan,
            has_mask=available_masks >= 2,
            person_overlap=person_overlap,
            caption_occlusion=caption_occlusion,
            min_overlap=self.min_overlap,
            max_occlusion=self.max_occlusion,
            meaningful_word_count=_meaningful_word_count(plan),
            placement_opportunity_score=placement_plan.opportunity_score,
            foreground_overlap=foreground_overlap,
            foreground_type=placement_plan.foreground_type,
            head_overlap=head_overlap,
        )


def clean_person_mask(
    mask: np.ndarray,
    width: int,
    height: int,
    *,
    dilate: int = 2,
    blur: int = 5,
) -> np.ndarray:
    """Resize, close, lightly dilate, and feather a person mask."""
    valid = _valid_mask(mask)
    if valid is None:
        raise ValueError("Person mask must be a non-empty two-dimensional array.")
    interp = cv2.INTER_CUBIC if (width > valid.shape[1] and height > valid.shape[0]) else cv2.INTER_LINEAR
    resized = cv2.resize(valid, (width, height), interpolation=interp)
    binary = np.where(resized >= 128, 255, 0).astype(np.uint8)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    dilate = min(MAX_DILATION_RADIUS, max(0, int(dilate)))
    if dilate > 0:
        size = 2 * dilate + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        cleaned = cv2.dilate(cleaned, kernel, iterations=1)
    blur = min(MAX_FEATHER_KERNEL, max(0, int(blur)))
    if blur > 0:
        size = blur
        if size % 2 == 0:
            size += 1
        cleaned = cv2.GaussianBlur(cleaned, (size, size), 0)
    return cleaned.astype(np.uint8, copy=False)


def iter_dense_masks(
    provider: TemporalMaskProvider,
    decisions: list[OcclusionDecision],
    video: VideoInfo,
    *,
    max_fps: float = 30.0,
    stabilization: float = 0.15,
    max_dropout_frames: int = MAX_DROPOUT_FRAMES,
    stats: MaskStabilizationStats | None = None,
    active_intervals: list[tuple[float, float]] | None = None,
    require_continuity: bool = False,
) -> tuple[float, int, Iterator[np.ndarray]]:
    """Return dense masks with smoothing and a bounded two-frame hold."""
    fps = min(max(1.0, video.fps), max_fps)
    frame_count = max(1, int(ceil(video.duration * fps)))
    enabled = [decision for decision in decisions if decision.enabled]

    def generate() -> Iterator[np.ndarray]:
        previous: np.ndarray | None = None
        previous_timestamp: float | None = None
        dropout_frames = 0
        for frame_index in range(frame_count):
            timestamp = frame_index / fps
            active = (any(start <= timestamp < end for start,end in active_intervals)
                      if active_intervals is not None else any(
                decision.start <= timestamp <= decision.end
                for decision in enabled
            ))
            if stats is not None and active:
                stats.requested_frames += 1
            if (
                previous_timestamp is not None
                and provider.scene_cut_between(previous_timestamp, timestamp)
            ):
                previous = None
                dropout_frames = 0
            try:
                current = provider.mask_at(timestamp) if active else None
            except Exception:
                current = None
                if stats is not None and active:
                    stats.malformed_frames += 1
            if current is None:
                if active and previous is not None and dropout_frames < max_dropout_frames:
                    dropout_frames += 1
                    if stats is not None:
                        stats.reused_frames += 1
                    previous_timestamp = timestamp
                    yield previous.copy()
                    continue
                if active and require_continuity:
                    raise ValueError("Approved headline block has an unbounded foreground-mask dropout")
                previous = None
                dropout_frames = 0
                if stats is not None and active:
                    stats.fallback_frames += 1
                previous_timestamp = timestamp
                yield np.zeros(
                    (provider.output_height, provider.output_width),
                    dtype=np.uint8,
                )
                continue
            if current.shape != (provider.output_height, provider.output_width):
                previous = None
                dropout_frames = 0
                if stats is not None:
                    stats.malformed_frames += 1
                    stats.fallback_frames += 1
                previous_timestamp = timestamp
                yield np.zeros(
                    (provider.output_height, provider.output_width),
                    dtype=np.uint8,
                )
                continue
            if stats is not None:
                stats.available_frames += 1
            if previous is not None and stabilization > 0:
                current = cv2.addWeighted(
                    current,
                    1.0 - stabilization,
                    previous,
                    stabilization,
                    0,
                )
            previous = current
            previous_timestamp = timestamp
            dropout_frames = 0
            yield current

    return fps, frame_count, generate()


def _valid_mask(mask) -> np.ndarray | None:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.size == 0:
        return None
    return mask.astype(np.uint8, copy=False)


def _available_mask(mask) -> np.ndarray | None:
    valid = _valid_mask(mask)
    return valid if valid is not None and np.any(valid) else None


def _robust(values: list[float]) -> float:
    return float(np.percentile(values, 75.0)) if values else 0.0


def _meaningful_word_count(plan: CaptionPlan) -> int:
    return sum(
        1
        for word in plan.caption.words
        if any(character.isalnum() for character in word.text)
    )


def gate_hero_only_occlusion(decisions, analyses):
    """Hero-only occlusion (``behind_subject_hero_only``); never enable a rejected decision.

    Only a HERO block with at least two confident person frames may stay behind
    the subject. The reason/rejection codes keep their serialized Redline names.
    """
    result = []
    for decision in decisions:
        plan = decision.caption_plan
        evidence = [f for f in analyses if plan.caption.start <= f.timestamp <= plan.caption.end
                    and f.person_confidence >= .8 and f.foreground_map is not None]
        allowed = plan.design_intensity == 'HERO' and len(evidence) >= 2
        result.append(replace(decision, enabled=False, reason='redline:foreground-fallback',
                              rejection_code='redline_confidence_gate')
                      if decision.enabled and not allowed else decision)
    return result
