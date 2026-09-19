"""Canonical caption display intervals used by placement and occupancy QA."""

from __future__ import annotations

from typing import Sequence

from src.core.models import CaptionPlan


def resolve_caption_display_intervals(
    plans: Sequence[CaptionPlan],
    video_duration: float,
    cut_timestamps: Sequence[float] = (),
) -> tuple[tuple[float, float], ...]:
    """Return the production-visible interval owned by each caption.

    V3 holds the final revealed caption until the next caption begins (or EOF).
    A scene cut during a silent post-speech hold trims that tail at the cut; speech
    itself is never shortened.  Placement legality must use this same lifetime.
    """
    cuts = tuple(sorted(float(cut) for cut in cut_timestamps))
    intervals: list[tuple[float, float]] = []
    for index, plan in enumerate(plans):
        start = float(plan.caption.start)
        end = (
            float(plans[index + 1].caption.start)
            if index + 1 < len(plans)
            else float(video_duration)
        )
        end = max(start, end)
        speech_end = max(
            (float(word.end) for word in plan.caption.words),
            default=float(plan.caption.end),
        )
        post_speech_cut = next(
            (cut for cut in cuts if speech_end <= cut < end),
            None,
        )
        if post_speech_cut is not None:
            end = post_speech_cut
        intervals.append((start, end))
    return tuple(intervals)
