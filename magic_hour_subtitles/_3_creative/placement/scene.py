"""Reference-only evidence selection on the existing caption display timeline."""
from __future__ import annotations

from bisect import bisect_right
from math import isfinite
from typing import TYPE_CHECKING, Sequence

from .contracts import PlacementScene
from .display_intervals import resolve_caption_display_intervals

if TYPE_CHECKING:
    from magic_hour_subtitles._1_understanding.analysis_bundle import AnalysisBundle
    from magic_hour_subtitles.core.models import CaptionPlan


def build_placement_scenes(
    plans: Sequence[CaptionPlan], analysis: AnalysisBundle, *,
    cut_timestamps: Sequence[float] = (), max_evidence_age: float = 0.5,
) -> tuple[PlacementScene, ...]:
    """Use direct samples, otherwise the nearest sample within a bounded age.

    Nearest samples never cross a known cut. Coverage is the fraction of the
    display interval within max_evidence_age seconds of selected observations,
    clipped to their shot. This measures temporal support, not detector accuracy.
    No acceptable sample yields explicit unavailable evidence and zero coverage.
    """
    if not isfinite(max_evidence_age) or max_evidence_age <= 0:
        raise ValueError("max_evidence_age must be finite and positive")
    duration = analysis.frame_manifest.duration
    cuts = tuple(sorted(set(float(t) for t in cut_timestamps) | {
        float(frame.timestamp) for frame in analysis.frame_analysis if frame.scene_cut
    }))
    if any(not isfinite(t) or not 0 <= t <= duration for t in cuts):
        raise ValueError("cuts must be finite timestamps within video duration")
    intervals = resolve_caption_display_intervals(plans, duration, cuts)
    frames = analysis.frame_analysis
    scenes = []
    for caption_index, (start, end) in enumerate(intervals):
        direct = tuple(i for i, f in enumerate(frames) if start <= f.timestamp < end)
        indices, source = direct, "direct" if direct else "unavailable"
        if not indices:
            shot = bisect_right(cuts, start)
            nearest = [(min(abs(f.timestamp - start), abs(f.timestamp - end)), i)
                       for i, f in enumerate(frames)
                       if f.timestamp != end and bisect_right(cuts, f.timestamp) == shot]
            if nearest:
                age, index = min(nearest)
                if age <= max_evidence_age:
                    indices, source = (index,), "nearest"
        support = []
        for index in indices:
            timestamp = frames[index].timestamp
            shot = bisect_right(cuts, timestamp)
            low = max(start, timestamp - max_evidence_age, cuts[shot - 1] if shot else 0)
            high = min(end, timestamp + max_evidence_age,
                       cuts[shot] if shot < len(cuts) else duration)
            if high > low:
                support.append((low, high))
        coverage, last_end = 0.0, start
        for low, high in sorted(support):
            coverage += max(0.0, high - max(low, last_end))
            last_end = max(last_end, high)
        previous_end = intervals[caption_index - 1][1] if caption_index else start
        scenes.append(PlacementScene(
            caption_index, start, end, analysis, indices,
            evidence_coverage=min(1.0, coverage / (end - start)) if end > start else 0.0,
            evidence_source=source, shot_id=bisect_right(cuts, start),
            cut_before=caption_index > 0 and any(previous_end <= t <= start for t in cuts),
            cuts_within=tuple(t for t in cuts if start < t < end),
        ))
    return tuple(scenes)
