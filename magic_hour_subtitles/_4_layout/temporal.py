"""Temporal layout utilities for subtitle state boundaries and cut alignments."""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from ..core.models import CaptionPlan, SubtitleState


def trim_post_speech_tails_at_cuts(
    states: list[SubtitleState],
    plans: list[CaptionPlan],
    cut_timestamps: Sequence[float],
    *,
    speech_tolerance: float = 0.0,
) -> tuple[list[SubtitleState], list[dict]]:
    """Expire silent visual holds at cut boundaries; speech is never truncated.

    Speech ending at most ``speech_tolerance`` seconds (the pipeline passes one
    frame) past a cut counts as ended there: aligned word ends are not that
    precise, and otherwise the old text stays on the new shot's first frame.
    """
    if not states or not plans or not cut_timestamps:
        return states, []

    owners = {(w.start, w.end): i for i, p in enumerate(plans) for w in p.caption.words}
    speech_ends = {
        i: max((w.end for w in p.caption.words), default=p.caption.end)
        for i, p in enumerate(plans)
    }

    cuts = sorted(cut_timestamps)
    trimmed_states: list[SubtitleState] = []
    trim_records: list[dict] = []

    for state in states:
        indices = {owners[(w.raw_start, w.raw_end)] for w in state.rendered_words if (w.raw_start, w.raw_end) in owners}
        if len(indices) != 1:
            trimmed_states.append(state)
            continue

        plan_idx = indices.pop()
        speech_end = speech_ends[plan_idx]

        if state.end > speech_end - speech_tolerance:
            post_cut = next((c for c in cuts if speech_end - speech_tolerance <= c < state.end), None)
            if post_cut is not None:
                if state.start < post_cut:
                    trimmed_states.append(replace(state, end=post_cut))
                    trim_records.append({
                        "plan_index": plan_idx,
                        "caption_text": plans[plan_idx].caption.text,
                        "speech_end": speech_end,
                        "original_state_start": state.start,
                        "original_state_end": state.end,
                        "trimmed_end": post_cut,
                        "cut_timestamp": post_cut,
                        "clipped_duration": state.end - post_cut,
                    })
                continue

        trimmed_states.append(state)

    return trimmed_states, trim_records


def normalise_timeline(
    states: list[SubtitleState],
    video_duration: float,
) -> list[SubtitleState]:
    """Sort and clamp states into a non-overlapping absolute timeline."""
    if video_duration <= 0:
        return []

    ordered = sorted(states, key=lambda state: state.start)
    normalised: list[SubtitleState] = []

    for index, state in enumerate(ordered):
        start = max(0.0, state.start)
        end = min(video_duration, state.end)

        if index + 1 < len(ordered):
            next_start = max(0.0, ordered[index + 1].start)
            end = min(end, next_start)

        if end <= start:
            continue

        normalised.append(replace(state, start=start, end=end))

    return normalised

