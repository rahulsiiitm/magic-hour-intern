"""Frame-exact execution of KeyframeMotionPlans as SubtitleStates.

Frame clock
-----------
``compose`` writes states (and blank gaps) as a millisecond VFR stream and
overlays it on a constant frame clock (``compositor.overlay_frame_clock``). Measured
through ``compose`` (tests/test_keyframe_motion_export.py), frame ``k`` shows
the *earliest* stream entry starting in ``[k - 1/2, k + 1/2)`` frames, or, when
none starts there, the latest entry that started before. Several entries
starting inside one frame therefore collapse to the first; the rest are never
displayed. ``export_frame_owners`` reproduces that rule so legacy timelines
can be re-expressed on whole frames without changing a pixel.

Animated captions are evaluated once per frame of that clock, quantized
(8-bit alpha, 1e-4 scale, integer pixels) and emitted with boundaries on exact
frame timestamps, which sit half a frame away from the rounding tie.

Speech and geometry
-------------------
A word is drawn from the frame the export would give its reveal time, so
onsets match the existing reveal frame for frame. Motion clocks start on that
frame too, so every word's animation has the same frame-sampled shape whatever
its sub-frame onset phase. Rest geometry comes from LayoutEngine or approved
states; motion perturbs drawing of a measured slot and ends at the identity.

Timeline
--------
``build_frame_timeline`` merges legacy states and animated captions under the
compositor's own rule (a segment ends where the next-starting one begins), so
captions without keyframe motion keep exactly the frames they have today.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import ceil, floor
from typing import Any, Sequence

from magic_hour_subtitles._3_creative.motion.keyframe_motion import (
    BREATHING_GAP_S,
    CHANNEL_IDENTITY,
    KeyframeMotionPlan,
    KeyframeTrack,
    onset_readability_errors,
    reserve_padding,
    resolve_motion_preset,
    validate_keyframe_motion_plan,
)
from magic_hour_subtitles._0_media.ffmpeg import exact_frame_rate
from magic_hour_subtitles.core.models import (
    CaptionPlan,
    CaptionStyle,
    RenderedWord,
    StyleConfig,
    SubtitleState,
)

# ---------------------------------------------------------------------------
# Frame clock (the overlay clock itself is owned by the compositor:
# ``magic_hour_subtitles._5_render.compositor.overlay_frame_clock``)
# ---------------------------------------------------------------------------

def _ms(t: Fraction) -> Fraction:
    # The overlay stream stores millisecond timestamps (round half away from zero).
    return Fraction(floor(t * 1000 + Fraction(1, 2)), 1000)


def export_frame_index(t: float, rate: Fraction) -> int:
    """Frame whose window holds an isolated stream entry starting at ``t``."""
    return max(0, floor(_ms(Fraction(t)) * rate + Fraction(1, 2)))


def _stream_entries(states: Sequence[SubtitleState]) -> list[tuple[Fraction, int | None]]:
    """(start time, state index or None for blank) exactly as compose writes them."""
    def written(d: float) -> Fraction:
        return Fraction(f"{d:.6f}")  # _write_concat_file duration precision

    entries, clock, cursor = [], Fraction(0), 0.0
    for index, state in enumerate(states):
        gap = state.start - cursor
        if gap > 0:
            entries.append((clock, None))
            clock += written(gap)
        entries.append((clock, index))
        clock += written(state.end - state.start)
        cursor = state.end
    entries.append((clock, None))  # Blank to the end of the video.
    return entries


def export_frame_owners(
    states: Sequence[SubtitleState], rate: Fraction, video_duration: float,
) -> tuple[list[SubtitleState], list[int | None]]:
    """Which normalised state ``compose`` shows on every frame (None = blank)."""
    from .temporal import normalise_timeline

    timeline = normalise_timeline(list(states), video_duration)
    entries = [(_ms(start) * rate, index) for start, index in _stream_entries(timeline)]
    owners: list[int | None] = []
    position, shown, latest = 0, None, None
    for k in range(ceil(Fraction(video_duration) * rate)):
        low, high = k - Fraction(1, 2), k + Fraction(1, 2)
        while position < len(entries) and entries[position][0] < low:
            latest = entries[position]
            position += 1
        if position < len(entries) and entries[position][0] < high:
            shown = entries[position][1]
            position += 1
            # Further entries starting in this window are not displayed here;
            # the last of them is what the next frame falls back to.
            latest = None
            while position < len(entries) and entries[position][0] < high:
                latest = entries[position]
                position += 1
        elif latest is not None:
            shown = latest[1]
            latest = None
        owners.append(shown)
    return timeline, owners


def frame_time(k: int, rate: Fraction) -> float:
    return float(Fraction(k) / rate)


# ---------------------------------------------------------------------------
# Animated captions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnimatedCaption:
    """Rest geometry plus speech clocks for one caption (index-aligned)."""

    words: tuple[RenderedWord, ...]
    reveal_times: tuple[float, ...]
    line_of_word: tuple[int, ...]
    start: float
    end: float
    font_size: int
    primary_span: tuple[int, ...] = ()
    caption_style: CaptionStyle | None = None
    visual_style: StyleConfig | None = None
    decoration_lines: tuple = ()
    label: str = ""
    # First caption, or one following a speech pause (KeyframeTrack.when).
    breathing_point: bool = False
    # Output width in px; required by frame-relative channels (dx_frame).
    frame_width: int = 0
    # Frame-relative travel enters from the right instead of the left (a block
    # placed right of the speaker's face, so the travel never crosses it).
    mirror_frame_travel: bool = False
    # (left, right) px the block may travel before leaving the platform safe
    # area; em-relative slides stop there instead of passing under the UI.
    travel_room: tuple[int, int] | None = None


def _rows(words: Sequence[RenderedWord]) -> tuple[int, ...]:
    rows = sorted({word.y for word in words})
    return tuple(rows.index(word.y) for word in words)


def animated_caption_from_snapshot(
    plan: CaptionPlan,
    snapshot: Sequence[tuple[int, RenderedWord]],
    *,
    font_size: int,
    perceptual_word_offset_ms: float = 0.0,
    end: float | None = None,
    frame_width: int = 0,
) -> AnimatedCaption:
    """Build from ``LayoutEngine.position_caption_snapshot`` output."""
    ordered = sorted(snapshot, key=lambda item: item[0])
    if [i for i, _ in ordered] != list(range(len(plan.caption.words))):
        raise ValueError("Snapshot must cover every caption word exactly once")
    words = tuple(word for _, word in ordered)
    return AnimatedCaption(
        words=words,
        reveal_times=tuple(w.visual_reveal_time(perceptual_word_offset_ms) for w in plan.caption.words),
        line_of_word=_rows(words),
        start=plan.caption.start,
        end=plan.caption.end if end is None else end,
        font_size=font_size,
        primary_span=tuple(plan.primary_span),
        caption_style=plan.style,
        frame_width=frame_width,
    )


def animated_caption_from_states(
    states: Sequence[SubtitleState],
    *,
    font_size: int,
    primary_span: Sequence[int] = (),
    label: str = "",
    breathing_point: bool = False,
    frame_width: int = 0,
    mirror_frame_travel: bool = False,
    travel_room: tuple[int, int] | None = None,
    primary_at_start: bool = False,
) -> AnimatedCaption:
    """Re-animate one caption's approved states.

    The last state carries the rest geometry; each word's reveal time is the
    start of the first state that draws it, so onsets match the approved
    timeline exactly. ``primary_at_start`` moves the primary span's reveal to
    the caption's first onset.
    """
    if not states:
        raise ValueError("A caption needs at least one approved state")
    ordered = sorted(states, key=lambda s: s.start)
    final = ordered[-1]
    rest = tuple(replace(word, scale=word.scale, opacity=1.0, y_offset=0, is_current=False,
                         visible_characters=None) for word in final.rendered_words)
    keys = [(w.text, w.x, w.y) for w in rest]
    if len(set(keys)) != len(keys):
        raise ValueError("Approved caption words are not uniquely identifiable")
    reveals: dict[tuple, float] = {}
    for state in ordered:
        for word in state.rendered_words:
            reveals.setdefault((word.text, word.x, word.y), state.start)
    missing = [k for k in keys if k not in reveals]
    if missing:
        raise ValueError(f"Final state words never revealed: {missing}")
    return AnimatedCaption(
        words=rest,
        reveal_times=tuple(ordered[0].start if primary_at_start and i in primary_span else reveals[k]
                           for i, k in enumerate(keys)),
        line_of_word=_rows(rest),
        start=ordered[0].start,
        end=final.end,
        font_size=font_size,
        primary_span=tuple(primary_span),
        caption_style=final.caption_style,
        visual_style=final.visual_style,
        decoration_lines=final.decoration_lines,
        label=label,
        breathing_point=breathing_point,
        frame_width=frame_width,
        mirror_frame_travel=mirror_frame_travel,
        travel_room=travel_room,
    )


def frame_range(start: float, end: float, fps: float | Fraction) -> range:
    """Frames the export gives the time span [start, end)."""
    rate = exact_frame_rate(fps)
    return range(export_frame_index(start, rate), export_frame_index(end, rate))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _element(track: KeyframeTrack, caption: AnimatedCaption, i: int) -> tuple[int, float, float]:
    """(stagger index, anchor time, window length) of word i under the track's scope."""
    reveals = caption.reveal_times
    if track.scope == "word":
        index = i
        following = [t for t in reveals[i + 1:] if t > reveals[i]]
        window = (following[0] if following else caption.end) - reveals[i]
    elif track.scope == "line":
        index = caption.line_of_word[i]
        members = [j for j, line in enumerate(caption.line_of_word) if line == index]
        later = [reveals[j] for j, line in enumerate(caption.line_of_word) if line > index]
        window = (min(later) if later else caption.end) - min(reveals[j] for j in members)
    else:
        index = 0
        window = caption.end - caption.start
    anchor = {
        "caption_start": caption.start,
        "line_start": min(reveals[j] for j, line in enumerate(caption.line_of_word)
                          if line == caption.line_of_word[i]),
        "word_start": reveals[i],
    }[track.timing.anchor]
    return index, anchor, max(window, 1e-6)


def _targets(track: KeyframeTrack, caption: AnimatedCaption, i: int) -> bool:
    if track.targets == "primary":
        return i in caption.primary_span
    if track.targets == "non_primary":
        return i not in caption.primary_span
    if track.targets in ("last_word", "non_last_word"):
        return (i == len(caption.words) - 1) == (track.targets == "last_word")
    return True


def evaluate_word_channels(
    plan: KeyframeMotionPlan, caption: AnimatedCaption, i: int, t: float,
    rate: Fraction | None = None,
) -> dict[str, float]:
    """Composed channel values for word i at playhead t (pure function).

    With ``rate``, anchors snap to the frame the export shows them on, so the
    onset frame is always progress 0.
    """
    values = dict(CHANNEL_IDENTITY)
    for track in plan.tracks:
        if not _targets(track, caption, i) or track.when not in (
                "always", "breathing_point" if caption.breathing_point else "ordinary"):
            continue
        index, anchor, window = _element(track, caption, i)
        if rate is not None:
            anchor = frame_time(export_frame_index(anchor, rate), rate)
        timing = track.timing
        duration = timing.duration_s if timing.window is None else window * timing.window_fraction
        local = t - (anchor + timing.delay_s + timing.stagger_s * index)
        progress = local / duration
        if timing.iterations != 1 and progress > 0:
            # Loops repeat the cycle; a finite count then holds its end frame.
            progress = progress % 1.0 if timing.iterations == 0 or progress < timing.iterations else 1.0
        for channel, value in track.sample(progress).items():
            if channel in ("opacity", "scale"):
                values[channel] *= value
            elif channel == "reveal":
                values[channel] = min(values[channel], value)
            else:
                values[channel] += value
    return values


def _may_type(text: str, index: int, caption: AnimatedCaption) -> bool:
    """Partial character reveals only for plain supporting words.

    Shaped scripts keep whole-word reveals (marks and ligatures stay intact),
    and numbers and emphasis words must be fully readable on their onset.
    """
    return text.isascii() and not any(c.isdigit() for c in text) and index not in caption.primary_span


def _frame_words(plan, caption, k, rate) -> tuple[tuple[int, RenderedWord], ...]:
    visible = []
    reveals = caption.reveal_times
    t = frame_time(k, rate)
    onsets = [export_frame_index(r, rate) for r in reveals]
    for i, rest in enumerate(caption.words):
        if k < onsets[i]:
            continue  # Speech sync: never drawn before its reveal frame.
        ch = evaluate_word_channels(plan, caption, i, t, rate)
        px = caption.font_size * rest.scale
        alpha = round(max(0.0, min(1.0, ch["opacity"])) * 255) / 255
        later = [o for o in onsets[i + 1:] if o > onsets[i]]
        reveal = max(0.0, min(1.0, ch["reveal"]))
        if ch["dx_frame"] and caption.frame_width <= 0:
            raise ValueError("Frame-relative motion (dx_frame) needs the caption's frame width")
        dx = round(ch["dx_em"] * px)
        if caption.travel_room is not None:
            dx = max(-caption.travel_room[0], min(caption.travel_room[1], dx))
        visible.append((i, replace(
            rest,
            x=rest.x + dx
              + round(ch["dx_frame"] * caption.frame_width * (-1 if caption.mirror_frame_travel else 1)),
            y_offset=rest.y_offset + round(ch["dy_em"] * px),
            scale=round(rest.scale * ch["scale"], 4),
            opacity=round(rest.opacity * alpha, 6),
            is_current=k < (later[0] if later else export_frame_index(caption.end, rate)),
            visual_reveal_time=reveals[i],
            visible_characters=(None if reveal >= 1.0 or not _may_type(rest.text, i, caption)
                                else max(1, ceil(len(rest.text) * reveal))),
        )))
    return tuple(visible)


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------

@dataclass
class _Segment:
    start_frame: int
    stop_frame: int
    order: int
    label: str
    payload: Any  # SubtitleState (legacy) or (AnimatedCaption, KeyframeMotionPlan)
    frames: dict[int, SubtitleState] = field(default_factory=dict)


@dataclass(frozen=True)
class MotionEnvelope:
    """Signed extremes of motion relative to rest, in output pixels."""

    max_scale_ratio: float = 1.0
    min_dx: int = 0
    max_dx: int = 0
    min_dy: int = 0
    max_dy: int = 0

    def widen(self, scale_ratio: float, dx: int, dy: int) -> "MotionEnvelope":
        return MotionEnvelope(max(self.max_scale_ratio, scale_ratio), min(self.min_dx, dx),
                              max(self.max_dx, dx), min(self.min_dy, dy), max(self.max_dy, dy))

    def reserve(self, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Conservative footprint for a rest bbox under this envelope.

        Same rule as placement reservation (``reserve_padding``); the one
        pixel of scaling slack was measured on real clips.
        """
        left, top, right, bottom = bbox
        pad = reserve_padding(right - left, bottom - top, self.max_scale_ratio,
                              (self.min_dx, self.max_dx), (self.min_dy, self.max_dy))
        return (left - pad[0], top - pad[1], right + pad[2], bottom + pad[3])


def build_frame_timeline(
    *,
    rate: Fraction,
    legacy_states: Sequence[SubtitleState] = (),
    animated: Sequence[tuple[AnimatedCaption, KeyframeMotionPlan]] = (),
    video_duration: float | None = None,
) -> tuple[list[SubtitleState], dict[str, Any]]:
    """Frame-aligned states for a mixed legacy/animated caption timeline.

    Every segment (a legacy state, or a whole animated caption) is placed on
    the frames the export would give it; a segment ends where the next one
    starts, the same rule ``compose`` applies. Overlaps are resolved that way
    and reported, never raised.
    """
    for _, plan in animated:
        errors = validate_keyframe_motion_plan(plan) + onset_readability_errors(plan)
        if errors:
            raise ValueError("KeyframeMotionPlan failed validation: " + "; ".join(errors))
    if video_duration is None:
        ends = [s.end for s in legacy_states] + [c.end for c, _ in animated]
        video_duration = max(ends, default=0.0)
    limit = ceil(Fraction(video_duration) * rate)
    segments: list[_Segment] = []
    timeline, owners = export_frame_owners(legacy_states, rate, video_duration)
    k = 0
    while k < len(owners):
        owner, start = owners[k], k
        while k < len(owners) and owners[k] == owner:
            k += 1
        if owner is not None:
            segments.append(_Segment(start, k, len(segments), f"legacy[{owner}]", timeline[owner]))
    base = len(segments)
    for offset, (caption, plan) in enumerate(animated):
        span = frame_range(caption.start, caption.end, rate)
        segments.append(_Segment(span.start, span.stop, base + offset,
                                 caption.label or f"caption[{offset}]", (caption, plan)))
    # Stable start order, as normalise_timeline sorts by start time.
    segments.sort(key=lambda s: (s.start_frame, s.order))

    overlaps = []
    for current, following in zip(segments, segments[1:]):
        if current.stop_frame > following.start_frame:
            overlaps.append({"segment": current.label, "next": following.label,
                             "truncated_frames": current.stop_frame - following.start_frame})
            current.stop_frame = following.start_frame
    for segment in segments:
        segment.stop_frame = min(segment.stop_frame, limit)

    states: list[SubtitleState] = []
    envelopes: dict[str, MotionEnvelope] = {}
    animated_frames = 0
    for segment in segments:
        if segment.stop_frame <= segment.start_frame:
            continue
        if isinstance(segment.payload, SubtitleState):
            states.append(replace(segment.payload, start=frame_time(segment.start_frame, rate),
                                  end=frame_time(segment.stop_frame, rate)))
            continue
        caption, plan = segment.payload
        envelope = MotionEnvelope()
        run_start, run_words = None, None
        for k in range(segment.start_frame, segment.stop_frame):
            words = _frame_words(plan, caption, k, rate)
            animated_frames += 1
            for i, word in words:
                rest = caption.words[i]
                envelope = envelope.widen(word.scale / rest.scale, word.x - rest.x,
                                          word.y_offset - rest.y_offset)
            if words != run_words:
                if run_words is not None:
                    states.append(_state(caption, run_words, run_start, k, rate))
                run_start, run_words = k, words
        if run_words is not None:
            states.append(_state(caption, run_words, run_start, segment.stop_frame, rate))
        first = len(states) - sum(1 for s in states[::-1] if s.start >= frame_time(segment.start_frame, rate))
        if (first < len(states) and export_frame_index(caption.start, rate) == segment.start_frame
                and caption.start > states[first].start):
            states[first] = replace(states[first], start=caption.start)
        envelopes[segment.label] = envelope
    states = sorted((s for s in states if s.rendered_words or s.background_color or s.decoration_lines),
                    key=lambda s: s.start)
    for i in range(1, len(states)):
        # A sub-frame gap would make compose insert a blank entry that wins the
        # onset frame's window (measured: the word then appears a frame late).
        previous = states[i - 1]
        if (previous.end < states[i].start
                and export_frame_index(previous.end, rate) == export_frame_index(states[i].start, rate)):
            states[i - 1] = replace(previous, end=states[i].start)
    worst = MotionEnvelope()
    for env in envelopes.values():
        worst = worst.widen(env.max_scale_ratio, env.min_dx, env.min_dy).widen(1.0, env.max_dx, env.max_dy)
    return states, {
        "fps": str(rate),
        "frames": animated_frames,
        "states": len(states),
        "legacy_states": len(legacy_states),
        "legacy_states_displayed": len({o for o in owners if o is not None}),
        "legacy_states_never_displayed": len(timeline) - len({o for o in owners if o is not None}),
        "animated_captions": len(animated),
        "overlaps": overlaps,
        "envelopes": envelopes,
        "max_scale_ratio": worst.max_scale_ratio,
        "max_abs_dx_px": max(-worst.min_dx, worst.max_dx),
        "max_abs_dy_px": max(-worst.min_dy, worst.max_dy),
        "plan_fingerprints": sorted({plan.fingerprint() for _, plan in animated}),
    }


def sample_keyframe_states(
    captions: Sequence[AnimatedCaption],
    plan: KeyframeMotionPlan,
    fps: float | Fraction,
    *,
    video_duration: float | None = None,
) -> tuple[list[SubtitleState], dict[str, Any]]:
    """Frame-aligned states when every caption uses the same plan."""
    return build_frame_timeline(rate=exact_frame_rate(fps), animated=[(c, plan) for c in captions],
                                video_duration=video_duration)


def _state(caption, words, first_frame, stop_frame, rate) -> SubtitleState:
    return SubtitleState(
        rendered_words=[word for _, word in words],
        start=frame_time(first_frame, rate),
        end=frame_time(stop_frame, rate),
        caption_style=caption.caption_style,
        visual_style=caption.visual_style,
        decoration_lines=caption.decoration_lines,
    )


def _rendered_primary_span(plan) -> tuple[int, ...]:
    """The plan's primary span as positions in the layout's rendered word order.

    Layout draws resolved rows in row order, so a headline row placed above
    earlier-spoken support (Pastor) renders out of spoken order. Rows that
    keep spoken order leave the span unchanged.
    """
    order = [k for line in plan.resolved_lines for k in line.indices]
    if sorted(order) != list(range(len(plan.caption.words))):
        return tuple(plan.primary_span)
    return tuple(sorted(order.index(k) for k in plan.primary_span))


def animate_caption_states(
    states: Sequence[SubtitleState],
    plans: Sequence[CaptionPlan],
    preset_id: str,
    *,
    rate: Fraction,
    video_duration: float,
    font_size: int,
    frame_width: int = 0,
    mirrored: Sequence[bool] = (),
    travel_rooms: Sequence[tuple[int, int] | None] = (),
    primary_at_block_start: bool = False,
) -> tuple[list[SubtitleState], dict[str, Any]]:
    """Replace each caption's layout reveal states with keyframe motion.

    Geometry and onsets come from the layout states (so placement and speech
    timing are exactly the layout's); motion is re-sampled on the overlay
    clock. Runs before contrast/readability approval, which then evaluates
    the animated states themselves. ``mirrored`` (index-aligned with
    ``plans``) flips frame-relative travel for those captions; ``travel_rooms``
    (index-aligned) bounds their em-relative travel. ``primary_at_block_start``
    reveals each caption's primary span on the caption's first onset (Pastor's
    headline); every other word keeps its own onset.
    """
    motion = resolve_motion_preset(preset_id)
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    animated = []
    previous_speech_end = None
    for index, plan in enumerate(plans):
        words = plan.caption.words
        # Speech gap between words, not display holds (tscaps PauseTagger).
        breathing = (previous_speech_end is None
                     or (bool(words) and words[0].start - previous_speech_end >= BREATHING_GAP_S))
        if words:
            previous_speech_end = words[-1].end
        group = [s for s in states if starts[index] <= s.start < starts[index + 1]]
        if not group:
            continue
        final_words = max(group, key=lambda s: s.start).rendered_words
        primary = (_rendered_primary_span(plan) if len(final_words) == len(plan.caption.words) else ())
        animated.append((animated_caption_from_states(group, font_size=font_size, primary_span=primary,
                                                      label=f"caption[{index}]",
                                                      primary_at_start=primary_at_block_start,
                                                      breathing_point=breathing,
                                                      frame_width=frame_width,
                                                      mirror_frame_travel=bool(
                                                          index < len(mirrored) and mirrored[index]),
                                                      travel_room=(travel_rooms[index]
                                                                   if index < len(travel_rooms) else None)),
                         motion))
    grouped = sum(1 for s in states if s.start >= starts[0])
    if grouped != len(states):
        raise ValueError("Every layout state must belong to a caption before animation")
    result, diagnostics = build_frame_timeline(rate=rate, animated=animated, video_duration=video_duration)
    return result, {
        "preset_id": preset_id,
        "plan_fingerprint": motion.fingerprint(),
        "overlay_fps": str(rate),
        "layout_states": len(states),
        "animated_states": len(result),
        "overlaps": diagnostics["overlaps"],
        "envelopes": {label: vars(env) for label, env in diagnostics["envelopes"].items()},
    }
