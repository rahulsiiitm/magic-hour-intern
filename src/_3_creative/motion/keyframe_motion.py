"""Timestamp-driven keyframe motion: easing, effect recipes and presets.

A ``KeyframeMotionPlan`` is a pure description of motion. Every visible value
is a function of one playhead time and the caption's speech clocks; nothing
depends on the previous frame or on wall-clock time. That is what makes a plan
replayable frame by frame from its serialized form.

Model
-----
* A ``KeyframeTrack`` animates channels (opacity, scale, dx_em, dy_em,
  dx_frame, reveal) on one scope: the whole caption, each line, or each word.
* Its ``TrackTiming`` anchors the track to a speech clock (caption start, line
  start, word reveal) plus a delay and a per-element stagger. Duration is fixed
  seconds or a fraction of the element's narration window.
* Before its window a track holds its 0% keyframe; after it, its 100% keyframe
  (CSS ``fill-mode: both``). Recipes end at the channel identity, so the rest
  frame is exactly the layout's measured geometry.
* Several tracks on one element compose per channel (opacity and scale
  multiply, offsets add, reveal takes the minimum). Unlike CSS, a second track
  never replaces the first.

Recipes keep their parameters for provenance, but replay consumes the resolved
keyframes, so changing a recipe default never changes a saved plan.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from math import ceil, floor
from typing import Any, Callable, Mapping

KEYFRAME_MOTION_SCHEMA_VERSION = "keyframe-motion.v1"

CHANNEL_IDENTITY: Mapping[str, float] = {
    "opacity": 1.0,
    "scale": 1.0,
    "dx_em": 0.0,
    "dy_em": 0.0,
    # Horizontal travel in output frame widths (CSS cqw / 100). Not reserved
    # by placement: frame-relative travel is clipped by the frame, as in CSS.
    "dx_frame": 0.0,
    "reveal": 1.0,  # Visible fraction of a word's characters.
}
# Channels the current Layer 5 renderer cannot execute. Recipes needing them
# (snap-in, wobble-in rotation; highlight-pulse colour) are rejected rather
# than silently degraded.
UNSUPPORTED_CHANNELS = ("rotation_deg", "color")

SCOPES = ("caption", "line", "word")
ANCHORS = ("caption_start", "line_start", "word_start")
WINDOWS = ("word", "line", "caption")
TARGETS = ("all", "primary", "non_primary", "last_word", "non_last_word")
# Caption condition for a track. A breathing point is the first caption, or a
# caption whose first word follows the previous caption's last spoken word by
# at least BREATHING_GAP_S (tscaps segment-after-pause/first-segment-in-document).
WHEN = ("always", "breathing_point", "ordinary")
BREATHING_GAP_S = 1.0

# Entrance bounds follow the tscaps argument: below 50 ms an entrance is a
# cut, past 1.5 s it outlives the word it belongs to.
MIN_DURATION_S = 0.05
MAX_DURATION_S = 1.5
# A faster loop reads as a shake; a slower one never completes on screen.
LOOP_DURATION_BOUNDS_S = (0.4, 5.0)
# A spoken word must be readable on its onset frame. Matches the production
# speech-anchored reveal, which starts at 0.65 opacity; measured on real clips,
# fades from 0 made every word readable one to five frames after speech.
READABLE_ONSET_OPACITY = 0.5


# ---------------------------------------------------------------------------
# Easing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Easing:
    """Deterministic progress curve: linear, cubic-bezier, power-out or steps."""

    kind: str = "linear"
    params: tuple[float, ...] = ()

    def __call__(self, p: float) -> float:
        p = 0.0 if p <= 0.0 else 1.0 if p >= 1.0 else p
        if self.kind == "linear":
            return p
        if self.kind == "cubic_bezier":
            return _cubic_bezier(p, *self.params)
        if self.kind == "power_out":
            return 1.0 - (1.0 - p) ** self.params[0]
        if self.kind == "steps":
            count, jump_start = int(self.params[0]), bool(self.params[1]) if len(self.params) > 1 else False
            return (ceil(p * count) if jump_start else floor(p * count)) / count if p < 1.0 else 1.0
        raise ValueError(f"Unknown easing kind: {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": list(self.params)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Easing":
        return cls(str(data["kind"]), tuple(float(v) for v in data.get("params", ())))


def _cubic_bezier(p: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """CSS cubic-bezier with a fixed-iteration solver (bit-stable across runs)."""
    def coord(t: float, a: float, b: float) -> float:
        return ((1 - 3 * b + 3 * a) * t + (3 * b - 6 * a)) * t * t + 3 * a * t

    def slope(t: float, a: float, b: float) -> float:
        return 3 * (1 - 3 * b + 3 * a) * t * t + 2 * (3 * b - 6 * a) * t + 3 * a

    t = p
    for _ in range(8):
        error = coord(t, x1, x2) - p
        d = slope(t, x1, x2)
        if abs(error) < 1e-12 or abs(d) < 1e-9:
            break
        t -= error / d
    if not 0.0 <= t <= 1.0 or abs(coord(t, x1, x2) - p) > 1e-9:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            t = (lo + hi) / 2
            if coord(t, x1, x2) < p:
                lo = t
            else:
                hi = t
    return coord(t, y1, y2)


EASINGS: Mapping[str, Easing] = {
    "linear": Easing(),
    "ease": Easing("cubic_bezier", (0.25, 0.1, 0.25, 1.0)),
    "ease_in": Easing("cubic_bezier", (0.42, 0.0, 1.0, 1.0)),
    "ease_out": Easing("cubic_bezier", (0.0, 0.0, 0.58, 1.0)),
    "ease_in_out": Easing("cubic_bezier", (0.42, 0.0, 0.58, 1.0)),
    # Current Layer 4 reveal curve, so presets can reproduce existing motion.
    "quad_out": Easing("power_out", (2.0,)),
    "soft_out": Easing("cubic_bezier", (0.22, 1.0, 0.36, 1.0)),
    "settle_out": Easing("cubic_bezier", (0.22, 0.4, 0.25, 1.0)),
    "spring_out": Easing("cubic_bezier", (0.34, 1.35, 0.64, 1.0)),
    "steps_2": Easing("steps", (2.0, 0.0)),
}


def easing(name_or_value: str | Easing) -> Easing:
    if isinstance(name_or_value, Easing):
        return name_or_value
    try:
        return EASINGS[name_or_value]
    except KeyError:
        raise ValueError(f"Unknown easing {name_or_value!r}; known: {sorted(EASINGS)}") from None


# ---------------------------------------------------------------------------
# Tracks and plans
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Keyframe:
    offset: float
    values: tuple[tuple[str, float], ...]
    easing: Easing | None = None  # Curve of the segment starting here.

    def value(self, channel: str) -> float:
        return dict(self.values)[channel]


@dataclass(frozen=True)
class TrackTiming:
    anchor: str = "word_start"
    delay_s: float = 0.0
    duration_s: float | None = 0.3
    window: str | None = None          # Duration = window length * window_fraction.
    window_fraction: float = 1.0
    stagger_s: float = 0.0             # Added per element index within the scope.
    iterations: int = 1                # 0 loops for the element's whole life.


@dataclass(frozen=True)
class KeyframeTrack:
    effect_id: str
    scope: str
    keyframes: tuple[Keyframe, ...]
    timing: TrackTiming = field(default_factory=TrackTiming)
    easing: Easing = field(default_factory=Easing)
    targets: str = "all"
    params: tuple[tuple[str, Any], ...] = ()  # Recipe arguments, provenance only.
    when: str = "always"

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for kf in self.keyframes for name, _ in kf.values))

    def sample(self, progress: float) -> dict[str, float]:
        """Channel values at normalized progress (clamped, fill both)."""
        frames = self.keyframes
        progress = min(1.0, max(0.0, progress))
        out: dict[str, float] = {}
        for channel in self.channels:
            stops = [kf for kf in frames if any(name == channel for name, _ in kf.values)]
            if progress <= stops[0].offset:
                out[channel] = stops[0].value(channel)
                continue
            for left, right in zip(stops, stops[1:]):
                if progress <= right.offset:
                    span = right.offset - left.offset
                    local = (progress - left.offset) / span if span > 0 else 1.0
                    eased = (left.easing or self.easing)(local)
                    a, b = left.value(channel), right.value(channel)
                    out[channel] = a + (b - a) * eased
                    break
            else:
                out[channel] = stops[-1].value(channel)
        return out


@dataclass(frozen=True)
class KeyframeMotionPlan:
    tracks: tuple[KeyframeTrack, ...] = ()
    preset_id: str | None = None
    schema_version: str = KEYFRAME_MOTION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "preset_id": self.preset_id,
            "tracks": [_track_to_dict(track) for track in self.tracks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KeyframeMotionPlan":
        schema = data.get("schema_version")
        if schema != KEYFRAME_MOTION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported keyframe motion schema {schema!r}; "
                             f"expected {KEYFRAME_MOTION_SCHEMA_VERSION!r}")
        return cls(tuple(_track_from_dict(item) for item in data["tracks"]),
                   data.get("preset_id"), schema)

    def canonical_json(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json()).hexdigest()


def _track_to_dict(track: KeyframeTrack) -> dict[str, Any]:
    t = track.timing
    return {
        "effect_id": track.effect_id,
        "scope": track.scope,
        "targets": track.targets,
        "easing": track.easing.to_dict(),
        "timing": {"anchor": t.anchor, "delay_s": t.delay_s, "duration_s": t.duration_s,
                   "window": t.window, "window_fraction": t.window_fraction,
                   "stagger_s": t.stagger_s, "iterations": t.iterations},
        "keyframes": [{"offset": kf.offset, "values": {name: value for name, value in kf.values},
                       "easing": kf.easing.to_dict() if kf.easing else None}
                      for kf in track.keyframes],
        "params": {name: value for name, value in track.params},
        # Omitted when unconditional so existing plans keep their fingerprints.
        **({"when": track.when} if track.when != "always" else {}),
    }


def _track_from_dict(data: Mapping[str, Any]) -> KeyframeTrack:
    t = data["timing"]
    return KeyframeTrack(
        effect_id=str(data["effect_id"]),
        scope=str(data["scope"]),
        targets=str(data.get("targets", "all")),
        easing=Easing.from_dict(data["easing"]),
        timing=TrackTiming(
            anchor=str(t["anchor"]), delay_s=float(t["delay_s"]),
            duration_s=None if t["duration_s"] is None else float(t["duration_s"]),
            window=t.get("window"), window_fraction=float(t.get("window_fraction", 1.0)),
            stagger_s=float(t.get("stagger_s", 0.0)), iterations=int(t.get("iterations", 1))),
        keyframes=tuple(
            Keyframe(float(kf["offset"]),
                     tuple((str(name), float(value)) for name, value in sorted(kf["values"].items())),
                     Easing.from_dict(kf["easing"]) if kf.get("easing") else None)
            for kf in data["keyframes"]),
        params=tuple(sorted(data.get("params", {}).items())),
        when=str(data.get("when", "always")),
    )


def validate_keyframe_motion_plan(plan: KeyframeMotionPlan) -> list[str]:
    """Contract errors; an empty list means the plan is executable."""
    errors: list[str] = []
    for i, track in enumerate(plan.tracks):
        where = f"track[{i}] {track.effect_id}"
        t = track.timing
        if track.scope not in SCOPES:
            errors.append(f"{where}: unknown scope {track.scope!r}")
        if t.anchor not in ANCHORS:
            errors.append(f"{where}: unknown anchor {t.anchor!r}")
        if track.targets not in TARGETS:
            errors.append(f"{where}: unknown targets {track.targets!r}")
        if track.when not in WHEN:
            errors.append(f"{where}: unknown condition {track.when!r}")
        if (t.anchor == "word_start" and track.scope != "word") or (
                t.anchor == "line_start" and track.scope == "caption"):
            errors.append(f"{where}: anchor {t.anchor} is finer than scope {track.scope}")
        if t.window is None:
            low, high = (LOOP_DURATION_BOUNDS_S if t.iterations == 0
                         else (MIN_DURATION_S, MAX_DURATION_S))
            if t.duration_s is None or not low <= t.duration_s <= high:
                errors.append(f"{where}: duration {t.duration_s} outside [{low}, {high}] s")
        elif t.window not in WINDOWS or not 0 < t.window_fraction <= 1:
            errors.append(f"{where}: invalid window {t.window!r}/{t.window_fraction}")
        if t.iterations < 0:
            errors.append(f"{where}: iterations must be >= 0")
        offsets = [kf.offset for kf in track.keyframes]
        if not offsets or offsets[0] != 0.0 or offsets[-1] != 1.0 or offsets != sorted(offsets):
            errors.append(f"{where}: keyframe offsets must ascend from 0 to 1")
        for channel in track.channels:
            if channel not in CHANNEL_IDENTITY:
                errors.append(f"{where}: unsupported channel {channel!r}")
            else:
                stops = [kf.value(channel) for kf in track.keyframes
                         if any(name == channel for name, _ in kf.values)]
                if t.iterations == 1 and abs(stops[-1] - CHANNEL_IDENTITY[channel]) > 1e-9:
                    # The rest frame must equal the measured layout geometry.
                    errors.append(f"{where}: {channel} does not settle at rest")
                if channel in ("opacity", "reveal") and not all(0 <= v <= 1 for v in stops):
                    errors.append(f"{where}: {channel} outside [0, 1]")
                if channel == "scale" and not all(0 < v <= 2 for v in stops):
                    errors.append(f"{where}: scale outside (0, 2]")
    return errors


def onset_readability_errors(plan: KeyframeMotionPlan,
                             minimum: float = READABLE_ONSET_OPACITY) -> list[str]:
    """Speech policy: the composed opacity of a word never drops below ``minimum``.

    Conservative: multiplies each track's lowest opacity stop, since tracks
    compose multiplicatively and any of them may be at its lowest at onset.
    Tracks under mutually exclusive caption conditions or word targets never
    compose, so each (condition, word kind) case is checked separately.
    Recipes stay faithful to tscaps (fades from 0); presets must satisfy this.
    """
    def applies(track, case, primary, last):
        return track.when in ("always", case) and {
            "all": True, "primary": primary, "non_primary": not primary,
            "last_word": last, "non_last_word": not last}[track.targets]

    errors = []
    for case, primary, last in ((c, p, l) for c in ("breathing_point", "ordinary")
                                for p in (True, False) for l in (True, False)):
        floor_opacity, sources = 1.0, []
        for track in plan.tracks:
            if track.targets not in TARGETS or not applies(track, case, primary, last):
                continue
            stops = [value for kf in track.keyframes for name, value in kf.values if name == "opacity"]
            if stops and min(stops) < 1.0:
                floor_opacity *= min(stops)
                sources.append(f"{track.effect_id}={min(stops):g}")
        if floor_opacity < minimum - 1e-9:
            message = (f"words can render at {floor_opacity:.2f} opacity on their speech onset "
                       f"({', '.join(sources)}); minimum is {minimum}")
            if message not in errors:
                errors.append(message)
    return errors


def reserve_padding(width: int, height: int, max_scale: float,
                    dx: tuple[float, float], dy: tuple[float, float]) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) pixels a block needs around its rest box.

    Scale grows about the slot centre horizontally and from either edge
    vertically (glyph runs scale from the baseline region); scaled text is
    rasterized at a whole-pixel size, so scaling adds one pixel of slack.
    ``dx``/``dy`` are signed (min, max) offsets in pixels.
    """
    slack = 1 if max_scale > 1 + 1e-3 else 0
    grow_x = ceil(width * (max_scale - 1) / 2) + slack if max_scale > 1 else 0
    grow_y = ceil(height * (max_scale - 1)) + slack if max_scale > 1 else 0
    return (grow_x + ceil(max(0.0, -dx[0])), grow_y + ceil(max(0.0, -dy[0])),
            grow_x + ceil(max(0.0, dx[1])), grow_y + ceil(max(0.0, dy[1])))


@dataclass(frozen=True)
class MotionExtent:
    """Analytic bound of a plan's motion, known before placement.

    Tracks are sampled densely (overshooting easings exceed their keyframes)
    and composed the way the sampler composes them: scales multiply and
    offsets add, each at its own extreme.
    """

    max_scale: float = 1.0
    dx_em: tuple[float, float] = (0.0, 0.0)
    dy_em: tuple[float, float] = (0.0, 0.0)

    def padding(self, width: int, height: int, em_px: float) -> tuple[int, int, int, int]:
        return reserve_padding(width, height, self.max_scale,
                               (self.dx_em[0] * em_px, self.dx_em[1] * em_px),
                               (self.dy_em[0] * em_px, self.dy_em[1] * em_px))


def motion_extent(plan: KeyframeMotionPlan, samples: int = 1024) -> MotionExtent:
    scale, dx, dy = 1.0, [0.0, 0.0], [0.0, 0.0]
    for track in plan.tracks:
        values = [track.sample(i / samples) for i in range(samples + 1)]
        scale *= max([v.get("scale", 1.0) for v in values] + [1.0])
        for channel, bounds in (("dx_em", dx), ("dy_em", dy)):
            series = [v.get(channel, 0.0) for v in values]
            bounds[0] += min(series + [0.0])
            bounds[1] += max(series + [0.0])
    return MotionExtent(scale, tuple(dx), tuple(dy))


# ---------------------------------------------------------------------------
# Effect recipes (parameter-faithful ports of tscaps _lib/animation)
# ---------------------------------------------------------------------------

def _kf(offset: float, **values: float) -> Keyframe:
    # Floats throughout so the canonical JSON is identical after a round trip.
    return Keyframe(float(offset), tuple((name, float(v)) for name, v in sorted(values.items())))


def _track(effect_id, scope, keyframes, *, anchor=None, duration_s, easing_name,
           delay_s=0.0, stagger_s=0.0, targets="all", iterations=1, window=None,
           window_fraction=1.0, when="always", params) -> KeyframeTrack:
    anchor = anchor or {"word": "word_start", "line": "line_start", "caption": "caption_start"}[scope]
    return KeyframeTrack(
        effect_id, scope, tuple(keyframes),
        TrackTiming(anchor, float(delay_s), None if window else float(duration_s), window,
                    float(window_fraction), float(stagger_s), int(iterations)),
        easing(easing_name), targets, tuple(sorted(params.items())), when)


def fade_in(scope="word", *, from_opacity=0.0, duration_s=0.18, easing_name="ease", **timing):
    return _track("fade_in", scope, [_kf(0, opacity=from_opacity), _kf(1, opacity=1.0)],
                  duration_s=duration_s, easing_name=easing_name,
                  params={"from_opacity": from_opacity}, **timing)


def rise_in(scope="word", *, distance_em=0.3, from_opacity=0.0, duration_s=0.32,
            easing_name="soft_out", **timing):
    return _track("rise_in", scope,
                  [_kf(0, opacity=from_opacity, dy_em=distance_em), _kf(1, opacity=1.0, dy_em=0.0)],
                  duration_s=duration_s, easing_name=easing_name,
                  params={"distance_em": distance_em, "from_opacity": from_opacity}, **timing)


def slide_in(scope="word", *, distance_em=-0.5, from_opacity=0.0, duration_s=0.4,
             easing_name="soft_out", distance_frame=None, **timing):
    """``distance_frame`` (frame widths, CSS ``cqw``) replaces ``distance_em``."""
    if distance_frame is not None:
        return _track("slide_in", scope,
                      [_kf(0, opacity=from_opacity, dx_frame=distance_frame),
                       _kf(1, opacity=1.0, dx_frame=0.0)],
                      duration_s=duration_s, easing_name=easing_name,
                      params={"distance_frame": distance_frame, "from_opacity": from_opacity}, **timing)
    return _track("slide_in", scope,
                  [_kf(0, opacity=from_opacity, dx_em=distance_em), _kf(1, opacity=1.0, dx_em=0.0)],
                  duration_s=duration_s, easing_name=easing_name,
                  params={"distance_em": distance_em, "from_opacity": from_opacity}, **timing)


def scale_in(scope="word", *, from_scale=0.8, peak=None, peak_at=0.6, from_opacity=1.0,
             duration_s=0.32, easing_name="spring_out", **timing):
    frames = [_kf(0, opacity=from_opacity, scale=from_scale)]
    if peak is not None:
        frames.append(_kf(peak_at, opacity=1.0, scale=peak))
    frames.append(_kf(1, opacity=1.0, scale=1.0))
    return _track("scale_in", scope, frames, duration_s=duration_s, easing_name=easing_name,
                  params={"from_scale": from_scale, "peak": peak, "peak_at": peak_at,
                          "from_opacity": from_opacity}, **timing)


def pop_in(scope="word", *, amount=0.1, duration_s=0.35, easing_name="soft_out", **timing):
    return _track("pop_in", scope,
                  [_kf(0, scale=1.0), _kf(0.4, scale=1.0 + amount), _kf(1, scale=1.0)],
                  duration_s=duration_s, easing_name=easing_name, params={"amount": amount}, **timing)


def settle_in(scope="caption", *, distance_em=0.08, from_opacity=0.8, duration_s=0.35,
              easing_name="settle_out", **timing):
    return _track("settle_in", scope,
                  [_kf(0, opacity=from_opacity, dy_em=distance_em), _kf(0.5, opacity=1.0),
                   _kf(1, opacity=1.0, dy_em=0.0)],
                  duration_s=duration_s, easing_name=easing_name,
                  params={"distance_em": distance_em, "from_opacity": from_opacity}, **timing)


def glitch_in(scope="word", *, x_em=0.03, y_em=-0.02, from_opacity=0.0, duration_s=0.22,
              easing_name="steps_2", **timing):
    return _track("glitch_in", scope,
                  [_kf(0, opacity=from_opacity, dx_em=x_em, dy_em=y_em),
                   _kf(0.5, opacity=1.0, dx_em=-x_em, dy_em=-y_em),
                   _kf(1, opacity=1.0, dx_em=0.0, dy_em=0.0)],
                  duration_s=duration_s, easing_name=easing_name,
                  params={"x_em": x_em, "y_em": y_em, "from_opacity": from_opacity}, **timing)


def bob(scope="word", *, distance_em=0.19, duration_s=1.6, easing_name="ease_in_out", **timing):
    return _track("bob", scope,
                  [_kf(0, dy_em=0.0), _kf(0.5, dy_em=-distance_em), _kf(1, dy_em=0.0)],
                  duration_s=duration_s, easing_name=easing_name, iterations=0,
                  params={"distance_em": distance_em}, **timing)


def jitter(scope="word", *, x_em=0.02, y_em=0.012, duration_s=0.3, easing_name="steps_2", **timing):
    return _track("jitter", scope,
                  [_kf(0, dx_em=0.0, dy_em=0.0), _kf(0.2, dx_em=-x_em, dy_em=y_em),
                   _kf(0.4, dx_em=x_em, dy_em=-y_em), _kf(0.6, dx_em=-0.6 * x_em, dy_em=0.0),
                   _kf(1, dx_em=0.0, dy_em=0.0)],
                  duration_s=duration_s, easing_name=easing_name,
                  params={"x_em": x_em, "y_em": y_em}, **timing)


def typewriter(scope="word", *, window_fraction=0.6, **timing):
    # Pattern D: characters fill a fraction of the word's narration window.
    return _track("typewriter", scope, [_kf(0, reveal=0.0), _kf(1, reveal=1.0)],
                  duration_s=None, easing_name="linear", window="word",
                  window_fraction=window_fraction, params={"window_fraction": window_fraction},
                  **timing)


EFFECTS: Mapping[str, Callable[..., KeyframeTrack]] = {
    "fade_in": fade_in, "rise_in": rise_in, "slide_in": slide_in, "scale_in": scale_in,
    "pop_in": pop_in, "settle_in": settle_in, "glitch_in": glitch_in, "bob": bob,
    "jitter": jitter, "typewriter": typewriter,
}


def build_effect(effect_id: str, scope: str = "word", **params: Any) -> KeyframeTrack:
    try:
        recipe = EFFECTS[effect_id]
    except KeyError:
        raise ValueError(f"Unknown effect {effect_id!r}; known: {sorted(EFFECTS)}") from None
    return recipe(scope, **params)


# ---------------------------------------------------------------------------
# Template motion presets (opt-in; no existing template is wired to these)
# ---------------------------------------------------------------------------

MOTION_PRESETS: Mapping[str, Callable[[], KeyframeMotionPlan]] = {
    # Every word fades on its own speech onset; accents land with an overshoot.
    "kinetic_punch": lambda: KeyframeMotionPlan((
        fade_in("word", from_opacity=0.65, duration_s=0.09, easing_name="quad_out"),
        pop_in("word", amount=0.12, duration_s=0.24, targets="primary"),
    ), "kinetic_punch"),
    # The block settles in as a unit, then words fade on speech.
    "soft_editorial": lambda: KeyframeMotionPlan((
        settle_in("caption", distance_em=0.08),
        fade_in("word", from_opacity=0.65, duration_s=0.16),
    ), "soft_editorial"),
    # Each line rises in on its first spoken word; supporting words type out
    # quickly. Emphasis words and numbers are never typed: review found them
    # partially shown on their speech onset (the sampler enforces this too).
    # No stagger: a delayed rise would hold words off-rest while spoken.
    "line_rise_typewriter": lambda: KeyframeMotionPlan((
        rise_in("line", distance_em=0.25, from_opacity=0.65, duration_s=0.3),
        typewriter("word", targets="non_primary", window_fraction=0.35),
    ), "line_rise_typewriter"),
    # tscaps templates/milo (MIT): the whole block enters at block start. An
    # ordinary block rises .1em from half opacity; a breathing point instead
    # slides its words in from the left and the last (anchor) word from the
    # right, each 1.5em of its own size. Deviation: the slides start at the
    # readable-onset floor (.5) rather than 0, since block start is the first
    # word's speech onset.
    "milo_entrance": lambda: KeyframeMotionPlan((
        rise_in("word", anchor="caption_start", distance_em=0.1, from_opacity=0.5,
                duration_s=0.25, easing_name=Easing("cubic_bezier", (0.22, 0.6, 0.3, 1.0)), when="ordinary"),
        slide_in("word", anchor="caption_start", distance_em=-1.5, from_opacity=READABLE_ONSET_OPACITY,
                 duration_s=0.4, easing_name="soft_out", targets="non_last_word", when="breathing_point"),
        slide_in("word", anchor="caption_start", distance_em=1.5, from_opacity=READABLE_ONSET_OPACITY,
                 duration_s=0.4, easing_name="soft_out", targets="last_word", when="breathing_point"),
    ), "milo_entrance"),
    # tscaps templates/ezra (MIT): each word enters at its own onset. Small
    # words scale from 1.05 over 120 ms; the isolated big word (the caption's
    # primary span) slides in from one frame width to the left over 200 ms
    # (0.12 s x 1.67). Both use cubic-bezier(.25, .46, .45, .94). Deviation:
    # opacity starts at the readable-onset floor (.5) rather than 0.
    "ezra_entrance": lambda: KeyframeMotionPlan((
        scale_in("word", from_scale=1.05, from_opacity=READABLE_ONSET_OPACITY, duration_s=0.12,
                 easing_name=Easing("cubic_bezier", (0.25, 0.46, 0.45, 0.94)), targets="non_primary"),
        slide_in("word", distance_frame=-1.0, from_opacity=READABLE_ONSET_OPACITY, duration_s=0.2,
                 easing_name=Easing("cubic_bezier", (0.25, 0.46, 0.45, 0.94)), targets="primary"),
    ), "ezra_entrance"),
    # Pastor (after Submagic's newer Hormozi look): each headline word (the
    # caption's primary span) pops in from below on its own onset, scaling
    # .7 -> 1.04 -> 1 while rising .35em with a slight upward overshoot,
    # 220 ms, at full opacity (the headline yellow is never dimmed). Quiet
    # support words fade from .65. A larger scale peak runs two adjacent
    # headline words into each other.
    "pastor_pop": lambda: KeyframeMotionPlan((
        fade_in("word", from_opacity=0.65, duration_s=0.08, easing_name="quad_out", targets="non_primary"),
        scale_in("word", from_scale=0.7, peak=1.04, peak_at=0.6, from_opacity=1.0,
                 duration_s=0.22, easing_name="soft_out", targets="primary"),
        rise_in("word", distance_em=0.35, from_opacity=1.0, duration_s=0.22,
                easing_name="spring_out", targets="primary"),
    ), "pastor_pop"),
}


def resolve_motion_preset(preset_id: str) -> KeyframeMotionPlan:
    try:
        return MOTION_PRESETS[preset_id]()
    except KeyError:
        raise ValueError(f"Unknown motion preset {preset_id!r}; known: {sorted(MOTION_PRESETS)}") from None
