"""Keyframe motion through the real compositor (FFmpeg via imageio-ffmpeg).

Synthetic black sources keep these deterministic and offline: real fonts,
LayoutEngine geometry, SubtitleRenderer and ``compose``. Each test decodes the
export and checks frames, so a passing run proves what reaches the file.
"""
from __future__ import annotations

import subprocess
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe
from magic_hour_subtitles._3_creative.motion.keyframe_motion import resolve_motion_preset
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.keyframe_sampling import (
    animated_caption_from_snapshot,
    build_frame_timeline,
    export_frame_index,
)
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._5_render.compositor import compose, overlay_frame_clock
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (Caption, LayoutConfig, Placement, PlacementPlan, StyleConfig, SubtitleState, VideoInfo,
                             Word)

W, H, DUR = 640, 360, 3.0
RATES = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30), Fraction(30000, 1001), Fraction(60)]
PRESETS = ["kinetic_punch", "soft_editorial", "line_rise_typewriter"]
FFMPEG = get_ffmpeg_exe()


def _source(tmp: Path, rate: Fraction) -> Path:
    path = tmp / f"black_{rate.numerator}_{rate.denominator}.mp4"
    if not path.exists():
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"color=c=black:s={W}x{H}:r={rate.numerator}/{rate.denominator}:d={DUR}",
                        "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _decode(path: Path) -> np.ndarray:
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def _setup(rate: Fraction):
    video = VideoInfo(W, H, float(rate), DUR)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(margin_x=64))
    engine = LayoutEngine(video, style, layout)
    plans = []
    for text, start in (("never give up", 0.40), ("full throttle now", 1.55)):
        plan = analyze_captions([Caption([Word(t, start + i * 0.33, start + (i + 1) * 0.33)
                                          for i, t in enumerate(text.split())])])[0]
        width, height = engine.measure_dynamic_caption(plan)
        plans.append((plan, Placement("center", round(W * .5 - width / 2), round(H * .7 - height / 2),
                                      width, height, "center")))
    return video, style, engine, plans


def _animated(engine, style, plans):
    captions = []
    for plan, placement in plans:
        caption = animated_caption_from_snapshot(plan, engine.position_caption_snapshot(plan, placement),
                                                 font_size=style.font_size)
        # The last word is the accent so accent-only tracks are exercised.
        captions.append(replace(caption, primary_span=(len(caption.words) - 1,)))
    return captions


def _legacy_states(engine, plans):
    return engine.build_dynamic_states([plan for plan, _ in plans],
                                       [PlacementPlan(plan, placement) for plan, placement in plans])


@lru_cache(maxsize=None)
def _output_clock_map(rate: Fraction, tmp: str) -> tuple[int, ...]:
    """Composite frame shown on each output frame, measured with coloured states.

    Integer-rate dynamic exports keep the composite clock; fractional sources
    are resampled by the final ``-r`` conversion, which this records.
    """
    video, style, _, _ = _setup(rate)
    clock = overlay_frame_clock(video, style)
    n = int(DUR * clock)
    colour = lambda k: (40 + (k % 2) * 160, (k * 7) % 256, (k // 32) * 40)  # noqa: E731
    states = [SubtitleState(rendered_words=[], start=float(k / clock), end=float((k + 1) / clock),
                            background_color="#%02x%02x%02x" % colour(k)) for k in range(n)]
    out = Path(tmp) / f"clock_{rate.numerator}_{rate.denominator}.mp4"
    compose(_source(Path(tmp), rate), out, states, video, style)
    shown = []
    for frame in _decode(out).astype(int):
        mean = frame.reshape(-1, 3).mean(0)
        matches = [k for k in range(n) if all(abs(a - b) < tol for a, b, tol in zip(mean, colour(k), (30, 4, 15)))]
        assert len(matches) == 1, "clock probe frame not identifiable"
        shown.append(matches[0])
    return tuple(shown)


def _expected(renderer, states, clock, k, cache):
    owner = next((i for i, s in enumerate(states)
                  if export_frame_index(s.start, clock) <= k < export_frame_index(s.end, clock)), None)
    if owner not in cache:
        base = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        if owner is not None:
            base = Image.alpha_composite(base, renderer.render(states[owner]))
        cache[owner] = np.asarray(base.convert("RGB"), np.int16)
    return owner, cache[owner]


@pytest.fixture(scope="module")
def media_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("keyframe_export")


@pytest.mark.parametrize("rate", RATES, ids=str)
def test_every_exported_frame_is_the_sampled_frame(media_dir, rate):
    preset = PRESETS[RATES.index(rate) % len(PRESETS)]
    video, style, engine, plans = _setup(rate)
    clock = overlay_frame_clock(video, style)
    plan = resolve_motion_preset(preset)
    states, _ = build_frame_timeline(rate=clock, animated=[(c, plan) for c in _animated(engine, style, plans)],
                                     video_duration=DUR)
    out = media_dir / f"{preset}_{rate.numerator}_{rate.denominator}.mp4"
    compose(_source(media_dir, rate), out, states, video, style)
    frames = _decode(out).astype(np.int16)
    clock_map = _output_clock_map(rate, str(media_dir))
    assert len(frames) == len(clock_map)
    renderer, cache, misses = SubtitleRenderer(video, style), {}, []
    for j, frame in enumerate(frames):
        k = clock_map[j]
        owner, want = _expected(renderer, states, clock, k, cache)
        error = float(np.abs(frame - want).mean())
        rivals = [_expected(renderer, states, clock, n, cache) for n in (k - 1, k + 1) if n >= 0]
        # Adjacent states may differ by one alpha step (below H.264 noise); only a
        # clearly better neighbour counts as the wrong frame.
        if error > 1.0 or any(o != owner and float(np.abs(frame - img).mean()) < error - 0.05
                              for o, img in rivals):
            misses.append((j, k, owner, round(error, 3)))
    assert not misses, misses[:5]


@pytest.mark.parametrize("rate", [Fraction(30), Fraction(24000, 1001)], ids=str)
def test_quantizing_legacy_states_preserves_the_export_bit_for_bit(media_dir, rate):
    # Today's motion: LayoutEngine dynamic states with sub-frame reveal steps.
    video, style, engine, plans = _setup(rate)
    legacy = _legacy_states(engine, plans)
    quantized, diagnostics = build_frame_timeline(rate=overlay_frame_clock(video, style),
                                                  legacy_states=legacy, video_duration=DUR)
    raw_out, quantized_out = media_dir / "legacy_raw.mp4", media_dir / "legacy_quantized.mp4"
    compose(_source(media_dir, rate), raw_out, legacy, video, style)
    compose(_source(media_dir, rate), quantized_out, quantized, video, style)
    assert np.array_equal(_decode(raw_out), _decode(quantized_out))


def test_mixed_timeline_leaves_legacy_captions_untouched(media_dir):
    rate = Fraction(30)
    video, style, engine, plans = _setup(rate)
    clock = overlay_frame_clock(video, style)
    legacy_first = _legacy_states(engine, plans[:1])
    animated_second = _animated(engine, style, plans)[1]
    mixed, diagnostics = build_frame_timeline(
        rate=clock, legacy_states=legacy_first,
        animated=[(animated_second, resolve_motion_preset("kinetic_punch"))], video_duration=DUR)
    legacy_only, _ = build_frame_timeline(rate=clock, legacy_states=legacy_first, video_duration=DUR)
    mixed_out, legacy_out = media_dir / "mixed.mp4", media_dir / "legacy_only.mp4"
    compose(_source(media_dir, rate), mixed_out, mixed, video, style)
    compose(_source(media_dir, rate), legacy_out, legacy_only, video, style)
    # Legacy frames run until the animated caption starts (compose's handoff rule).
    first_stop = min(export_frame_index(max(s.end for s in legacy_first), clock),
                     export_frame_index(animated_second.start, clock))
    mixed_frames, legacy_frames = _decode(mixed_out).astype(np.int16), _decode(legacy_out).astype(np.int16)
    # Same composites; H.264 lookahead sees different futures, so allow encoder noise only.
    noise = [float(np.abs(a - b).mean()) for a, b in zip(mixed_frames[:first_stop], legacy_frames[:first_stop])]
    assert max(noise) < 0.1, max(noise)
    assert float(np.abs(mixed_frames[first_stop + 10] - legacy_frames[first_stop + 10]).mean()) > 1.0
    assert diagnostics["animated_captions"] == 1


@pytest.mark.parametrize("preset", PRESETS)
def test_rendered_motion_stays_inside_the_reserved_envelope(preset):
    rate = Fraction(30)
    video, style, engine, plans = _setup(rate)
    renderer = SubtitleRenderer(video, style)
    plan = resolve_motion_preset(preset)
    for index, caption in enumerate(_animated(engine, style, plans)):
        states, diagnostics = build_frame_timeline(rate=rate, animated=[(caption, plan)])
        envelope = next(iter(diagnostics["envelopes"].values()))
        rest_state = SubtitleState(rendered_words=list(caption.words), start=0, end=1)
        rest_box = renderer.render(rest_state).getchannel("A").getbbox()
        left, top, right, bottom = envelope.reserve(rest_box)
        for state in states:
            box = renderer.render(state).getchannel("A").getbbox()
            if box is None:
                continue
            assert left <= box[0] and top <= box[1] and box[2] <= right and box[3] <= bottom, (
                preset, index, box, (left, top, right, bottom))
            assert 0 <= box[0] and 0 <= box[1] and box[2] <= W and box[3] <= H


def test_replayed_export_is_bit_identical(media_dir):
    import json
    from magic_hour_subtitles._3_creative.motion.keyframe_motion import KeyframeMotionPlan

    rate = Fraction(30000, 1001)
    video, style, engine, plans = _setup(rate)
    clock = overlay_frame_clock(video, style)
    plan = resolve_motion_preset("line_rise_typewriter")
    restored = KeyframeMotionPlan.from_dict(json.loads(plan.canonical_json()))
    outputs = []
    for run, motion in enumerate((plan, restored)):
        states, _ = build_frame_timeline(rate=clock, animated=[(c, motion) for c in _animated(engine, style, plans)])
        out = media_dir / f"replay_{run}.mp4"
        compose(_source(media_dir, rate), out, states, video, style)
        outputs.append(_decode(out))
    assert np.array_equal(*outputs)
