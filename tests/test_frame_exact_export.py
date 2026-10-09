"""Opt-in frame-exact export: frame clock owner, fractional/VFR caption timing, replay determinism."""
from __future__ import annotations

import subprocess
from fractions import Fraction

import numpy as np
import pytest

from src._0_media.ffmpeg import exact_frame_rate, get_ffmpeg_exe
from src._4_layout.layout import resolve_visual_config
from src._5_render import compositor
from src._5_render.compositor import composite_frame_rate, compose, export_frame_rate, overlay_frame_clock
from src.core.models import LayoutConfig, StyleConfig, SubtitleState, VideoInfo

FFMPEG = get_ffmpeg_exe()
W, H, DURATION = 320, 180, 3.0


def _style(video):
    return resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())[0]


@pytest.mark.parametrize("fps, exact", [(23.98, Fraction(24000, 1001)), (29.97, Fraction(30000, 1001)),
                                        (59.94, Fraction(60000, 1001)), (23.16, Fraction(579, 25)),
                                        (24.0, Fraction(24)), (30.0, Fraction(30))])
def test_exact_frame_rate_snaps_probed_rates(fps, exact):
    assert exact_frame_rate(fps) == exact
    assert exact_frame_rate(exact) is exact
    with pytest.raises(ValueError):
        exact_frame_rate(0)


@pytest.mark.parametrize("fps, composite, export", [
    (23.98, 30, 23.98), (24.0, 30, None), (25.0, 30, None), (29.97, 30, 29.97), (30.0, 30, None), (60.0, 60, None),
])
def test_frame_clock_owner_keeps_the_existing_rule(fps, composite, export):
    video = VideoInfo(640, 360, fps, 3.0)
    style = _style(video)
    assert composite_frame_rate(video, style) == composite
    assert export_frame_rate(video) == export
    assert overlay_frame_clock(video, style) == Fraction(composite)
    exact = overlay_frame_clock(video, style, frame_exact_output=True)
    assert exact == (Fraction(composite) if export is None else
                     {23.98: Fraction(24000, 1001), 29.97: Fraction(30000, 1001)}[export])


def _source(tmp_path, rate, vfr=False):
    path = tmp_path / f"src_{rate.numerator}_{rate.denominator}_{vfr}.mp4"
    # A variable-rate source: duplicated/dropped timestamps around the nominal clock.
    jitter = ["-vf", "setpts='N/FRAME_RATE/TB+if(eq(mod(N\\,5)\\,2)\\,0.012/TB\\,0)'", "-fps_mode", "vfr"] if vfr else []
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=black:s={W}x{H}:r={rate.numerator}/{rate.denominator}:d={DURATION}",
                    *jitter, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _states(clock, count):
    colour = lambda k: (40 + (k % 2) * 160, (k * 7) % 256, (k // 32) * 40)  # noqa: E731
    return colour, [SubtitleState(rendered_words=[], start=float(k / clock), end=float((k + 1) / clock),
                                  background_color="#%02x%02x%02x" % colour(k)) for k in range(count)]


def _decode(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def _caption_lag_ms(tmp_path, rate, exact, vfr=False):
    """Lag between each export frame's time and the time of the state it shows."""
    video = VideoInfo(W, H, round(float(rate), 2), DURATION)
    style = _style(video)
    clock = overlay_frame_clock(video, style, frame_exact_output=exact)
    colour, states = _states(clock, int(DURATION * clock))
    out = tmp_path / f"out_{rate.numerator}_{exact}_{vfr}.mp4"
    compose(_source(tmp_path, rate, vfr), out, states, video, style, frame_exact_output=exact)
    frames = _decode(out).astype(int)
    lags = []
    for j, frame in enumerate(frames):
        mean = frame.reshape(-1, 3).mean(0)
        match = [k for k in range(len(states)) if all(abs(a - b) < t for a, b, t in zip(mean, colour(k), (30, 4, 15)))]
        if len(match) != 1:
            assert j == len(frames) - 1, j  # Only the closing frame may be blank.
            continue
        lags.append(float(Fraction(j) / exact_frame_rate(video.fps) - Fraction(match[0]) / clock) * 1000)
    return np.array(lags), out


@pytest.mark.parametrize("rate", [Fraction(24000, 1001), Fraction(579, 25)], ids=str)
def test_frame_exact_output_removes_fractional_rate_caption_lag(tmp_path, rate):
    legacy, _ = _caption_lag_ms(tmp_path, rate, exact=False)
    exact, _ = _caption_lag_ms(tmp_path, rate, exact=True)
    # The encoder's -r conversion shows composites ~60 ms late on average.
    assert legacy.mean() > 40
    # Compositing on the exact export clock: every frame shows its own state.
    assert np.abs(exact).max() < 1.0
    assert len(exact) == int(DURATION * rate)


def test_frame_exact_output_on_variable_rate_source_stays_on_the_export_clock(tmp_path):
    lags, out = _caption_lag_ms(tmp_path, Fraction(579, 25), exact=True, vfr=True)
    assert np.abs(lags).max() < 1.0 and len(lags) == int(DURATION * Fraction(579, 25))
    probe = subprocess.run([FFMPEG, "-hide_banner", "-i", str(out)], capture_output=True, text=True).stderr
    assert "23.16 fps" in probe


def test_frame_exact_output_is_deterministic(tmp_path):
    rate = Fraction(24000, 1001)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, first = _caption_lag_ms(tmp_path / "a", rate, exact=True)
    _, second = _caption_lag_ms(tmp_path / "b", rate, exact=True)
    assert np.array_equal(_decode(first), _decode(second))


def test_default_export_command_is_unchanged(tmp_path, monkeypatch):
    """Without the flag the final FFmpeg invocation keeps its established arguments."""
    calls = []
    monkeypatch.setattr(compositor, "run_ffmpeg", lambda *args: calls.append(args))
    compositor._compose_normal(tmp_path / "s.mp4", tmp_path / "o.mkv", tmp_path / "out.mp4",
                               render_fps=30, output_fps=23.98)
    args = calls[-1]
    graph = args[args.index("-filter_complex") + 1]
    assert graph.startswith("[0:v:0]fps=30[prepared];[prepared][1:v:0]overlay=")
    assert args[args.index("-r") + 1] == "23.98"
    calls.clear()
    compositor._compose_normal(tmp_path / "s.mp4", tmp_path / "o.mkv", tmp_path / "out.mp4",
                               render_fps=Fraction(24000, 1001), output_fps=23.98, frame_exact_output=True)
    args = calls[-1]
    assert "fps=24000/1001" in args[args.index("-filter_complex") + 1]
    assert args[args.index("-r") + 1] == "24000/1001"


def test_frame_exact_output_rejects_unsupported_compositing(tmp_path):
    with pytest.raises(ValueError, match="normal compositing"):
        compositor._compose_final(tmp_path / "s.mp4", tmp_path / "o.mkv", tmp_path / "out.mp4", tmp_path,
                                  VideoInfo(W, H, 23.98, 1.), behind_subject=True, frame_analyses=[],
                                  occlusion_decisions=[], mask_dilate=0, mask_blur=0, frame_exact_output=True)
