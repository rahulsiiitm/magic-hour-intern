"""Opt-in frame-exact export: frame clock owner, fractional/VFR caption timing, replay determinism."""
from __future__ import annotations

import subprocess
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from magic_hour_subtitles._0_media.ffmpeg import exact_frame_rate, get_ffmpeg_exe
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._5_render import compositor
from magic_hour_subtitles._5_render.compositor import composite_frame_rate, compose, export_frame_rate, overlay_frame_clock
from magic_hour_subtitles.core.models import LayoutConfig, RenderedWord, StyleConfig, SubtitleState, VideoInfo
from magic_hour_subtitles.core.contracts import CaptionStyleMode

FFMPEG = get_ffmpeg_exe()
W, H, DURATION = 320, 180, 3.0


def _style(video):
    return resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())[0]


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


@pytest.mark.parametrize("fps, expected", [
    (15.0, Fraction(15)), (24.0, Fraction(24)), (25.0, Fraction(25)), (30.0, Fraction(30)), (60.0, Fraction(60)),
    (23.98, Fraction(24000, 1001)), (29.97, Fraction(30000, 1001)),
])
def test_exact_source_rate_keeps_every_source_rate(fps, expected):
    video = VideoInfo(640, 360, fps, 3.0)
    style = _style(video)
    assert overlay_frame_clock(video, style, frame_exact_output=True, exact_source_rate=True) == expected
    # It only refines frame-exact output; alone it changes nothing.
    assert composite_frame_rate(video, style, exact_source_rate=True) == composite_frame_rate(video, style)


@pytest.mark.parametrize("rate", [24, 25])
def test_whole_number_rate_export_repeats_no_source_frames(tmp_path, rate):
    import av

    source = tmp_path / "moving.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r={rate}:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
    video = VideoInfo(W, H, float(rate), 2.0)
    style = replace(_style(video), opening_fade_duration_ms=0)
    states = [SubtitleState([RenderedWord("SYNC", 160, 130)], 0.5, 1.5)]
    counts = {}
    for exact_source_rate in (False, True):
        output = tmp_path / f"out_{exact_source_rate}.mp4"
        compose(source, output, states, video, style, frame_exact_output=True,
                causal_word_reveal=True, exact_source_rate=exact_source_rate)
        with av.open(str(output)) as container:
            stream = container.streams.video[0]
            counts[exact_source_rate] = (stream.average_rate, len(_decode(output)))
    # A plan sealed without the flag keeps the filled 30 FPS clock on replay.
    assert counts[False] == (30, 60)
    assert counts[True] == (rate, 2 * rate)


def _source(tmp_path, rate, vfr=False):
    path = tmp_path / f"src_{rate.numerator}_{rate.denominator}_{vfr}.mp4"
    # A variable-rate source: duplicated/dropped timestamps around the nominal clock.
    jitter = ["-vf", "setpts='N/FRAME_RATE/TB+if(eq(mod(N\\,5)\\,2)\\,0.012/TB\\,0)'", "-fps_mode", "vfr"] if vfr else []
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=black:s={W}x{H}:r={rate.numerator}/{rate.denominator}:d={DURATION}",
                    *jitter, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.mark.parametrize("blend", ["normal", "difference"])
def test_export_keeps_advertised_clock_after_decoded_audio_ends(tmp_path, blend):
    """An AAC edit-list/priming discrepancy must not shorten the approved clock."""
    import av
    from dataclasses import replace

    from magic_hour_subtitles._0_media.ffmpeg import get_media_duration

    source = tmp_path / "source.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=black:s={W}x{H}:r=30:d=0.5", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000:duration=0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source)], check=True)
    # Model the source's advertised container end after its decoded end.
    video = VideoInfo(W, H, 30, 0.6)
    style = replace(_style(video), text_blend_mode=blend, opening_fade_duration_ms=0)
    state = SubtitleState([RenderedWord("END", 40, 110)], 0, 0.4)
    output = tmp_path / "output.mp4"
    compose(source, output, [state], video, style, frame_exact_output=True)
    assert abs(get_media_duration(output) - 0.6) < 0.002
    with av.open(str(source)) as before, av.open(str(output)) as after:
        assert before.streams.video[0].frames == after.streams.video[0].frames
        audio = after.streams.audio[0]
        assert abs(float(audio.duration * audio.time_base) - 0.6) < 1 / 48000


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
    with pytest.raises(ValueError, match="behind-subject"):
        compositor._compose_final(tmp_path / "s.mp4", tmp_path / "o.mkv", tmp_path / "out.mp4", tmp_path,
                                  VideoInfo(W, H, 23.98, 1.), behind_subject=True, frame_analyses=[],
                                  occlusion_decisions=[], mask_dilate=0, mask_blur=0, frame_exact_output=True)


def test_headline_blocks_composite_on_the_exact_clock(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(compositor, "_compose_headline_alpha", lambda *args, **kwargs: seen.update(kwargs))
    clock = Fraction(24000, 1001)
    compositor._compose_final(tmp_path / "s.mp4", tmp_path / "o.mkv", tmp_path / "out.mp4", tmp_path,
                              VideoInfo(W, H, 23.98, 1.), behind_subject=True, frame_analyses=[object()],
                              occlusion_decisions=[], mask_dilate=0, mask_blur=0, render_fps=clock,
                              headline_blocks=({"mode": "BEHIND_SUBJECT"},), frame_exact_output=True)
    assert seen["frame_exact_output"] and seen["render_fps"] == clock


@pytest.mark.parametrize('pattern', ['dropped_bursts', 'irregular_durations', 'delayed_video_start'])
def test_real_irregular_pts_keep_picture_caption_audio_and_frame_count_synchronized(tmp_path, pattern):
    """Unlike sub-frame jitter, these fixtures have measurable decoded PTS gaps.

    The product deliberately fills a CFR export clock. Source PTS choose the
    picture; timed overlay states choose the caption on that same clock.
    """
    import av
    from magic_hour_subtitles._0_media.ffmpeg import get_video_stream_format, get_media_duration
    from magic_hour_subtitles.core.models import RenderedWord
    source = tmp_path / 'irregular.mp4'
    graph = { 'dropped_bursts': "select='not(between(n,3,4)+between(n,17,24)+eq(mod(n,11),7))'",
              'irregular_durations': "setpts='(N+floor(N/4))/30/TB'",
              'delayed_video_start': "select='gte(n,5)*not(between(n,17,24))'" }[pattern]
    source_duration = 2.4 if pattern == 'irregular_durations' else 3.
    subprocess.run([FFMPEG,'-v','error','-y','-f','lavfi','-i',f'testsrc2=s={W}x{H}:r=30:d={source_duration}',
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=3',
                    '-vf',graph,'-fps_mode','vfr','-c:v','libx264','-pix_fmt','yuv420p',
                    '-c:a','aac','-t','3',str(source)],check=True)
    with av.open(str(source)) as container:
        pts = [float(frame.pts*frame.time_base) for frame in container.decode(video=0)]
    gaps = np.diff(pts)
    assert len(set(np.round(gaps,6))) >= 2
    assert max(gaps) >= (.06 if pattern == 'irregular_durations' else .25)
    if pattern == 'delayed_video_start':
        assert pts[0] >= .16  # audio starts first, as in the real Smriti cut
    rate = Fraction(24000,1001)
    video = VideoInfo(W,H,23.98,3.)
    from dataclasses import replace
    style = replace(_style(video), opening_fade_duration_ms=0)
    on, off = .736, 1.427
    word = RenderedWord('SYNC',160,130)
    states = [SubtitleState(rendered_words=[word],start=on,end=off)]
    output = tmp_path/'captioned.mp4'
    compose(source,output,states,video,style,frame_exact_output=True)
    reference = tmp_path/'clock.mp4'
    subprocess.run([FFMPEG,'-v','error','-y','-i',str(source),'-vf','fps=24000/1001',
                    '-fps_mode','cfr','-r','24000/1001','-c:v','libx264','-crf','18',
                    '-pix_fmt','yuv420p','-an',str(reference)],check=True)
    actual, expected = _decode(output), _decode(reference)
    assert len(actual) == len(expected)  # no additional/dropped picture frames
    # Caption is in the lower half. Upper picture samples must remain on the
    # authoritative source-PTS clock, including across the long dropped burst.
    assert np.mean(np.abs(actual[:,:45].astype(float)-expected[:,:45])) < 2.0
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_state_bounds
    x0,y0,x1,y1 = map(int,measure_rendered_state_bounds(style,states[0]))
    changed = np.mean(np.abs(actual[:,y0:y1,x0:x1].astype(float)-expected[:,y0:y1,x0:x1]),axis=(1,2,3)) > 8.0
    from magic_hour_subtitles._4_layout.keyframe_sampling import export_frame_index
    expected_on, expected_off = export_frame_index(on,rate),export_frame_index(off,rate)
    assert abs(int(np.flatnonzero(changed)[0])-expected_on) <= 1
    assert abs(int(np.flatnonzero(changed)[-1])-(expected_off-1)) <= 1
    fmt = get_video_stream_format(output)
    assert fmt.codec == 'h264' and fmt.pixel_format == 'yuv420p'
    with av.open(str(output)) as container:
        assert len(container.streams.audio) == 1
        audio = container.streams.audio[0]
        assert abs(float(audio.duration*audio.time_base)-3.) < .05
    assert abs(get_media_duration(output)-3.) <= 1/float(rate)+.03
    repeated = tmp_path/'repeated.mp4'
    compose(source,repeated,states,video,style,frame_exact_output=True)
    assert np.array_equal(actual,_decode(repeated))
