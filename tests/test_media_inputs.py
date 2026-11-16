"""Uploads that are valid video but not a plain upright even-sized MP4.

Phone clips stored sideways with a rotation tag, odd picture sizes, browser
recordings without a duration header, and file names or titles that look like
sizes must all be read as players show them and export as playable video.
"""
import subprocess

import numpy as np
import pytest

from magic_hour_subtitles._0_media import ffmpeg
from magic_hour_subtitles._0_media.ffmpeg import (
    get_ffmpeg_exe, get_video_info, run_ffmpeg, source_preparation_filters)
from magic_hour_subtitles._0_media.frames import open_video_capture
from magic_hour_subtitles.core.models import SubtitleState
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import StyleConfig

PROBE = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip 1920x1080 final 60 fps.mp4':
  Metadata:
    title           : Shot in 3840x2160, 60 fps. Duration: 09:09:09.00, rotate : 90
    comment         : displaymatrix: rotation of 90.00 degrees
  Duration: 00:00:02.00, start: 0.000000, bitrate: 77 kb/s
  Stream #0:0[0x1](und): Video: mjpeg (Baseline), yuvj420p, 600x600, 90k tbr (attached pic)
  Stream #0:1[0x2](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 640x360 [SAR 1:1 DAR 16:9], 62 kb/s, 30 fps, 30 tbr, 15360 tbn (default)
  Stream #0:2[0x3](und): Audio: aac (LC), 44100 Hz, mono, fltp, 69 kb/s
"""


def test_size_rate_duration_and_rotation_come_from_the_stream_not_names_or_titles():
    line = ffmpeg._video_stream_line(PROBE)
    assert ffmpeg._parse_dimensions(line) == (640, 360)
    assert ffmpeg._parse_fps(line) == 30.0
    assert ffmpeg._parse_duration(PROBE) == 2.0
    assert ffmpeg._parse_rotation(PROBE) == 0.0
    assert ffmpeg._parse_rotation(PROBE + "      displaymatrix: rotation of -90.00 degrees\n") == -90.0
    # FFmpeg 8+ spelling (the Linux build bundled by current imageio-ffmpeg).
    assert ffmpeg._parse_rotation(PROBE + "      Display Matrix: rotation of 90.00 degrees\n") == 90.0
    with pytest.raises(ValueError, match="video stream"):
        ffmpeg._video_stream_line("Stream #0:0: Audio: mp3, 44100 Hz")


def _clip(path, *arguments, size="320x180"):
    run_ffmpeg("-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=15:duration=1",
               "-f", "lavfi", "-i", "sine=frequency=440:duration=1", *arguments, str(path))
    return path


def _frame(path, seconds=0.):
    """The frame shown at ``seconds`` (frame rates differ between source and export)."""
    import cv2
    capture = open_video_capture(path)
    while True:
        ok, frame = capture.read()
        assert ok
        if capture.get(cv2.CAP_PROP_POS_MSEC) / 1000. >= seconds - 1e-3:
            capture.release()
            return frame


def _export(source, output):
    """Burn one caption through the production compositor; return the export's info."""
    info = get_video_info(source)
    style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=24)
    compose(source, output, [SubtitleState([], 0., .5)], info, style)
    return info, get_video_info(output)


@pytest.fixture()
def upright(tmp_path):
    return _clip(tmp_path / "upright.mp4", "-pix_fmt", "yuv420p", size="180x320")


def test_a_sideways_phone_clip_is_analysed_and_exported_upright(tmp_path, upright):
    sideways = tmp_path / "sideways.mp4"
    run_ffmpeg("-y", "-i", str(upright), "-vf", "transpose=1", "-pix_fmt", "yuv420p", "-c:a", "copy", str(sideways))
    phone = tmp_path / "phone.mp4"
    # FFmpeg builds differ in how a stream copy can be given a rotation tag.
    for tagging in (("-display_rotation", "90", "-i", str(sideways), "-c", "copy"),
                    ("-i", str(sideways), "-c", "copy", "-metadata:s:v:0", "rotate=270")):
        run_ffmpeg("-y", *tagging, str(phone))
        if ffmpeg._parse_rotation(ffmpeg._probe(phone)):
            break
    else:
        pytest.skip("this FFmpeg build cannot write a rotation tag onto a copied stream")

    info = get_video_info(phone)
    assert (info.width, info.height) == (180, 320)
    frame, reference = _frame(phone), _frame(upright)
    assert frame.shape == reference.shape == (320, 180, 3)
    assert np.abs(frame.astype(float) - reference.astype(float)).mean() < 8  # Re-encoded once.

    expected, exported = _export(phone, tmp_path / "out.mp4")
    assert (exported.width, exported.height) == (expected.width, expected.height) == (180, 320)
    # The export's pixels are upright and carry no tag telling players to turn them again.
    probe = subprocess.run([get_ffmpeg_exe(), "-i", str(tmp_path / "out.mp4")], capture_output=True)
    assert b"rotation of" not in probe.stderr
    # 0.8 s is past the opening fade.
    exported_frame, reference = _frame(tmp_path / "out.mp4", .8), _frame(upright, .8)
    assert np.abs(exported_frame.astype(float) - reference.astype(float)).mean() < 12


def test_an_odd_sized_clip_exports_at_the_even_size_below(tmp_path):
    odd = _clip(tmp_path / "odd.mp4", "-pix_fmt", "yuv444p", size="321x181")
    assert source_preparation_filters(odd) == ["crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"]
    expected, exported = _export(odd, tmp_path / "out.mp4")
    assert (expected.width, expected.height) == (exported.width, exported.height) == (320, 180)


def test_an_ordinary_clip_needs_no_preparation(upright):
    assert source_preparation_filters(upright) == []


def test_a_recording_without_a_duration_header_is_measured(tmp_path):
    recording = tmp_path / "recording.webm"
    with recording.open("wb") as stream:
        subprocess.run([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc=size=320x180:rate=15:duration=1", "-c:v", "libvpx", "-f", "webm", "-live", "1", "-"],
                       stdout=stream, check=True)
    info = get_video_info(recording)
    assert (info.width, info.height) == (320, 180)
    assert info.duration == pytest.approx(1.0, abs=0.15)


def test_a_source_is_hashed_once_until_it_changes(tmp_path, monkeypatch):
    import hashlib
    import os
    from magic_hour_subtitles._0_media import identity
    source = tmp_path / "video.bin"
    source.write_bytes(b"first")
    opened = []
    real_open = type(source).open
    monkeypatch.setattr(type(source), "open", lambda self, *a, **k: (opened.append(self.name), real_open(self, *a, **k))[1])
    first = identity.media_sha256(source)
    assert identity.media_sha256(source) == first == hashlib.sha256(b"first").hexdigest()
    assert opened.count("video.bin") == 1
    source.write_bytes(b"second")
    os.utime(source, ns=(1, 1))  # Same length is still a new file once its time changes.
    assert identity.media_sha256(source) == hashlib.sha256(b"second").hexdigest()


@pytest.mark.parametrize("stream, side_data, expected", [
    ("640x360", "", []),
    ("640x360", "      displaymatrix: rotation of -90.00 degrees\n", ["sidedata=mode=delete:type=DISPLAYMATRIX"]),
    ("853x480", "", ["crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"]),
    ("853x481", "      displaymatrix: rotation of 90.00 degrees\n",
     ["sidedata=mode=delete:type=DISPLAYMATRIX", "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"]),
])
def test_preparation_and_reported_size_follow_the_probed_stream(monkeypatch, stream, side_data, expected):
    probe = (PROBE.replace("640x360", stream) + side_data)
    monkeypatch.setattr(ffmpeg, "_probe", lambda path: probe)
    monkeypatch.setattr(ffmpeg, "_precise_media_duration", lambda path, fallback: fallback)
    assert source_preparation_filters("clip.mp4") == expected
    width, height = (int(n) for n in stream.split("x"))
    if side_data:
        width, height = height, width
    info = get_video_info("clip.mp4")
    assert (info.width, info.height, info.fps, info.duration) == (width - width % 2, height - height % 2, 30.0, 2.0)
