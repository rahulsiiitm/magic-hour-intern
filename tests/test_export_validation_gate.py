"""Production success requires validation before atomic MP4 publication."""
from pathlib import Path
from unittest.mock import patch
import pytest
from magic_hour_subtitles.core.models import StyleConfig, VideoInfo, SubtitleState, RenderedWord
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._5_render.export import validate_exported_video
from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg, get_video_info
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def test_invalid_copy_export_does_not_replace_previous_success(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"invalid container")
    output = tmp_path / "output.mp4"
    output.write_bytes(b"previous successful output")
    with pytest.raises((ValueError, RuntimeError)):
        compose(source, output, [], VideoInfo(320, 240, 15, .6), StyleConfig())
    assert output.read_bytes() == b"previous successful output"


def test_invalid_render_export_does_not_publish(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "output.mp4"
    state = SubtitleState([RenderedWord("Test", 160, 100)], start=.1, end=.3)
    def invalid_final(source, overlay, staged, *args, **kwargs):
        staged.write_bytes(b"invalid rendered container")
    with patch("magic_hour_subtitles._5_render.compositor.run_ffmpeg"), \
         patch("magic_hour_subtitles._5_render.compositor._compose_final", side_effect=invalid_final), \
         pytest.raises((ValueError, RuntimeError)):
        compose(source, output, [state], VideoInfo(320, 240, 15, .6), StyleConfig(font_size=18, caption_style_mode=CaptionStyleMode.DYNAMIC))
    assert not output.exists()


@pytest.mark.parametrize("template_id", ["tech-premium", "sara", "redline_kinetic", "normal-subtitle"])
def test_real_short_export_and_saved_plan_replay_are_valid(tmp_path, template_id):
    from magic_hour_subtitles.core.models import Caption, Word, LayoutConfig
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
    from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
    from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (
        compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan)
    from magic_hour_subtitles._3_creative.creative_plan_replay import compose_creative_plan, render_from_creative_plan
    from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan
    from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
    source = tmp_path / "source.mp4"
    dimensions = (320, 240)
    run_ffmpeg("-y", "-f", "lavfi", "-i", f"color=c=gray:s={dimensions[0]}x{dimensions[1]}:r=15:d=0.6",
               "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.6",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source))
    video = get_video_info(source)
    template = resolve_production_template(explicit_template=template_id).template
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    from magic_hour_subtitles._3_creative.style.template_adaptation import apply_template_execution_settings
    style, layout = apply_template_execution_settings(style, layout, template, video)
    plans = analyze_captions([Caption([Word("Hello", .1, .3)])])
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    plans, _, style = creative_plan_to_layout_input(draft, plans, style)
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states(plans)
    final = finalize_creative_plan(draft, states=states, plans=plans, style=style, layout=layout,
                                  video_info=video, source_video=source, composition=template.composition)
    artifact = tmp_path / "plan.json"
    save_creative_plan(final, artifact)
    with patch("magic_hour_subtitles._5_render.compositor.validate_exported_video", wraps=validate_exported_video) as gate:
        initial = compose_creative_plan(final, source, tmp_path / "initial.mp4", video)
        replay = render_from_creative_plan(artifact, source, tmp_path / "replay.mp4")
    assert gate.call_count == 2
    assert all(call.kwargs["require_audio"] for call in gate.call_args_list)
    assert validate_exported_video(initial, video, require_audio=True).width == dimensions[0]
    assert validate_exported_video(replay, video, require_audio=True).height == dimensions[1]
    assert abs(get_video_info(initial).duration - video.duration) < .12
    from PIL import Image
    for name, path in (("initial", initial), ("replay", replay)):
        run_ffmpeg("-y", "-ss", "0.2", "-i", str(path), "-frames:v", "1", str(tmp_path / (name + ".png")))
    assert Image.open(tmp_path / "initial.png").tobytes() == Image.open(tmp_path / "replay.png").tobytes()
    from magic_hour_subtitles._0_media.ffmpeg import get_video_stream_format
    for path in (initial, replay):
        stream = get_video_stream_format(path)
        assert (stream.codec, stream.profile, stream.pixel_format) == ("h264", "High", "yuv420p")


@pytest.mark.parametrize(("line", "expected"), [
    ("Stream #0:0[0x1](und): Video: h264 (High 4:4:4 Predictive) (avc1 / 0x31637661), "
     "yuv444p(progressive), 720x1280, 29.97 fps", ("h264", "High 4:4:4 Predictive", "yuv444p")),
    ("Stream #0:0[0x1](eng): Video: h264 (High) (avc1 / 0x31637661), "
     "yuv420p(tv, bt709, progressive), 1886x1060 [SAR 1:1 DAR 943:530], 22.98 fps",
     ("h264", "High", "yuv420p")),
    ("Stream #0:0: Video: png (MPNG / 0x474E504D), rgba(pc, gbr/unknown/unknown), 320x240",
     ("png", None, "rgba")),
])
def test_video_stream_format_parsing(line, expected):
    from magic_hour_subtitles._0_media.ffmpeg import _parse_video_stream_format
    stream = _parse_video_stream_format("Input #0, mov,mp4\n  " + line + "\n")
    assert (stream.codec, stream.profile, stream.pixel_format) == expected


def test_validation_rejects_unplayable_pixel_format(tmp_path):
    unplayable = tmp_path / "yuv444.mp4"
    run_ffmpeg("-y", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=15:d=0.4",
               "-c:v", "libx264", "-pix_fmt", "yuv444p", str(unplayable))
    with pytest.raises(ValueError, match="yuv420p"):
        validate_exported_video(unplayable, VideoInfo(320, 240, 15, .4))
    assert validate_exported_video(unplayable, require_playable_format=False).width == 320


def test_captionless_export_converts_unplayable_source(tmp_path):
    source = tmp_path / "yuv444.mp4"
    run_ffmpeg("-y", "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=15:d=0.6",
               "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.6",
               "-c:v", "libx264", "-pix_fmt", "yuv444p", "-c:a", "aac", str(source))
    font = Path(__file__).resolve().parents[1] / "assets/fonts/Inter/static/Inter_24pt-Medium.ttf"
    output = compose(source, tmp_path / "out.mp4", [], get_video_info(source),
                     StyleConfig(font_path=str(font), font_size=18))
    from magic_hour_subtitles._0_media.ffmpeg import get_video_stream_format
    assert get_video_stream_format(output).pixel_format == "yuv420p"


def test_odd_dimensions_fail_before_rendering(tmp_path):
    state = SubtitleState([RenderedWord("Test", 10, 10)], start=.1, end=.3)
    with patch("magic_hour_subtitles._5_render.compositor.run_ffmpeg") as encoder, \
         pytest.raises(ValueError, match="even"):
        compose(tmp_path / "source.mp4", tmp_path / "out.mp4", [state],
                VideoInfo(321, 240, 15, .6), StyleConfig(font_size=18, caption_style_mode=CaptionStyleMode.DYNAMIC))
    encoder.assert_not_called()


def test_masked_composite_uses_playable_encoder_settings(tmp_path):
    from magic_hour_subtitles._5_render.compositor import _compose_behind_subject
    with patch("magic_hour_subtitles._5_render.compositor.iter_dense_masks", return_value=(15., 0, iter(()))), \
         patch("magic_hour_subtitles._5_render.compositor.run_ffmpeg") as encoder:
        _compose_behind_subject(tmp_path / "source.mp4", tmp_path / "overlay.mkv", tmp_path / "out.mp4",
                                tmp_path, VideoInfo(320, 240, 15, .6), [], [], 2, 5, False)
    final = encoder.call_args_list[-1].args
    assert final[final.index("-pix_fmt") + 1] == "yuv420p"
    assert final[final.index("-profile:v") + 1] == "high"
    assert "+faststart" in final


def test_approved_occlusion_failure_cannot_silently_change_render_mode(tmp_path):
    from magic_hour_subtitles._5_render.compositor import _compose_final
    from magic_hour_subtitles.core.models import Caption, CaptionPlan, CaptionStyle, Word, Tone, OcclusionDecision
    plan = CaptionPlan(Caption([Word("Test", .1, .3)]), Tone.NEUTRAL, (),
                       CaptionStyle("#FFFFFF", "#FFFFFF", "#FFFFFF"))
    decision = OcclusionDecision(plan, True, .2, .1, "approved")
    with patch("magic_hour_subtitles._5_render.compositor._compose_behind_subject", side_effect=RuntimeError("encoder failure")), \
         patch("magic_hour_subtitles._5_render.compositor._compose_normal") as fallback, \
         pytest.raises(RuntimeError, match="refusing to change"):
        _compose_final(tmp_path / "source.mp4", tmp_path / "overlay.mkv", tmp_path / "out.mp4",
                       tmp_path, VideoInfo(320, 240, 15, .6), behind_subject=True,
                       frame_analyses=[object()], occlusion_decisions=[decision],
                       mask_dilate=2, mask_blur=5, strict_execution=True)
    fallback.assert_not_called()
