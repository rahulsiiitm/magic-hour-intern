"""JSON integration boundary (magic_hour_subtitles.api): request, result, catalog and error codes."""

import json
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from magic_hour_subtitles import api
from magic_hour_subtitles._3_creative.style.caption_overrides import OVERRIDE_FONTS, supported_overrides
from magic_hour_subtitles._3_creative.style.template_registry import (
    DRAFT_TEMPLATE_IDS, FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG)
from magic_hour_subtitles.core.models import VideoInfo


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "in.mp4"
    path.write_bytes(b"not decoded in these tests")
    return path


def request(video, **fields):
    return {"schema": "render-request.v1", "input_video": str(video),
            "output_video": str(video.with_name("out.mp4")), "template": "sara", **fields}


@pytest.mark.parametrize("change, code, message", [
    ({"schema": "render-request.v2"}, "INVALID_REQUEST", "must be 'render-request.v1'"),
    ({"extra": 1}, "INVALID_REQUEST", "Unknown request fields: extra"),
    ({"export_srt": "yes"}, "INVALID_REQUEST", "'export_srt' must be boolean"),
    ({"timeout_seconds": 0}, "INVALID_REQUEST", "finite positive"),
    ({"max_video_seconds": -5}, "INVALID_REQUEST", "'max_video_seconds' must be a finite positive"),
    ({"device": "tpu"}, "INVALID_REQUEST", "one of cuda, cpu"),
    ({"platform": "youtube"}, "INVALID_REQUEST", "one of tiktok, reels, shorts"),
    ({"template": "comic"}, "UNKNOWN_TEMPLATE", "Unknown template 'comic'"),
    ({"template": "billboard", "look": "neon"}, "UNKNOWN_LOOK", "one-word, classic"),
    ({"overrides": {"text_color": "red"}}, "INVALID_OVERRIDE", "#RRGGBB"),
    ({"overrides": {"highlight_font": "anton"}}, "INVALID_OVERRIDE", "cannot override highlight_font"),
    ({"overrides": {"font": "comic-sans"}}, "INVALID_OVERRIDE", "Unknown font"),
    ({"overrides": {"size": 2}}, "INVALID_OVERRIDE", "Unknown override fields: size"),
    ({"words_file": "missing.json"}, "INVALID_REQUEST", "words_file not found"),
])
def test_bad_requests_fail_with_a_stable_code_and_a_fix(video, change, code, message):
    with pytest.raises(api.ApiError, match=message) as error:
        api.parse_request(request(video, **change))
    assert error.value.code == code


def test_missing_fields_and_files_are_named(video, tmp_path):
    data = request(video)
    del data["template"]
    with pytest.raises(api.ApiError, match="Missing required field 'template'"):
        api.parse_request(data)
    with pytest.raises(api.ApiError) as error:
        api.parse_request(request(tmp_path / "nope.mp4"))
    assert error.value.code == "INPUT_NOT_FOUND"


def test_a_valid_request_takes_defaults(video):
    parsed = api.parse_request(request(video, look=None, overrides={"font": "outfit", "text_color": "#ffe45c"}))
    assert (parsed.language, parsed.export_srt, parsed.device, parsed.timeout_seconds) == ("auto", True, "cuda", None)
    assert parsed.overrides.text_color == "#FFE45C" and parsed.overrides.requested() == ("font", "text_color")


@pytest.mark.parametrize("info, limit", [
    (VideoInfo(720, 1280, 30., 10.), 7200.),      # short clips get the two-hour floor
    (VideoInfo(1920, 1080, 30., 600.), 18000.),
    (VideoInfo(2160, 3840, 30., 180.), 21600.),   # 4K is four times the pixels
    (VideoInfo(1920, 1080, 60., 300.), 18000.),   # 60 fps is twice the frames
])
def test_the_default_time_limit_grows_with_the_video(info, limit):
    assert api.default_timeout_seconds(info) == pytest.approx(limit)


@pytest.mark.parametrize("fields, limit", [({}, 7200.), ({"timeout_seconds": None}, 7200.),
                                           ({"timeout_seconds": 90}, 90.)])
def test_a_render_uses_the_requests_limit_or_sizes_one_from_the_video(video, fields, limit):
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(2160, 3840, 30., 60.)),          patch("magic_hour_subtitles.isolated.run_pipeline_isolated", side_effect=RuntimeError("stop here")) as run:
        api.render(request(video, **fields))
    assert run.call_args.kwargs["timeout_seconds"] == pytest.approx(limit)


def test_the_schema_comes_from_the_validators_own_fields():
    schema = api.request_schema()
    assert set(schema["properties"]) == set(api._REQUEST_FIELDS)
    assert schema["required"] == ["schema", "input_video", "output_video", "template"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["overrides"]["properties"]) == set(api._OVERRIDE_FIELDS)
    assert set(api.result_schema()["properties"]["error"]["properties"]["code"]["enum"]) == set(api.ERROR_CODES)


def test_the_catalog_lists_every_offered_template_with_its_looks_and_controls():
    catalog = api.template_catalog()
    assert catalog["schema"] == "template-catalog.v1"
    entries = {t["id"]: t for t in catalog["templates"]}
    assert list(entries) == [*FINAL_TEMPLATE_IDS, *DRAFT_TEMPLATE_IDS]
    for template_id, entry in entries.items():
        assert set(entry["controls"]) == supported_overrides(TEMPLATE_CATALOG[template_id])
        assert entry["available"] == (entry["unavailable"] is None)
    assert entries["billboard"]["looks"] == ["one-word", "classic"]
    assert entries["billboard"]["default_look"] == "one-word" and entries["swatch"]["looks"] == []
    assert entries["swatch"]["default_look"] is None and entries["sara"]["looks"] == []
    assert entries["billboard"]["needs_person_matte"] and not entries["sara"]["needs_person_matte"]
    assert [f["id"] for f in catalog["fonts"]] == list(OVERRIDE_FONTS)
    json.dumps(catalog)


def test_the_json_path_builds_the_command_lines_exact_run(video, tmp_path):
    """One template run, two entry points: the configurations must match field for field."""
    from magic_hour_subtitles.cli import main
    info = VideoInfo(1920, 1080, 30., 10.)
    out = video.with_name("out.mp4")
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=info), \
         patch("magic_hour_subtitles.pipeline.run_pipeline") as run:
        result = CliRunner().invoke(main, [str(video), "-o", str(out), "--caption-style-preset", "glow_script",
                                           "--export-srt", "--preset", "reels", "--override-font", "outfit"])
    assert result.exit_code == 0, result.output
    cli_config = run.call_args[0][0]
    api_config = api.pipeline_config(api.parse_request(request(
        video, template="glow_script", platform="reels", overrides={"font": "outfit"})), info)
    differ = [f.name for f in fields(cli_config) if getattr(cli_config, f.name) != getattr(api_config, f.name)]
    assert differ == [], differ


def _isolated(**behaviour):
    def run(config, **kwargs):
        if "raise" in behaviour:
            raise behaviour["raise"]
        kwargs["diagnostics_callback"]({"words": 42, "speech_without_words": [[0.0, 2.3]],
                                        "requested_device": "cuda", "effective_device": "cpu"})
        out = Path(config.output_video)
        out.write_bytes(b"mp4")
        out.with_suffix(".srt").write_text("1")
        out.with_suffix(".creative-plan.json").write_text("{}")
        return out
    return run


def test_a_render_reports_outputs_words_and_warnings(video):
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(720, 1280, 30., 10.)), \
         patch("magic_hour_subtitles.isolated.run_pipeline_isolated", side_effect=_isolated()):
        result = api.render(request(video, overrides={"text_color": "#FFFFFF"}))
    assert result["status"] == "ok" and result["error"] is None
    assert result["output_video"].endswith("out.mp4") and result["srt"].endswith("out.srt")
    assert result["plan"].endswith("out.creative-plan.json")
    assert (result["words"], result["speech_without_words"], result["video_seconds"]) == (42, [[0.0, 2.3]], 10.)
    assert result["overrides"] == {"text_color": "#FFFFFF"}
    assert any("0.0-2.3s" in w for w in result["warnings"]) and any("instead of cuda" in w for w in result["warnings"])
    assert result["reused"] == []
    assert set(result) == set(api.result_schema()["properties"])


@pytest.mark.parametrize("error, status, code", [
    (TimeoutError("Pipeline exceeded 5 seconds"), "timed_out", "TIMEOUT"),
    (__import__("magic_hour_subtitles.isolated", fromlist=["x"]).PipelineCancelled("stop"), "cancelled", "CANCELLED"),
    (__import__("magic_hour_subtitles.isolated", fromlist=["x"]).PipelineFailed("ValueError", "bad words"),
     "failed", "RENDER_FAILED"),
])
def test_job_failures_become_results_not_exceptions(video, error, status, code):
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(720, 1280, 30., 10.)), \
         patch("magic_hour_subtitles.isolated.run_pipeline_isolated", side_effect=_isolated(**{"raise": error})):
        result = api.render(request(video))
    assert (result["status"], result["error"]["code"]) == (status, code)
    assert result["output_video"] is None and result["template"] == "sara"


def test_request_problems_and_unreadable_video_are_results_too(video):
    assert api.render({"schema": "x"})["error"]["code"] == "INVALID_REQUEST"
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", side_effect=RuntimeError("no video stream")):
        result = api.render(request(video))
    assert (result["status"], result["error"]["code"]) == ("failed", "INPUT_UNREADABLE")


def test_a_video_longer_than_the_requests_limit_is_refused_before_any_work(video):
    from magic_hour_subtitles.core.models import VideoInfo
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(1280, 720, 30., 601.)),          patch("magic_hour_subtitles.isolated.run_pipeline_isolated", side_effect=AssertionError("must not start")):
        result = api.render(request(video, max_video_seconds=600))
    assert (result["status"], result["error"]["code"]) == ("failed", "INPUT_TOO_LONG")
    assert "601.0 s" in result["error"]["message"] and "600 s" in result["error"]["message"]
    assert api.parse_request(request(video)).max_video_seconds is None  # No limit unless asked.


def test_missing_matte_weights_are_reported_before_any_work(video):
    with patch("magic_hour_subtitles._1_understanding.person_matte.missing_matte_weights", return_value=["sam2.1_t.pt"]):
        result = api.render(request(video, template="billboard"))
    assert result["error"]["code"] == "MODEL_MISSING" and "sam2.1_t.pt" in result["error"]["message"]


def test_the_command_line_prints_catalog_schema_and_results(video, tmp_path, capsys):
    assert api.main(["catalog"]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "template-catalog.v1"
    assert api.main(["schema", "request"]) == 0
    assert json.loads(capsys.readouterr().out)["$id"] == "render-request.v1"
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps({"schema": "render-request.v1"}))
    result_file = tmp_path / "result.json"
    assert api.main(["render", str(request_file), "--result", str(result_file)]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["error"]["code"] == "INVALID_REQUEST" == json.loads(result_file.read_text())["error"]["code"]


def test_an_unexpected_engine_error_is_still_a_result(video):
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(720, 1280, 30., 10.)), \
         patch("magic_hour_subtitles.isolated.run_pipeline_isolated", side_effect=KeyError("plan")):
        result = api.render(request(video))
    assert (result["status"], result["error"]["code"]) == ("failed", "RENDER_FAILED")
    assert result["error"]["message"].startswith("KeyError")


def test_a_failed_quality_gate_is_reported_but_still_delivered(video):
    def run(config, **kwargs):
        kwargs["diagnostics_callback"]({"words": 3, "speech_without_words": [], "requested_device": "cuda",
                                        "effective_device": "cuda", "reused": [],
                                        "quality": {"passed": False, "outside_frame": [1.25],
                                                    "unshown_words": [[0.5, "hello"]],
                                                    "undrawable_words": [[0.5, "музыка", "музыка"]]}})
        Path(config.output_video).write_bytes(b"mp4")
        return Path(config.output_video)
    with patch("magic_hour_subtitles._0_media.ffmpeg.get_video_info", return_value=VideoInfo(720, 1280, 30., 10.)), \
         patch("magic_hour_subtitles.isolated.run_pipeline_isolated", side_effect=run):
        result = api.render(request(video))
    assert result["status"] == "ok" and result["quality"]["passed"] is False
    assert any("Quality gate failed" in w and "1.25" in w and "hello" in w and "музыка" in w
               for w in result["warnings"])


def test_a_cpu_recovery_decode_after_a_gpu_transcription_is_not_reported_as_a_fallback():
    from types import SimpleNamespace
    def summary(primary):
        provenance = SimpleNamespace(speech_without_words=(), requested_device="cuda", effective_device="cpu",
                                     primary_device=primary)
        return api._summary(SimpleNamespace(speech_plan=SimpleNamespace(provenance=provenance), words=[],
                                            final_checks=None, speech_cache_hit=False, analysis_cache=None))
    assert summary("cuda")["effective_device"] == "cuda"  # Recovery windows ran on the CPU: a normal run.
    assert summary("cpu")["effective_device"] == "cpu"    # The main decode fell back: warn.
    assert summary("")["effective_device"] == "cpu"       # Older provenance without a primary device.
