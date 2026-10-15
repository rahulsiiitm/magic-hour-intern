from pathlib import Path
import http.client
import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import web.server as studio

from web.server import build_pipeline_config


def test_creative_uses_profile_routing_without_free_form_planner(tmp_path):
    config = build_pipeline_config(
        Path("input.mp4"),
        tmp_path / "output.mp4",
        {"engine": "creative", "preset": "auto"},
        device="cpu",
        compute_type="int8",
    )

    assert config.auto_classify_content is True
    assert config.creative_style is True
    assert config.dynamic_captions is True
    assert config.ai_creative is False
    assert config.ai_vision is True
    assert config.ai_palette is True
    assert config.caption_style_preset is None


def test_manual_preset_overrides_creative_auto_template(tmp_path):
    config = build_pipeline_config(
        Path("input.mp4"),
        tmp_path / "output.mp4",
        {"engine": "creative", "preset": "sara"},
        device="cpu",
        compute_type="int8",
    )

    assert config.auto_classify_content is True
    assert config.caption_style_preset == "sara"


def test_normal_does_not_enable_profile_routing(tmp_path):
    config = build_pipeline_config(
        Path("input.mp4"),
        tmp_path / "output.mp4",
        {"engine": "normal", "preset": "auto"},
        device="cpu",
        compute_type="int8",
    )

    assert config.auto_classify_content is False
    assert config.ai_palette is False
    assert config.creative_style is False
    assert config.dynamic_captions is True
    assert config.ai_creative is False


def test_studio_catalog_uses_production_template_ids():
    from unittest.mock import Mock
    from web.server import StudioRequestHandler
    from magic_hour_subtitles._3_creative.style.template_registry import EXPERIMENTAL_TEMPLATE_IDS, MANUAL_TEMPLATE_IDS
    handler = Mock()
    StudioRequestHandler.handle_presets(handler)
    payload = handler.send_json.call_args.args[0]
    assert [item["id"] for item in payload["presets"]] == ["auto", *MANUAL_TEMPLATE_IDS]
    labels = {item["id"]: item["label"] for item in payload["presets"]}
    assert labels["ezra"] == "Ezra (experiment)" and labels["sara"] == "Sara"
    assert all(labels[t].endswith("(experiment)") for t in EXPERIMENTAL_TEMPLATE_IDS)


@pytest.fixture
def studio_http(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    directories = {
        "REPO_ROOT": root, "WEB_DIR": root / "web", "UPLOAD_DIR": root / "uploads",
        "OUTPUT_DIR": root / "outputs", "BENCHMARKS_DIR": root / "samples",
    }
    for name, directory in directories.items():
        directory.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(studio, name, directory)
    (root / "assets" / "inputs").mkdir(parents=True)
    (root / "web" / "app.css").write_bytes(b"public-css")
    monkeypatch.setattr(studio, "JOBS", {})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
    ))
    server = studio.ThreadingHTTPServer(("127.0.0.1", 0), studio.StudioRequestHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(path, *, method="GET", body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    yield root, request
    for job in studio.JOBS.values():
        job.update(cancelled=True, status="cancelled")
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def _multipart(parts, boundary="upload-boundary"):
    body = bytearray()
    for name, filename, data in parts:
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        body.extend(f"--{boundary}\r\n{disposition}\r\n\r\n".encode())
        body.extend(data)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body)


@pytest.mark.parametrize("path", [
    "/static/../private.txt", "/static/%2e%2e/private.txt",
    "/static/..%5cprivate.txt", "/media/../repo-sibling/clip.mp4",
    "/media/private.mp4", "/media/uploads/private.txt",
])
def test_serving_rejects_traversal_and_nonmedia(studio_http, path):
    root, request = studio_http
    (root / "private.txt").write_bytes(b"private")
    (root / "private.mp4").write_bytes(b"private")
    (root / "uploads" / "private.txt").write_bytes(b"private")
    sibling = root.parent / "repo-sibling"
    sibling.mkdir()
    (sibling / "clip.mp4").write_bytes(b"private")
    assert request(path)[0] == 404
    assert request("/static/app.css")[2] == b"public-css"


@pytest.mark.parametrize("payload", [
    b"\x00\xffvideo", b"video\r\n", b"\r\n--upload-boundary-lookalike\r\n",
    b"x" * 65535 + b"\r\n" + b"binary\x00\xff" * 20000,
], ids=["binary", "trailing-crlf", "boundary-lookalike", "large-binary"])
def test_multipart_preserves_binary_and_ignores_other_fields(studio_http, monkeypatch, payload):
    root, request = studio_http
    from magic_hour_subtitles.core.models import VideoInfo
    monkeypatch.setattr(studio, "get_video_info", lambda path: VideoInfo(320, 240, 30, 1))
    body = _multipart([("before", None, b"before"), ("file", "same.mp4", payload),
                       ("after", None, b"after")])
    status, _, data = request("/api/upload", method="POST", body=body,
        headers={"Content-Type": 'multipart/form-data; boundary="upload-boundary"'})
    assert status == 200
    result = json.loads(data)
    assert Path(result["path"]).read_bytes() == payload
    assert request(result["media_url"])[2] == payload
    status, _, data = request("/api/upload", method="POST", body=body,
        headers={"Content-Type": "multipart/form-data; boundary=upload-boundary"})
    assert status == 200
    assert json.loads(data)["path"] != result["path"]
    assert Path(result["path"]).read_bytes() == payload
    assert not list((root / "uploads").glob("*.upload"))


@pytest.mark.parametrize("failure", ["truncated", "multiple-files", "invalid-video", "missing-boundary"])
def test_bad_uploads_leave_no_published_or_temporary_files(studio_http, monkeypatch, failure):
    root, request = studio_http
    from magic_hour_subtitles.core.models import VideoInfo
    monkeypatch.setattr(studio, "get_video_info", Mock(return_value=VideoInfo(320, 240, 30, 1)))
    parts = [("file", "clip.mp4", b"fixture")]
    if failure == "multiple-files":
        parts.append(("other", "clip.mp4", b"second"))
    body = _multipart(parts)
    if failure == "truncated":
        body = body[:-20]
    if failure == "invalid-video":
        studio.get_video_info.side_effect = ValueError("not a video")
    content_type = "multipart/form-data; boundary=upload-boundary"
    if failure == "missing-boundary":
        content_type = "multipart/form-data"
    assert request("/api/upload", method="POST", body=body,
                   headers={"Content-Type": content_type})[0] == 400
    assert not list((root / "uploads").iterdir())


@pytest.mark.parametrize("header,expected", [
    ("bytes=0-1", b"ab"), ("bytes=1-", b"bc"), ("bytes=-2", b"bc"),
    ("bytes=0-99", b"abc"), ("bytes=-99", b"abc"),
])
def test_valid_byte_ranges(studio_http, header, expected):
    root, request = studio_http
    (root / "uploads" / "clip.mp4").write_bytes(b"abc")
    status, headers, body = request("/media/uploads/clip.mp4", headers={"Range": header})
    assert status == 206
    assert body == expected
    assert headers["Content-Length"] == str(len(expected))


@pytest.mark.parametrize("header", ["bytes=9-", "bytes=2-1", "bytes=-0", "bytes=-", "bytes=0-1,2-3"])
def test_unsatisfiable_ranges_return_416(studio_http, header):
    root, request = studio_http
    (root / "uploads" / "clip.mp4").write_bytes(b"abc")
    status, headers, body = request("/media/uploads/clip.mp4", headers={"Range": header})
    assert status == 416
    assert headers["Content-Range"] == "bytes */3"
    assert headers["Content-Length"] == "0"
    assert body == b""


def test_empty_media_has_no_satisfiable_range(studio_http):
    root, request = studio_http
    (root / "uploads" / "empty.mp4").touch()
    assert request("/media/uploads/empty.mp4", headers={"Range": "bytes=0-"})[0] == 416


@pytest.mark.parametrize("failure", ["color", "external", "engine", "json-array"])
def test_invalid_generate_requests_are_rejected_before_queuing(studio_http, monkeypatch, failure):
    root, request = studio_http
    video = root / "uploads" / "clip.mp4"
    video.touch()
    params = {"input_video": str(video)}
    if failure == "color":
        params["caption_accent_color"] = "invalid"
    elif failure == "external":
        outside = root.parent / "outside.mp4"
        outside.touch()
        params["input_video"] = str(outside)
    elif failure == "engine":
        params["engine"] = "unknown"
    else:
        params = []
    pipeline = Mock()
    monkeypatch.setattr(studio, "run_pipeline", pipeline)
    assert request("/api/generate", method="POST", body=json.dumps(params).encode())[0] == 400
    assert not studio.JOBS
    pipeline.assert_not_called()


def test_worker_initialization_failure_has_terminal_status(studio_http):
    root, _request = studio_http
    video = root / "uploads" / "clip.mp4"
    video.touch()
    studio.JOBS["failed-init"] = {"logs": []}
    with patch("web.server.threading.Thread") as heartbeat:
        studio.run_pipeline_worker("failed-init", {"input_video": str(video), "caption_accent_color": "bad"})
    heartbeat.assert_not_called()
    assert studio.JOBS["failed-init"]["status"] == "failed"
    assert "caption_accent_color" in studio.JOBS["failed-init"]["error"]


def test_same_second_jobs_use_distinct_outputs_and_preview_urls(studio_http, monkeypatch):
    root, request = studio_http
    video = root / "uploads" / "clip.mp4"
    video.write_bytes(b"fixture")
    paths = []
    def pipeline(config, **kwargs):
        config.output_video.write_bytes(str(len(paths)).encode())
        paths.append(config.output_video)
        return config.output_video
    monkeypatch.setattr(studio, "run_pipeline", pipeline)
    monkeypatch.setattr(studio, "time", SimpleNamespace(time=lambda: 1800000000., perf_counter=time.perf_counter))
    for _ in range(2):
        status, _, data = request("/api/generate", method="POST", body=json.dumps({"input_video": str(video)}).encode())
        assert status == 200
        job_id = json.loads(data)["job_id"]
        deadline = time.monotonic() + 3
        while studio.JOBS[job_id]["status"] not in ("failed", "completed") and time.monotonic() < deadline:
            time.sleep(.01)
        job = studio.JOBS[job_id]
        assert job["status"] == "completed", job
        assert request(job["result"]["input_video_url"])[2] == b"fixture"
        assert request(job["result"]["output_video_url"])[0] == 200
    assert paths[0] != paths[1]
    assert paths[0].read_bytes() == b"0"
    assert paths[1].read_bytes() == b"1"
