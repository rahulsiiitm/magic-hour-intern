"""Process-isolated pipeline runner: limits, failures, logs and cleanup.

Spawn targets are module-level so the child can import them; none loads a
model, touches the GPU or needs media.
"""

import logging
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from magic_hour_subtitles import isolated
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig


def _config(tmp_path):
    return PipelineConfig(tmp_path / "input.mp4", tmp_path / "out" / "result.mp4", StyleConfig(), LayoutConfig())


def _logging_success(config, connection, workspace, summary=None):
    connection.send(("log", (logging.WARNING, "degraded route")))
    connection.send(("progress", ("Rendering", 1, 1)))
    config.output_video.write_bytes(b"export")
    connection.send(("result", str(config.output_video)))
    connection.close()


def _failing(config, connection, workspace, summary=None):
    (Path(workspace) / "scratch.bin").write_bytes(b"partial")
    connection.send(("error", ("FileNotFoundError", "Input video not found: input.mp4")))
    connection.close()


def _slow(config, connection, workspace, summary=None):
    (Path(workspace) / "scratch.bin").write_bytes(b"partial-scratch")
    config.output_video.write_bytes(b"partial-export")
    connection.send(("progress", ("Working", 0, 1)))
    time.sleep(60)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_timeout_must_be_finite_and_positive(tmp_path, timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        isolated.run_pipeline_isolated(_config(tmp_path), timeout_seconds=timeout)


def test_logs_reach_the_callback_or_the_package_logger(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(isolated, "_pipeline_process", _logging_success)
    records = []
    result = isolated.run_pipeline_isolated(_config(tmp_path), timeout_seconds=20,
                                            log_callback=lambda level, message: records.append((level, message)))
    assert result.read_bytes() == b"export" and records == [(logging.WARNING, "degraded route")]
    with caplog.at_level(logging.INFO, logger="magic_hour_subtitles"):
        isolated.run_pipeline_isolated(_config(tmp_path), timeout_seconds=20)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [(logging.WARNING, "degraded route")]
    assert not list((tmp_path / "out").glob(".*-job-*"))


def test_child_failure_keeps_its_exception_type_and_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(isolated, "_pipeline_process", _failing)
    with pytest.raises(isolated.PipelineFailed, match="Input video not found") as failure:
        isolated.run_pipeline_isolated(_config(tmp_path), timeout_seconds=20)
    assert failure.value.error_type == "FileNotFoundError"
    assert not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize("stop", ["timeout", "cancel", "success", "failure"])
def test_configured_scratch_volume_is_job_owned_and_cleaned(tmp_path, monkeypatch, stop):
    scratch = tmp_path / "scratch-volume"
    scratch.mkdir()
    sentinel = scratch / "other-job.bin"
    sentinel.write_bytes(b"preserve")
    monkeypatch.setenv("MAGIC_HOUR_TMP_DIR", str(scratch))
    target = _logging_success if stop == "success" else _failing if stop == "failure" else _slow
    monkeypatch.setattr(isolated, "_pipeline_process", target)
    progressed = []
    options = dict(timeout_seconds=3 if stop == "timeout" else 20,
                   progress_callback=lambda *event: progressed.append(event))
    if stop == "cancel":
        options["should_cancel"] = lambda: bool(progressed)
    if stop == "success":
        isolated.run_pipeline_isolated(_config(tmp_path), **options)
    else:
        error = {"timeout": TimeoutError, "cancel": isolated.PipelineCancelled,
                 "failure": isolated.PipelineFailed}[stop]
        with pytest.raises(error):
            isolated.run_pipeline_isolated(_config(tmp_path), **options)
    assert list(scratch.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"preserve"
    assert not list((tmp_path / "out").glob(".*-job-*"))
    assert os.environ["MAGIC_HOUR_TMP_DIR"] == str(scratch)
    if stop in {"timeout", "cancel"}:
        assert progressed, "The worker must have created scratch before it was stopped"


def test_scratch_setup_failure_removes_output_staging(tmp_path, monkeypatch):
    invalid = tmp_path / "not-a-directory"
    invalid.write_bytes(b"preserve")
    monkeypatch.setenv("MAGIC_HOUR_TMP_DIR", str(invalid))
    with pytest.raises(FileExistsError):
        isolated.run_pipeline_isolated(_config(tmp_path), timeout_seconds=20)
    assert invalid.read_bytes() == b"preserve"
    assert not list((tmp_path / "out").iterdir())


def test_process_start_failure_cleans_both_job_directories(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch-volume"
    monkeypatch.setenv("MAGIC_HOUR_TMP_DIR", str(scratch))
    context = isolated.multiprocessing.get_context("spawn")
    def fail():
        raise RuntimeError("spawn failed")
    monkeypatch.setattr(isolated.multiprocessing, "get_context", lambda *a: SimpleNamespace(
        Pipe=context.Pipe, Process=lambda **kw: SimpleNamespace(start=fail)))
    with pytest.raises(RuntimeError, match="spawn failed"):
        isolated.run_pipeline_isolated(_config(tmp_path), timeout_seconds=20)
    assert not list(scratch.iterdir())
    assert not list((tmp_path / "out").iterdir())


def test_child_overrides_explicit_scratch_root_with_private_job_directory(tmp_path, monkeypatch):
    job = tmp_path / "private-job"
    job.mkdir()
    monkeypatch.setenv("MAGIC_HOUR_TMP_DIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    if os.name != "nt":
        monkeypatch.setattr(os, "setsid", lambda: None)
    seen = []

    def pipeline(config, **kwargs):
        assert os.environ["MAGIC_HOUR_TMP_DIR"] == str(job)
        with tempfile.TemporaryDirectory(prefix="src_", dir=os.environ["MAGIC_HOUR_TMP_DIR"]) as path:
            assert Path(path).parent == job
        assert tempfile.gettempdir() == str(job)
        return config.output_video

    monkeypatch.setattr("magic_hour_subtitles.pipeline.run_pipeline", pipeline)
    isolated._pipeline_process(_config(tmp_path), SimpleNamespace(send=seen.append, close=lambda: None), str(job), None)
    assert seen[0][0] == "result"


@pytest.mark.parametrize("stop", ["should_cancel", "progress_raises"])
def test_cancellation_stops_the_job_and_publishes_nothing(tmp_path, monkeypatch, stop):
    monkeypatch.setattr(isolated, "_pipeline_process", _slow)
    progressed = []

    def progress(*event):
        progressed.append(event)
        if stop == "progress_raises":
            raise KeyboardInterrupt("caller stopped")

    expected = isolated.PipelineCancelled if stop == "should_cancel" else KeyboardInterrupt
    with pytest.raises(expected):
        isolated.run_pipeline_isolated(_config(tmp_path), timeout_seconds=20, progress_callback=progress,
                                       should_cancel=lambda: bool(progressed))
    assert not list((tmp_path / "out").iterdir())
