"""Run one pipeline job in its own process with a hard timeout and cancellation.

``run_pipeline`` is cooperative: it can only stop between stages. Integrators
that need a hard limit (a service worker, Studio) call
``run_pipeline_isolated`` instead. The job runs in a freshly spawned process
that owns every model and render resource; on timeout or cancellation its
whole process tree, including FFmpeg encoders, is killed and its private
workspace removed, so the GPU and disk are released. Only a completed export
(and its sibling artifacts such as the sealed plan) is published at
``config.output_video``.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from math import isfinite
from pathlib import Path
from typing import Any, Callable

from magic_hour_subtitles.core.models import PipelineConfig, PipelineDiagnostics

_log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int, int], None]
LogCallback = Callable[[int, str], None]


class PipelineCancelled(InterruptedError):
    """``should_cancel`` returned true; the job process tree was stopped."""


class PipelineFailed(RuntimeError):
    """The job process raised; ``error_type`` names the child's exception."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type


def _pipeline_process(config: PipelineConfig, connection, workspace: str,
                      diagnostics_summary: Callable[[PipelineDiagnostics], Any] | None) -> None:
    """Spawn target: all model and render work belongs to this process."""
    from magic_hour_subtitles.pipeline import run_pipeline

    if os.name != "nt":
        os.setsid()
    # The parent removes this directory even when a hard kill skips finally blocks.
    tempfile.tempdir = workspace
    os.environ["MAGIC_HOUR_TMP_DIR"] = workspace
    send_lock = threading.Lock()

    def send(kind, payload):
        with send_lock:
            connection.send((kind, payload))

    class ForwardLogs(logging.Handler):
        def emit(self, record):
            send("log", (record.levelno, record.getMessage()))

    package = logging.getLogger("magic_hour_subtitles")
    handler = ForwardLogs()
    package.addHandler(handler)
    package.setLevel(logging.INFO)
    try:
        result = run_pipeline(
            config,
            progress_callback=lambda *progress: send("progress", progress),
            diagnostics_callback=(lambda diag: send("diagnostics", diagnostics_summary(diag)))
            if diagnostics_summary else None,
        )
        send("result", str(result))
    except Exception as exc:
        send("error", (type(exc).__name__, str(exc)))
    finally:
        package.removeHandler(handler)
        connection.close()


def _stop_process_tree(process) -> None:
    """Reap the worker and its encoder children."""
    if process.is_alive():
        if os.name == "nt":
            stopped = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if stopped.returncode and process.is_alive():
                raise RuntimeError(f"Could not stop pipeline process tree: {stopped.stderr.decode(errors='replace')}")
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                process.kill()  # Cancellation can arrive before setsid().
    process.join()


def run_pipeline_isolated(
    config: PipelineConfig,
    *,
    timeout_seconds: float,
    should_cancel: Callable[[], bool] | None = None,
    progress_callback: ProgressCallback | None = None,
    diagnostics_summary: Callable[[PipelineDiagnostics], Any] | None = None,
    diagnostics_callback: Callable[[Any], None] | None = None,
    log_callback: LogCallback | None = None,
) -> Path:
    """Run ``config`` in a spawned process and return the published export.

    ``timeout_seconds`` bounds the whole job, including process startup and
    teardown. ``should_cancel`` is polled about every 100 ms. Progress arrives
    on ``progress_callback`` in this process; raising from it stops the job.
    ``diagnostics_summary`` runs in the child (it must be importable there, e.g.
    a module-level function) and reduces ``PipelineDiagnostics`` to something
    picklable for ``diagnostics_callback``. Engine log records are passed to
    ``log_callback(level, message)``, or re-emitted on this process's
    ``magic_hour_subtitles`` logger.

    Raises ``TimeoutError``, ``PipelineCancelled`` or ``PipelineFailed``; every
    exit stops the process tree and removes partial output and scratch files.
    """
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    output = Path(config.output_video).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        workspace = cleanup.enter_context(tempfile.TemporaryDirectory(
            prefix=f".{output.stem}-job-", dir=output.parent))
        scratch_base = os.environ.get("MAGIC_HOUR_TMP_DIR")
        if scratch_base:
            Path(scratch_base).mkdir(parents=True, exist_ok=True)
            scratch = cleanup.enter_context(tempfile.TemporaryDirectory(
                prefix=f".{output.stem}-job-", dir=scratch_base))
        else:
            scratch = workspace
        staged_output = Path(workspace) / "export" / output.name
        staged_output.parent.mkdir()
        staged_plan = str(staged_output.with_suffix(".creative-plan.json"))
        context = multiprocessing.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(target=_pipeline_process, args=(
            replace(config, output_video=staged_output), sender, scratch, diagnostics_summary))
        deadline = time.perf_counter() + timeout_seconds
        log = log_callback or (lambda level, message: logging.getLogger("magic_hour_subtitles").log(level, message))

        def check_limits():
            if should_cancel is not None and should_cancel():
                raise PipelineCancelled("Pipeline cancelled.")
            if time.perf_counter() >= deadline:
                raise TimeoutError(f"Pipeline exceeded {timeout_seconds:g} seconds")

        started = False
        try:
            process.start()
            started = True
            sender.close()
            while True:
                check_limits()
                if not receiver.poll(0.1):
                    if not process.is_alive():
                        raise RuntimeError(f"Pipeline exited without a result (exit code {process.exitcode})")
                    continue
                try:
                    kind, payload = receiver.recv()
                except EOFError as exc:
                    raise RuntimeError(f"Pipeline exited without a result (exit code {process.exitcode})") from exc
                if kind == "progress":
                    if progress_callback is not None:
                        progress_callback(*payload)
                elif kind == "diagnostics":
                    creative = payload.get("creative", {}) if isinstance(payload, dict) else {}
                    if creative.get("execution_plan_path") == staged_plan:
                        creative["execution_plan_path"] = str(output.with_suffix(".creative-plan.json"))
                    if diagnostics_callback is not None:
                        diagnostics_callback(payload)
                elif kind == "log":
                    log(*payload)
                elif kind == "error":
                    raise PipelineFailed(*payload)
                elif kind == "result":
                    # Wait for teardown under the same timeout/cancellation checks.
                    while process.is_alive():
                        check_limits()
                        process.join(timeout=0.1)
                    if process.exitcode:
                        raise RuntimeError(f"Pipeline failed during teardown (exit code {process.exitcode})")
                    if Path(payload) != staged_output or not staged_output.is_file():
                        raise RuntimeError("Pipeline did not produce its expected export")
                    check_limits()
                    # Publish only completed job artifacts; partial files stay private.
                    for artifact in staged_output.parent.iterdir():
                        if artifact != staged_output:
                            artifact.replace(output.parent / artifact.name)
                    staged_output.replace(output)
                    return output
        finally:
            try:
                if started:
                    _stop_process_tree(process)
            finally:
                receiver.close()
                sender.close()
                if started and not process.is_alive():
                    process.close()
