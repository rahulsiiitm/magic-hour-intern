"""Magic Hour Subtitle Studio — High Performance Backend Server.

Provides REST APIs for video upload, sample video listing, pipeline orchestration,
live progress streaming, and HTTP Range-capable video streaming.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import multiprocessing
import os
from pathlib import Path
import re
import sys
import signal
import subprocess
import threading
import time
import traceback
import uuid
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from math import isfinite
from datetime import datetime
from email.message import Message
from email.parser import BytesHeaderParser
from http import HTTPStatus
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import quote, unquote, urlparse

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._3_creative.style.caption_style_presets import CaptionStylePresetName
from magic_hour_subtitles._1_understanding.content_profile import ContentFormat
from magic_hour_subtitles._0_media import get_video_info
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig
from magic_hour_subtitles.pipeline import run_pipeline

logger = logging.getLogger("studio_server")

WEB_DIR = REPO_ROOT / "web"
UPLOAD_DIR = REPO_ROOT / "scratch" / "web_uploads"
OUTPUT_DIR = REPO_ROOT / "outputs" / "web_studio"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks" / "inputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# In-memory job store
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
MAX_QUEUED_JOBS = 8
DEFAULT_JOB_TIMEOUT_SECONDS = 1800.0


class StudioHTTPServer(ThreadingHTTPServer):
    """One pipeline process at a time, with a bounded waiting queue."""

    def __init__(self, *args, job_timeout_seconds=DEFAULT_JOB_TIMEOUT_SECONDS, **kwargs):
        if not isfinite(job_timeout_seconds) or job_timeout_seconds <= 0:
            raise ValueError("job_timeout_seconds must be finite and positive")
        super().__init__(*args, **kwargs)
        self.job_timeout_seconds = job_timeout_seconds
        self.jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-job")

    def server_close(self):
        super().server_close()
        with JOBS_LOCK:
            for job in JOBS.values():
                if job.get("status") in ("queued", "running", "cancelling"):
                    job["cancelled"] = True
                    job["status"] = "cancelled" if job["status"] == "queued" else "cancelling"
        self.jobs.shutdown(wait=True, cancel_futures=True)


def _media_path(path: Path) -> Path:
    """Resolve only Studio inputs/exports, including the dedicated sample assets."""
    resolved = path.resolve()
    roots = (UPLOAD_DIR, OUTPUT_DIR, BENCHMARKS_DIR, REPO_ROOT / "assets" / "inputs")
    media_type = mimetypes.guess_type(resolved.name)[0] or ""
    if (not resolved.is_relative_to(REPO_ROOT.resolve())
            or not any(resolved.is_relative_to(root.resolve()) for root in roots)
            or not media_type.startswith("video/") or not resolved.is_file()):
        raise ValueError("Choose a Studio upload or sample video inside the supported media folders")
    return resolved


def _media_url(path: Path) -> str:
    return "/media/" + quote(path.resolve().relative_to(REPO_ROOT.resolve()).as_posix())


def _job_output_path(job_id: str, input_path: Path, engine: str) -> Path:
    return OUTPUT_DIR / f"{input_path.stem}_{engine}_{job_id}.mp4"


def get_job(job_id: str) -> dict | None:
    with JOBS_LOCK:
        return JOBS.get(job_id)


def update_job(job_id: str, **kwargs) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


def append_job_log(job_id: str, message: str, tag: str | None = None) -> None:
    now = datetime.now()
    time_str = now.strftime("%H:%M:%S")

    if not tag:
        m_lower = message.lower()
        if "whisper" in m_lower or "transcrib" in m_lower:
            tag = "WHISPER"
        elif "align" in m_lower:
            tag = "ALIGN"
        elif "visual" in m_lower or "scene" in m_lower or "sampling" in m_lower:
            tag = "VISION"
        elif "plan" in m_lower or "creative" in m_lower or "ollama" in m_lower:
            tag = "PLANNER"
        elif "validat" in m_lower or "geometry" in m_lower or "safe" in m_lower:
            tag = "VALIDATE"
        elif "render" in m_lower or "frame" in m_lower:
            tag = "RENDER"
        elif "composit" in m_lower:
            tag = "COMPOSITE"
        elif "cancel" in m_lower or "abort" in m_lower:
            tag = "CANCEL"
        else:
            tag = "SYSTEM"

    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["logs"].append({
                "time": round(time.time(), 2),
                "time_str": time_str,
                "tag": tag,
                "msg": message,
            })


def build_pipeline_config(
    input_path: Path,
    output_path: Path,
    params: dict,
    *,
    device: str,
    compute_type: str,
) -> PipelineConfig:
    """Translate the studio engine choice into explicit pipeline behavior.

    Creative is the production profile-driven path. It intentionally does
    not enable the legacy free-form contextual planner; model output may
    classify content and select a pixel-verified subject accent, while layout
    and animation remain bounded and deterministic.
    """
    engine = params.get("engine", "creative")
    if engine not in ("creative", "normal"):
        raise ValueError("engine must be creative or normal")
    preset = params.get("preset", "auto")
    content_format = params.get("content_format")
    if content_format in ("auto", "", None):
        content_format = None
    chosen_preset = None if preset in ("auto", "", None) else preset
    profile_driven = engine == "creative"

    return PipelineConfig(
        input_video=input_path,
        output_video=output_path,
        style=StyleConfig(style_v3=True),
        layout=LayoutConfig(position="bottom-center-safe"),
        whisper_device=device,
        whisper_compute_type=compute_type,
        style_v3=True,
        dynamic_captions=True,
        subtitle_mode="creative" if profile_driven else "normal",
        auto_classify_content=profile_driven,
        content_format=content_format,
        creative_style=profile_driven,
        ai_creative=False,
        ai_palette=profile_driven and params.get("ai_palette", True),
        caption_accent_color=params.get("caption_accent_color") or None,
        ai_vision=profile_driven and params.get("ai_palette", True),
        caption_style_preset=chosen_preset,
        caption_diagnostics=True,
    )


def _studio_diagnostics(diag) -> dict:
    """Send UI metadata across the process boundary, not frame maps or tensors."""
    content_profile = getattr(diag, "content_style_profile", None)
    resolved_style = getattr(diag, "resolved_style", None)
    return {
        "category": content_profile.category.value if content_profile else "other",
        "content_format": content_profile.primary_format.value if content_profile else None,
        "content_format_source": getattr(diag, "content_format_source", "none"),
        "content_profile": asdict(content_profile) if content_profile else None,
        "caption_style_preset": getattr(diag, "caption_style_preset", None),
        "caption_style_preset_source": getattr(diag, "caption_style_preset_source", "none"),
        "resolved_palette": [getattr(resolved_style, "font_color", "#FFFFFF"),
                             getattr(resolved_style, "highlight_color", "#B11313")],
        "creative": getattr(diag, "creative_diagnostics", {}),
    }


def _pipeline_process(config: PipelineConfig, connection, workspace: str) -> None:
    """Spawn target: all model and render work belongs to this process."""
    if os.name != "nt":
        os.setsid()
    # The parent removes this directory even when a hard kill skips finally blocks.
    tempfile.tempdir = workspace
    send_lock = threading.Lock()

    def send(kind, payload):
        with send_lock:
            connection.send((kind, payload))

    class JobLogHandler(logging.Handler):
        def emit(self, record):
            send("log", record.getMessage())

    package = logging.getLogger("magic_hour_subtitles")
    handler = JobLogHandler()
    package.addHandler(handler)
    package.setLevel(logging.INFO)
    try:
        result = run_pipeline(
            config,
            progress_callback=lambda *progress: send("progress", progress),
            diagnostics_callback=lambda diag: send("diagnostics", _studio_diagnostics(diag)),
        )
        send("result", str(result))
    except Exception as exc:
        send("error", f"{type(exc).__name__}: {exc}")
    finally:
        package.removeHandler(handler)
        connection.close()


def _stop_pipeline_process(process) -> None:
    """Reap the worker and its encoder children before allowing the next job."""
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


def _run_pipeline_isolated(job_id, config, *, progress_callback, diagnostics_callback,
                           timeout_seconds=DEFAULT_JOB_TIMEOUT_SECONDS) -> Path:
    output = Path(config.output_video).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    workspace = tempfile.TemporaryDirectory(prefix=f".{output.stem}-job-", dir=output.parent)
    staged_output = Path(workspace.name) / "export" / output.name
    staged_output.parent.mkdir()
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_pipeline_process,
                              args=(replace(config, output_video=staged_output), sender, workspace.name))
    started = False
    deadline = time.perf_counter() + timeout_seconds
    try:
        process.start()
        started = True
        sender.close()
        while True:
            job = get_job(job_id)
            if job is None or job.get("cancelled"):
                raise InterruptedError("Job cancelled by user.")
            if time.perf_counter() >= deadline:
                raise TimeoutError(f"Pipeline exceeded {timeout_seconds:g} seconds")
            if not receiver.poll(0.1):
                if not process.is_alive():
                    raise RuntimeError(f"Pipeline exited without a result (exit code {process.exitcode})")
                continue
            try:
                kind, payload = receiver.recv()
            except EOFError as exc:
                raise RuntimeError(f"Pipeline exited without a result (exit code {process.exitcode})") from exc
            if kind == "progress":
                progress_callback(*payload)
            elif kind == "diagnostics":
                creative = payload.get("creative", {})
                if creative.get("execution_plan_path") == str(staged_output.with_suffix(".creative-plan.json")):
                    creative["execution_plan_path"] = str(output.with_suffix(".creative-plan.json"))
                diagnostics_callback(payload)
            elif kind == "log":
                append_job_log(job_id, payload)
            elif kind == "error":
                raise RuntimeError(payload)
            elif kind == "result":
                # Wait for teardown under the same timeout/cancellation checks.
                while process.is_alive():
                    if (get_job(job_id) or {}).get("cancelled"):
                        raise InterruptedError("Job cancelled by user.")
                    if time.perf_counter() >= deadline:
                        raise TimeoutError(f"Pipeline exceeded {timeout_seconds:g} seconds")
                    process.join(timeout=0.1)
                if process.exitcode:
                    raise RuntimeError(f"Pipeline failed during teardown (exit code {process.exitcode})")
                if Path(payload) != staged_output or not staged_output.is_file():
                    raise RuntimeError("Pipeline did not produce its expected export")
                if (get_job(job_id) or {}).get("cancelled"):
                    raise InterruptedError("Job cancelled by user.")
                # Publish only completed job artifacts; partial files stay private.
                for artifact in staged_output.parent.iterdir():
                    if artifact != staged_output:
                        artifact.replace(output.parent / artifact.name)
                staged_output.replace(output)
                return output
    finally:
        try:
            if started:
                _stop_pipeline_process(process)
        finally:
            receiver.close()
            sender.close()
            if started and not process.is_alive():
                process.close()
            workspace.cleanup()


def run_pipeline_worker(job_id: str, params: dict, *, timeout_seconds=DEFAULT_JOB_TIMEOUT_SECONDS) -> None:
    """Background worker executing the subtitle generation pipeline."""
    logger.info(f"Starting subtitle job: {job_id}")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None or job.get("cancelled"):
            return
        job.update(status="running", stage="Initializing pipeline...",
                   stage_detail="Initializing pipeline...", percent=5)

    stop_heartbeat = threading.Event()
    current_step_info = {"stage": "Initializing pipeline", "start": time.time()}

    def heartbeat_loop():
        last_logged_time = time.time()
        while not stop_heartbeat.wait(timeout=1.0):
            with JOBS_LOCK:
                job_data = JOBS.get(job_id)
                if not job_data or job_data.get("cancelled") or job_data.get("status") in ("completed", "failed", "cancelled"):
                    break
            
            elapsed = int(time.time() - current_step_info["start"])
            st_name = current_step_info["stage"]
            live_detail = f"{st_name} ({elapsed}s active)"
            
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]["stage_detail"] = live_detail

            now = time.time()
            if elapsed >= 3 and (now - last_logged_time >= 3.5):
                last_logged_time = now
                s_low = st_name.lower()
                if "transcrib" in s_low or "whisper" in s_low:
                    append_job_log(job_id, f"Faster-Whisper audio speech recognition processing ({elapsed}s elapsed)...", "WHISPER")
                elif "align" in s_low:
                    append_job_log(job_id, f"Wav2Vec2 phoneme-to-word timing alignment ({elapsed}s elapsed)...", "ALIGN")
                elif "plan" in s_low:
                    append_job_log(job_id, f"Compiling bounded typography and palette decisions ({elapsed}s elapsed)...", "PLANNER")
                elif "visual" in s_low or "context" in s_low or "sampling" in s_low:
                    append_job_log(job_id, f"Analyzing visual evidence and negative space ({elapsed}s elapsed)...", "VISION")
                elif "render" in s_low:
                    append_job_log(job_id, f"FFmpeg & Pillow subtitle overlay rendering ({elapsed}s elapsed)...", "RENDER")

    stage_weights = [
        (("metadata",), 5, 10),
        (("transcrib", "whisper"), 10, 28),
        (("align",), 28, 44),
        (("layout",), 44, 52),
        (("visual", "context", "scene", "sampling"), 52, 64),
        (("plan", "creative", "direction"), 64, 80),
        (("review", "validat", "geometry"), 80, 88),
        (("render", "drawing"), 88, 95),
        (("composit",), 95, 99),
    ]

    def progress_callback(stage: str, current: int, total: int):
        current_step_info["stage"] = stage
        current_step_info["start"] = time.time()

        with JOBS_LOCK:
            job_data = JOBS.get(job_id)
            if job_data and job_data.get("cancelled"):
                raise InterruptedError("Job cancelled by user.")

        msg = f"{stage} ({current}/{total})" if total > 0 else stage
        base_pct = 10
        stage_low = stage.lower()
        for keys, low, high in stage_weights:
            if any(k in stage_low for k in keys):
                if total > 0:
                    base_pct = low + int((high - low) * (current / total))
                else:
                    base_pct = low
                break

        update_job(job_id, stage=stage, stage_detail=f"{stage} (active)", percent=min(base_pct, 98))
        append_job_log(job_id, msg)

    captured_diag = {}

    def diagnostics_callback(diag):
        nonlocal captured_diag
        captured_diag = diag

    start_time = time.perf_counter()
    hb_thread = None
    try:
        input_path = _media_path(Path(params["input_video"]))
        engine = params.get("engine", "creative")
        preset = params.get("preset", "auto")
        output_path = _job_output_path(job_id, input_path, engine)
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
        except Exception:
            device, compute_type = "cpu", "int8"
        config = build_pipeline_config(
            input_path, output_path, params, device=device, compute_type=compute_type,
        )
        append_job_log(job_id, f"Input video: {input_path.name}")
        append_job_log(job_id, f"Engine: {engine} | Preset: {preset} | Profile routing: {engine == 'creative'}")
        hb_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        hb_thread.start()
        final_mp4 = _run_pipeline_isolated(
            job_id, config,
            progress_callback=progress_callback,
            diagnostics_callback=diagnostics_callback,
            timeout_seconds=timeout_seconds,
        )
        elapsed = round(time.perf_counter() - start_time, 2)
        append_job_log(job_id, f"Pipeline successfully finished in {elapsed}s", "SYSTEM")

        # Parse creative treatments and visual direction for frontend inspection
        creative_data = captured_diag.get("creative", {}).get("contextual", {})
        direction = creative_data.get("direction", {})
        validation = creative_data.get("validation", {})
        treatments = creative_data.get("treatments", [])
        diagnostics = creative_data.get("caption_diagnostics", [])
        content_profile = captured_diag.get("content_profile") or {}

        # Formulate rich caption timeline
        caption_timeline = []
        for i, t in enumerate(treatments):
            diag = diagnostics[i] if i < len(diagnostics) else {}
            lines_data = []
            for line in getattr(t, "lines", []):
                lines_data.append({
                    "primary_font": getattr(line, "primary_font_display", getattr(line, "primary_font", "")),
                    "keyword_font": getattr(line, "keyword_font_display", getattr(line, "keyword_font", "")),
                    "primary_color": getattr(line, "primary_color", "#FFFFFF"),
                    "keyword_color": getattr(line, "keyword_color", "#FFFFFF"),
                    "primary_scale": getattr(line, "primary_scale", 1.0),
                    "keyword_scale": getattr(line, "keyword_scale", 1.0),
                })
            caption_timeline.append({
                "caption_id": getattr(t, "caption_id", i),
                "role": getattr(t, "role", "SUPPORT"),
                "anchor": getattr(t, "anchor", "bottom-center-safe"),
                "animation": getattr(t, "animation", "none"),
                "lines": lines_data,
                "status": diag.get("final_status", "creative"),
                "validation_error": diag.get("validation_error", ""),
            })

        summary = creative_data.get("summary", {})
        subject_palette = captured_diag.get("creative", {}).get("subject_palette", {})

        result_payload = {
            "output_video_url": _media_url(final_mp4),
            "input_video_url": _media_url(input_path),
            "elapsed_s": elapsed,
            "engine": engine,
            "preset": preset,
            "direction": {
                "mood": direction.get("mood", content_profile.get("tone", "standard")),
                "palette_decision": subject_palette,
                "palette": captured_diag.get("resolved_palette") if subject_palette else direction.get(
                    "palette",
                    captured_diag.get("resolved_palette", ["#FFFFFF", "#B11313"]),
                ),
                "fonts": direction.get("fonts", []),
            },
            "validation": {
                "applied_count": len(validation.get("applied", [])),
                "rejected_count": len(validation.get("rejected", [])),
                "rejection_types": summary.get("validation", {}).get("by_rejection_type", {}),
            },
            "captions": caption_timeline,
            "diagnostics": captured_diag,
        }

        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job and job.get("cancelled"):
                raise InterruptedError("Job cancelled by user.")
            if job:
                job.update(status="completed", stage="Complete",
                           stage_detail="Generation complete", percent=100, result=result_payload)
    except Exception as exc:
        is_cancel = isinstance(exc, InterruptedError)
        new_status = "cancelled" if is_cancel else "failed"
        new_stage = "Cancelled by user" if is_cancel else "Failed"
        logger.info(f"Job {job_id} {new_status}: {exc}")
        append_job_log(job_id, f"Pipeline stopped: {exc}", "CANCEL" if is_cancel else "SYSTEM")
        update_job(
            job_id,
            status=new_status,
            stage=new_stage,
            stage_detail=new_stage,
            error=str(exc),
        )
    finally:
        stop_heartbeat.set()
        if hb_thread is not None and hb_thread.is_alive():
            hb_thread.join(timeout=1.0)


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler supporting REST APIs, static files, and HTTP Range streaming."""

    def log_message(self, format, *args):
        if len(args) > 1 and ("200 -" in args[1] or "206 -" in args[1]):
            return
        logger.info(f"{self.client_address[0]} - {args[0]} {args[1] if len(args) > 1 else ''}")

    def send_json(self, data: dict | list, status: int = 200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/" or path == "/index.html":
            return self.serve_file(WEB_DIR / "index.html", "text/html")
        elif path.startswith("/static/"):
            rel_path = path.removeprefix("/static/")
            file_path = WEB_DIR / rel_path
            return self.serve_file(file_path)
        elif path == "/api/active-job":
            return self.handle_active_job()
        elif path == "/api/samples":
            return self.handle_samples()
        elif path == "/api/presets":
            return self.handle_presets()
        elif path == "/api/formats":
            return self.handle_formats()
        elif path.startswith("/api/jobs/"):
            job_id = path.replace("/api/jobs/", "").strip()
            return self.handle_job_status(job_id)
        elif path.startswith("/media/"):
            return self.handle_media_stream(path.removeprefix("/media/"))
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/upload":
            return self.handle_upload()
        elif path == "/api/generate":
            return self.handle_generate()
        elif path.startswith("/api/jobs/") and path.endswith("/cancel"):
            parts = path.strip("/").split("/")
            if len(parts) >= 3:
                job_id = parts[2]
                return self.handle_cancel(job_id)
            return self.send_error(400, "Bad cancel path")
        else:
            self.send_error(404, "Not Found")

    def handle_active_job(self):
        with JOBS_LOCK:
            for j in reversed(list(JOBS.values())):
                if j.get("status") in ("running", "queued", "cancelling"):
                    clean = {k: v for k, v in j.items() if k not in ("cancel_event",)}
                    return self.send_json({"active": True, "job": clean})
            # If there is a recently completed job, return it
            for j in reversed(list(JOBS.values())):
                if j.get("status") == "completed":
                    clean = {k: v for k, v in j.items() if k not in ("cancel_event",)}
                    return self.send_json({"active": False, "recent_job": clean})
            return self.send_json({"active": False})

    def handle_cancel(self, job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                return self.send_error(404, "Job not found")
            if job.get("status") in ("completed", "failed", "cancelled"):
                return self.send_json({"success": True, "job_id": job_id, "status": job["status"]})
            job["cancelled"] = True
            status = "cancelled" if job["status"] == "queued" else "cancelling"
            job.update(status=status, stage="Cancelled by user" if status == "cancelled" else "Cancelling...",
                       stage_detail="Pipeline cancelled" if status == "cancelled" else "Stopping pipeline process...")
        append_job_log(job_id, "User requested cancellation.", tag="CANCEL")
        self.send_json({"success": True, "job_id": job_id, "status": status})

    def handle_samples(self):
        samples = []
        if BENCHMARKS_DIR.exists():
            for p in sorted(BENCHMARKS_DIR.glob("*.mp4")):
                try:
                    info = get_video_info(str(p))
                    duration_s = round(info.duration, 1)
                    res = f"{info.width}x{info.height}"
                except Exception:
                    duration_s = 0.0
                    res = "unknown"
                samples.append({
                    "id": p.name,
                    "title": p.stem.replace("_", " ").title(),
                    "filename": p.name,
                    "duration_s": duration_s,
                    "resolution": res,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "path": str(p),
                    "media_url": f"/media/benchmarks/inputs/{p.name}",
                })
        self.send_json(samples)

    def handle_presets(self):
        from magic_hour_subtitles._3_creative.style.template_registry import (
            EXPERIMENTAL_TEMPLATE_IDS, MANUAL_TEMPLATE_IDS, TEMPLATE_CATALOG)
        presets = [
            {"id": "auto", "label": "Auto",
             "description": "Independent caption design (existing creative route)"},
            *[{"id": template_id,
               "label": TEMPLATE_CATALOG[template_id].label
                        + (" (experiment)" if template_id in EXPERIMENTAL_TEMPLATE_IDS else ""),
               "description": "Renderer-backed caption template"}
              for template_id in MANUAL_TEMPLATE_IDS],
        ]
        formats = [
            {"id": "auto", "label": "Auto Detect (Multimodal)", "description": "Infer content format from transcript and visual signals"},
            {"id": ContentFormat.PODCAST_INTERVIEW.value, "label": "Podcast / Interview", "description": "Conversational speech with restrained motion"},
            {"id": ContentFormat.TALKING_HEAD.value, "label": "Talking Head", "description": "Single presenter commentary or explainer"},
            {"id": ContentFormat.EDUCATIONAL_TUTORIAL.value, "label": "Educational / Tutorial", "description": "Clarity and key-takeaway emphasis"},
            {"id": ContentFormat.PRODUCT_DEMO.value, "label": "Product Demo", "description": "Premium tech specifications and feature focus"},
            {"id": ContentFormat.STORY_VLOG.value, "label": "Story / Vlog", "description": "Emotion-aware narrative with stable typography"},
            {"id": ContentFormat.HIGH_ENERGY_ENTERTAINMENT.value, "label": "High-Energy Entertainment", "description": "Fast reveals and punchy emphasis"},
            {"id": ContentFormat.CINEMATIC_EMOTIONAL.value, "label": "Cinematic / Emotional", "description": "Minimal serif styling with intentional whitespace"},
        ]
        self.send_json({
            "presets": presets,
            "formats": formats,
        })

    def handle_formats(self):
        formats = [
            {"id": "auto", "label": "Auto Detect (Multimodal)", "description": "Infer content format from transcript and visual signals"},
            {"id": ContentFormat.PODCAST_INTERVIEW.value, "label": "Podcast / Interview", "description": "Conversational speech with restrained motion"},
            {"id": ContentFormat.TALKING_HEAD.value, "label": "Talking Head", "description": "Single presenter commentary or explainer"},
            {"id": ContentFormat.EDUCATIONAL_TUTORIAL.value, "label": "Educational / Tutorial", "description": "Clarity and key-takeaway emphasis"},
            {"id": ContentFormat.PRODUCT_DEMO.value, "label": "Product Demo", "description": "Premium tech specifications and feature focus"},
            {"id": ContentFormat.STORY_VLOG.value, "label": "Story / Vlog", "description": "Emotion-aware narrative with stable typography"},
            {"id": ContentFormat.HIGH_ENERGY_ENTERTAINMENT.value, "label": "High-Energy Entertainment", "description": "Fast reveals and punchy emphasis"},
            {"id": ContentFormat.CINEMATIC_EMOTIONAL.value, "label": "Cinematic / Emotional", "description": "Minimal serif styling with intentional whitespace"},
        ]
        self.send_json(formats)

    def handle_job_status(self, job_id: str):
        job = get_job(job_id)
        if not job:
            return self.send_error(404, "Job not found")
        self.send_json(job)

    def _content_length(self, maximum: int) -> int:
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            raise ValueError("A positive Content-Length is required")
        if length > maximum:
            raise OverflowError("Request body exceeds the size limit")
        return length

    def _receive_multipart(self, length: int, boundary: bytes, output) -> str:
        """Stream one file part; retain only a chunk and the trailing CRLF."""
        remaining = length
        delimiter = b"--" + boundary
        filename = None

        def read_line(limit=64 * 1024):
            nonlocal remaining
            line = self.rfile.readline(min(limit, remaining))
            remaining -= len(line)
            if not line:
                raise ValueError("Truncated multipart upload")
            return line

        if read_line() != delimiter + b"\r\n":
            raise ValueError("Invalid multipart opening boundary")
        while True:
            headers = bytearray()
            while True:
                line = read_line(8192)
                headers.extend(line)
                if len(headers) > 64 * 1024 or not line.endswith(b"\r\n"):
                    raise ValueError("Invalid or oversized multipart headers")
                if line == b"\r\n":
                    break
            part = BytesHeaderParser().parsebytes(bytes(headers))
            if part.get_content_disposition() != "form-data":
                raise ValueError("Invalid multipart disposition")
            part_filename = part.get_filename()
            is_file = part_filename is not None
            if is_file:
                if filename is not None:
                    raise ValueError("Upload exactly one video file")
                filename = part_filename
            held = b""
            line_start = True
            while True:
                line = read_line()
                marker = line.rstrip(b"\r\n")
                if line_start and held == b"\r\n" and marker in (delimiter, delimiter + b"--"):
                    closing = marker == delimiter + b"--"
                    break
                data = held + line
                if is_file:
                    output.write(data[:-2])
                held = data[-2:]
                line_start = line.endswith(b"\n")
            if closing:
                if filename is None:
                    raise ValueError("No video file in multipart upload")
                # Drain the optional epilogue without ever writing it to media.
                while remaining:
                    chunk = self.rfile.read(min(remaining, 64 * 1024))
                    if not chunk:
                        raise ValueError("Truncated multipart epilogue")
                    remaining -= len(chunk)
                return filename

    def handle_upload(self):
        """Publish a unique upload only after complete receipt and media validation."""
        temporary = None
        error = None
        try:
            content_length = self._content_length(250 * 1024 * 1024)
            content_type = Message()
            content_type["Content-Type"] = self.headers.get("Content-Type", "")
            with tempfile.NamedTemporaryFile(dir=UPLOAD_DIR, suffix=".upload", delete=False) as out:
                temporary = Path(out.name)
                if content_type.get_content_type() == "multipart/form-data":
                    boundary = (content_type.get_boundary() or "").encode("ascii")
                    if not 1 <= len(boundary) <= 70 or any(c < 32 or c > 126 for c in boundary):
                        raise ValueError("Invalid multipart boundary")
                    filename = self._receive_multipart(content_length, boundary, out)
                else:
                    filename = "upload.mp4"
                    remaining = content_length
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 64 * 1024))
                        if not chunk:
                            raise ValueError("Truncated video upload")
                        out.write(chunk)
                        remaining -= len(chunk)
            filename = re.sub(r"[^a-zA-Z0-9_.-]", "_", filename)[-160:]
            if not (mimetypes.guess_type(filename)[0] or "").startswith("video/"):
                raise ValueError("Upload a video file")
            info = get_video_info(str(temporary))
            if info.width <= 0 or info.height <= 0 or info.duration <= 0:
                raise ValueError("Upload does not contain a valid video")
            target_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{filename}"
            media_url = _media_url(target_path)
            temporary.replace(target_path)
        except OverflowError as exc:
            error = (413, str(exc))
        except (ValueError, OSError, RuntimeError) as exc:
            error = (400, f"Invalid video upload: {exc}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        if error is not None:
            return self.send_error(*error)
        self.send_json({
            "success": True,
            "filename": filename,
            "path": str(target_path),
            "media_url": media_url,
            "duration_s": round(info.duration, 1),
            "resolution": f"{info.width}x{info.height}",
            "size_mb": round(target_path.stat().st_size / (1024 * 1024), 2),
        })

    def handle_generate(self):
        """Handle request to launch subtitle generation."""
        try:
            length = self._content_length(64 * 1024)
            params = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(params, dict) or not isinstance(params.get("input_video"), str):
                raise ValueError("A JSON object with input_video is required")
            input_path = _media_path(Path(params["input_video"]))
            job_id = uuid.uuid4().hex[:12]
            build_pipeline_config(
                input_path, _job_output_path(job_id, input_path, params.get("engine", "creative")),
                params, device="cpu", compute_type="int8",
            )
            params["input_video"] = str(input_path)
        except OverflowError as exc:
            return self.send_error(413, str(exc))
        except (ValueError, TypeError, OSError) as exc:
            return self.send_error(400, str(exc))
        with JOBS_LOCK:
            if sum(j.get("status") == "queued" for j in JOBS.values()) >= MAX_QUEUED_JOBS:
                return self.send_error(503, "Studio queue is full; try again after a job finishes")
            JOBS[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "stage": "Queued",
                "percent": 0,
                "logs": [],
                "params": params,
                "created_at": time.time(),
            }

            try:
                self.server.jobs.submit(run_pipeline_worker, job_id, params,
                                        timeout_seconds=self.server.job_timeout_seconds)
            except RuntimeError:
                del JOBS[job_id]
                return self.send_error(503, "Studio is shutting down")

        self.send_json({
            "job_id": job_id,
            "status": "queued",
        })

    def serve_file(self, file_path: Path, content_type: str | None = None):
        """Serve a static file."""
        try:
            file_path = file_path.resolve()
            if not file_path.is_relative_to(WEB_DIR.resolve()):
                return self.send_error(404, "Static file not found")
        except (ValueError, OSError):
            return self.send_error(404, "Static file not found")
        if not file_path.is_file():
            return self.send_error(404, f"File not found: {file_path.name}")

        if not content_type:
            content_type, _ = mimetypes.guess_type(str(file_path))
            content_type = content_type or "application/octet-stream"

        try:
            stat = file_path.stat()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(stat.st_size))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with open(file_path, "rb") as f:
                while chunk := f.read(64 * 1024):
                    self.wfile.write(chunk)
        except (ConnectionResetError, BrokenPipeError):
            pass
        except Exception as e:
            logger.warning(f"Error serving {file_path}: {e}")

    def handle_media_stream(self, rel_path: str):
        """Stream video files supporting HTTP 206 Partial Content byte ranges."""
        try:
            file_path = _media_path(REPO_ROOT / rel_path)
        except (ValueError, OSError):
            return self.send_error(404, "Media file not found")

        file_size = file_path.stat().st_size
        range_header = self.headers.get("Range")

        content_type, _ = mimetypes.guess_type(str(file_path))
        content_type = content_type or "video/mp4"

        if not range_header:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with open(file_path, "rb") as f:
                while chunk := f.read(64 * 1024):
                    self.wfile.write(chunk)
            return

        try:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or not any(match.groups()) or file_size == 0:
                raise ValueError("Invalid byte range")
            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last) if last else file_size - 1, file_size - 1)
            else:
                suffix = int(last)
                if suffix <= 0:
                    raise ValueError("Invalid suffix range")
                start, end = max(0, file_size - suffix), file_size - 1
            if start >= file_size or end < start:
                raise ValueError("Unsatisfiable byte range")
        except ValueError:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        length = end - start + 1

        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

        try:
            with open(file_path, "rb") as f:
                f.seek(start)
                bytes_left = length
                buffer_size = 64 * 1024
                while bytes_left > 0:
                    read_len = min(bytes_left, buffer_size)
                    chunk = f.read(read_len)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    bytes_left -= len(chunk)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, OSError):
            pass


def run_studio_server(host: str = "127.0.0.1", port: int = 8080,
                      *, job_timeout_seconds=DEFAULT_JOB_TIMEOUT_SECONDS):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    server = StudioHTTPServer((host, port), StudioRequestHandler,
                              job_timeout_seconds=job_timeout_seconds)
    print(f"\n=======================================================")
    print(f"  Magic Hour Subtitle Studio — Active")
    print(f"  URL: http://{host}:{port}")
    print(f"=======================================================\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
    run_studio_server(host, port)
