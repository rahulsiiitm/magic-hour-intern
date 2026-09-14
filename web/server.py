"""Magic Hour Subtitle Studio — High Performance Backend Server.

Provides REST APIs for video upload, sample video listing, pipeline orchestration,
live progress streaming, and HTTP Range-capable video streaming.
"""

from __future__ import annotations

import cgi
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime
from http import HTTPStatus
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, unquote, urlparse

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles.caption_style_presets import CaptionStylePresetName
from magic_hour_subtitles.content_profile import ContentFormat
from magic_hour_subtitles.ffmpeg import get_video_info
from magic_hour_subtitles.models import LayoutConfig, PipelineConfig, StyleConfig
from magic_hour_subtitles.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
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


def check_ollama_status() -> dict:
    """Check if Ollama local server is active and which models are present."""
    import urllib.request
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            return {
                "available": True,
                "models": models,
                "has_llama": any("llama3.2" in m for m in models),
                "has_moondream": any("moondream" in m for m in models),
            }
    except Exception:
        return {
            "available": False,
            "models": [],
            "has_llama": False,
            "has_moondream": False,
        }


def build_pipeline_config(
    input_path: Path,
    output_path: Path,
    params: dict,
    *,
    device: str,
    compute_type: str,
) -> PipelineConfig:
    """Translate the studio engine choice into explicit pipeline behavior.

    Creative V2 is the production profile-driven path. It intentionally does
    not enable the legacy free-form contextual planner; model output may
    classify content, while renderer choices remain bounded and deterministic.
    """
    engine = params.get("engine", "creative_v2")
    preset = params.get("preset", "auto")
    content_format = params.get("content_format")
    if content_format in ("auto", "", None):
        content_format = None
    chosen_preset = None if preset in ("auto", "", None) else preset
    profile_driven = engine == "creative_v2"

    return PipelineConfig(
        input_video=input_path,
        output_video=output_path,
        style=StyleConfig(style_v3=True),
        layout=LayoutConfig(position="bottom-center-safe"),
        whisper_device=device,
        whisper_compute_type=compute_type,
        style_v3=True,
        dynamic_captions=True,
        auto_classify_content=profile_driven,
        content_format=content_format,
        creative_style=profile_driven,
        ai_creative=False,
        ai_vision=False,
        caption_style_preset=chosen_preset,
        caption_diagnostics=True,
    )


def run_pipeline_worker(job_id: str, params: dict) -> None:
    """Background worker executing the subtitle generation pipeline."""
    logger.info(f"Starting subtitle job: {job_id}")
    input_path = Path(params["input_video"])
    engine = params.get("engine", "creative_v2")
    preset = params.get("preset", "auto")
    text_model = params.get("text_model", "llama3.2")
    vision_model = params.get("vision_model", "moondream")

    timestamp = int(time.time())
    output_filename = f"{input_path.stem}_{engine}_{timestamp}.mp4"
    output_path = OUTPUT_DIR / output_filename

    update_job(job_id, status="running", stage="Initializing pipeline...", stage_detail="Initializing pipeline...", percent=5)
    append_job_log(job_id, f"Input video: {input_path.name}")
    append_job_log(job_id, f"Engine: {engine} | Preset: {preset} | Models: {text_model} / {vision_model}")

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
                    append_job_log(job_id, f"Ollama local model ({text_model}) planning typography & palette ({elapsed}s elapsed)...", "PLANNER")
                elif "visual" in s_low or "context" in s_low or "sampling" in s_low:
                    append_job_log(job_id, f"Vision model ({vision_model}) analyzing negative space ({elapsed}s elapsed)...", "VISION")
                elif "render" in s_low:
                    append_job_log(job_id, f"FFmpeg & Pillow subtitle overlay rendering ({elapsed}s elapsed)...", "RENDER")

    hb_thread = threading.Thread(target=heartbeat_loop, daemon=True)
    hb_thread.start()

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if torch.cuda.is_available() else "int8"
    except Exception:
        device = "cpu"
        compute_type = "int8"

    config = build_pipeline_config(
        input_path,
        output_path,
        params,
        device=device,
        compute_type=compute_type,
    )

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
                raise RuntimeError("Job cancelled by user.")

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
        try:
            content_profile = getattr(diag, "content_style_profile", None)
            resolved_style = getattr(diag, "resolved_style", None)
            captured_diag = {
                "category": (
                    content_profile.category.value if content_profile else "other"
                ),
                "content_format": (
                    content_profile.primary_format.value if content_profile else None
                ),
                "content_format_source": getattr(diag, "content_format_source", "none"),
                "content_profile": asdict(content_profile) if content_profile else None,
                "caption_style_preset": getattr(diag, "caption_style_preset", None),
                "caption_style_preset_source": getattr(
                    diag, "caption_style_preset_source", "none"
                ),
                "resolved_palette": [
                    getattr(resolved_style, "font_color", "#FFFFFF"),
                    getattr(resolved_style, "highlight_color", "#B11313"),
                ],
                "creative": getattr(diag, "creative_diagnostics", {}),
            }
        except Exception as e:
            logger.warning(f"Error reading diagnostics: {e}")

    start_time = time.perf_counter()
    try:
        final_mp4 = run_pipeline(
            config,
            progress_callback=progress_callback,
            diagnostics_callback=diagnostics_callback,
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
                "status": diag.get("final_status", "creative_v2"),
                "validation_error": diag.get("validation_error", ""),
            })

        summary = creative_data.get("summary", {})

        result_payload = {
            "output_video_url": f"/media/outputs/web_studio/{final_mp4.name}",
            "input_video_url": f"/media/{input_path.relative_to(REPO_ROOT).as_posix()}",
            "elapsed_s": elapsed,
            "engine": engine,
            "preset": preset,
            "direction": {
                "mood": direction.get("mood", content_profile.get("tone", "standard")),
                "palette": direction.get(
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

        update_job(
            job_id,
            status="completed",
            stage="Complete",
            stage_detail="Generation complete",
            percent=100,
            result=result_payload,
        )
    except Exception as exc:
        is_cancel = "cancelled" in str(exc).lower()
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
        path = parsed.path

        if path == "/" or path == "/index.html":
            return self.serve_file(WEB_DIR / "index.html", "text/html")
        elif path.startswith("/static/"):
            rel_path = path.replace("/static/", "")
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
            return self.handle_media_stream(path.replace("/media/", ""))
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
                if j.get("status") in ("running", "queued"):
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
            job["cancelled"] = True
            job["status"] = "cancelled"
            job["stage"] = "Cancelled by user"
            job["stage_detail"] = "Pipeline cancelled"
        append_job_log(job_id, "User requested cancellation. Aborting pipeline...", tag="CANCEL")
        self.send_json({"success": True, "job_id": job_id, "status": "cancelled"})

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
        presets = [
            {"id": "auto", "label": "Auto Profile (Transcript + Visual)", "description": "Classify the content, then select a bounded production template"},
            {"id": CaptionStylePresetName.CLEAN_EDITORIAL.value, "label": "Clean Editorial", "description": "High readability, elegant display serifs"},
            {"id": CaptionStylePresetName.TECH_PREMIUM.value, "label": "Tech Premium", "description": "Modern technical sans with vibrant accents"},
            {"id": CaptionStylePresetName.SOCIAL_PUNCH.value, "label": "Social Punch", "description": "High impact, energetic word reveals"},
            {"id": CaptionStylePresetName.CINEMATIC_MINIMAL.value, "label": "Cinematic Minimal", "description": "Subtle italic accents and soft reveal"},
            {"id": CaptionStylePresetName.EDUCATIONAL_FOCUS.value, "label": "Educational Focus", "description": "Clear structure and emphasized takeaways"},
            {"id": CaptionStylePresetName.PODCAST_SHORT_CLEAN.value, "label": "Podcast Short Clean", "description": "Restrained conversational subtitles"},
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
        ollama = check_ollama_status()
        self.send_json({
            "presets": presets,
            "formats": formats,
            "ollama": ollama,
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

    def handle_upload(self):
        """Handle video file upload via multipart/form-data or raw stream."""
        content_type = self.headers.get("Content-Type", "")
        content_length = int(self.headers.get("Content-Length", 0))

        if content_length > 250 * 1024 * 1024:
            return self.send_error(413, "Video file too large (max 250MB)")

        if "multipart/form-data" in content_type:
            boundary = content_type.split("boundary=")[-1].strip().encode("utf-8")
            remain_bytes = content_length
            line = self.rfile.readline()
            remain_bytes -= len(line)
            if boundary not in line:
                return self.send_error(400, "Content NOT begin with boundary")

            line = self.rfile.readline()
            remain_bytes -= len(line)
            fn_match = re.search(r'filename="([^"]+)"', line.decode("utf-8", errors="ignore"))
            filename = fn_match.group(1) if fn_match else f"upload_{uuid.uuid4().hex[:8]}.mp4"
            filename = re.sub(r'[^a-zA-Z0-9_.-]', '_', filename)

            # Skip header lines until empty line
            while line and line.strip():
                line = self.rfile.readline()
                remain_bytes -= len(line)

            target_path = UPLOAD_DIR / filename
            with open(target_path, "wb") as out:
                # Read payload until next boundary
                buffer_size = 64 * 1024
                while remain_bytes > 0:
                    read_len = min(remain_bytes, buffer_size)
                    chunk = self.rfile.read(read_len)
                    if not chunk:
                        break
                    remain_bytes -= len(chunk)
                    out.write(chunk)
        else:
            filename = f"upload_{uuid.uuid4().hex[:8]}.mp4"
            target_path = UPLOAD_DIR / filename
            with open(target_path, "wb") as out:
                data = self.rfile.read(content_length)
                out.write(data)

        try:
            info = get_video_info(str(target_path))
            duration_s = round(info.duration, 1)
            res = f"{info.width}x{info.height}"
        except Exception:
            duration_s = 0.0
            res = "unknown"

        rel_media = target_path.relative_to(REPO_ROOT).as_posix()
        self.send_json({
            "success": True,
            "filename": filename,
            "path": str(target_path),
            "media_url": f"/media/{rel_media}",
            "duration_s": duration_s,
            "resolution": res,
            "size_mb": round(target_path.stat().st_size / (1024 * 1024), 2),
        })

    def handle_generate(self):
        """Handle request to launch subtitle generation."""
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8")
        try:
            params = json.loads(body)
        except Exception:
            return self.send_error(400, "Invalid JSON payload")

        input_video = params.get("input_video")
        if not input_video or not Path(input_video).exists():
            return self.send_error(400, "Invalid or missing input_video path")

        job_id = uuid.uuid4().hex[:12]
        with JOBS_LOCK:
            JOBS[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "stage": "Queued",
                "percent": 0,
                "logs": [],
                "params": params,
                "created_at": time.time(),
            }

        worker_thread = threading.Thread(
            target=run_pipeline_worker,
            args=(job_id, params),
            daemon=True,
        )
        worker_thread.start()

        self.send_json({
            "job_id": job_id,
            "status": "queued",
        })

    def serve_file(self, file_path: Path, content_type: str | None = None):
        """Serve a static file."""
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
        file_path = (REPO_ROOT / rel_path).resolve()
        if not str(file_path).startswith(str(REPO_ROOT)) or not file_path.is_file():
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

        range_match = re.match(r"bytes=(\d+)-(\d*)", range_header)
        if not range_match:
            self.send_error(416, "Requested Range Not Satisfiable")
            return

        start = int(range_match.group(1))
        end = int(range_match.group(2)) if range_match.group(2) else file_size - 1
        end = min(end, file_size - 1)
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


def run_studio_server(host: str = "127.0.0.1", port: int = 8080):
    server = ThreadingHTTPServer((host, port), StudioRequestHandler)
    print(f"\n=======================================================")
    print(f"  Magic Hour Subtitle Studio — Active")
    print(f"  URL: http://{host}:{port}")
    print(f"=======================================================\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        server.server_close()


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
    run_studio_server(host, port)
