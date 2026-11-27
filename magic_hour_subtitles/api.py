"""JSON integration boundary: one versioned request in, one result out.

A backend in any language uses three calls, all plain JSON:

- ``template_catalog()`` (``template-catalog.v1``): every offered template, its
  looks, the user controls it honours, whether this worker can run it, and the
  fonts users may pick. A website builds its picker from it.
- ``render(request)`` (``render-request.v1`` in, ``render-result.v1`` out): one
  captioned video, run in an isolated process with a hard timeout. Problems
  are reported in the result with a stable ``error.code``, never raised.
- ``request_schema()`` / ``result_schema()``: JSON Schema for both, generated
  from the same field table the validator uses.

From the command line: ``python -m magic_hour_subtitles.api catalog``,
``... schema`` and ``... render REQUEST.json [--result RESULT.json]``; for
worker setup, ``... check`` and ``... provision`` (``provisioning``).

``build_style_and_layout`` is the one place the command line and this API turn
a video and optional manual settings into the run's style and layout, so the
same template renders the same way through either.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import __version__

REQUEST_SCHEMA = "render-request.v1"
RESULT_SCHEMA = "render-result.v1"
CATALOG_SCHEMA = "template-catalog.v1"
# Default job limit: a guard against a hung job, not a time estimate. Every job
# gets at least two hours; longer or larger videos get more, at about twice the
# slowest render measured on a 4 GB RTX 3050 (a 60 s 2160x3840 clip took 57x its
# length; see docs/INTEGRATION.md).
MIN_TIMEOUT_SECONDS = 7200.
TIMEOUT_PER_VIDEO_SECOND = 30.  # at 1080p30; scales up with pixels per second

# Stable error codes; each result's message says how to fix it.
ERROR_CODES = {
    "INVALID_REQUEST": "The request does not match render-request.v1.",
    "UNKNOWN_TEMPLATE": "The template id is not in the catalog.",
    "UNKNOWN_LOOK": "The look is not one of the template's looks.",
    "INVALID_OVERRIDE": "An override names an unknown font, a malformed colour, or a control the template does not allow.",
    "TEMPLATE_UNAVAILABLE": "This worker lacks a font the template needs (licence pending in packaged builds).",
    "MODEL_MISSING": "This worker lacks local model weights the template needs.",
    "INPUT_NOT_FOUND": "The input video does not exist.",
    "INPUT_UNREADABLE": "The input video could not be read as video.",
    "INPUT_TOO_LONG": "The input video is longer than the request's max_video_seconds.",
    "TIMEOUT": "The render exceeded timeout_seconds.",
    "CANCELLED": "The caller cancelled the render.",
    "RENDER_FAILED": "The render failed; the message carries the engine's error.",
}

_COLOR = r"^#[0-9A-Fa-f]{6}$"

# name: (JSON types, required, default, extra JSON Schema keywords, description)
_REQUEST_FIELDS: dict[str, tuple[tuple[str, ...], bool, Any, dict, str]] = {
    "schema": (("string",), True, None, {"const": REQUEST_SCHEMA}, "Request format version."),
    "input_video": (("string",), True, None, {"minLength": 1}, "Path of the video to caption, on this worker."),
    "output_video": (("string",), True, None, {"minLength": 1}, "Path to write the captioned MP4."),
    "template": (("string",), True, None, {"minLength": 1}, "Template id from the catalog."),
    "look": (("string", "null"), False, None, {}, "One of the template's looks; null for its default."),
    "overrides": (("object", "null"), False, None, {}, "User controls: font, highlight_font, text_color, "
                  "highlight_color, border_color (see the catalog for what each template allows)."),
    "platform": (("string", "null"), False, None, {"enum": ["tiktok", "reels", "shorts", None]},
                 "Vertical-feed safe area; null keeps captions inside all of them."),
    "language": (("string",), False, "auto", {"minLength": 2}, "Spoken language (ISO code) or auto."),
    "words_file": (("string", "null"), False, None, {},
                   "timed-words.v1 file from another speech model; replaces transcription."),
    "export_srt": (("boolean",), False, True, {}, "Also write an .srt beside the video."),
    "device": (("string",), False, "cuda", {"enum": ["cuda", "cpu"]},
               "Speech model device; cuda falls back to cpu when unavailable."),
    "timeout_seconds": (("number", "null"), False, None, {"exclusiveMinimum": 0},
                        "Hard limit for the whole job; null sizes it from the video's length, "
                        "resolution and frame rate."),
    "max_video_seconds": (("number", "null"), False, None, {"exclusiveMinimum": 0},
                          "Refuse a longer video before any model work; null for no limit."),
}
_OVERRIDE_FIELDS = ("font", "highlight_font", "text_color", "highlight_color", "border_color")
_PY_TYPES = {"string": str, "boolean": bool, "object": dict, "null": type(None)}


class ApiError(Exception):
    """A request problem with a stable ``code`` from ERROR_CODES."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RenderRequest:
    input_video: Path
    output_video: Path
    template: str
    look: str | None
    overrides: Any  # CaptionOverrides | None
    platform: str | None
    language: str
    words_file: Path | None
    export_srt: bool
    device: str
    timeout_seconds: float | None
    max_video_seconds: float | None = None


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

def request_schema() -> dict:
    """JSON Schema for render-request.v1, from the validator's own field table."""
    properties = {}
    for name, (types, _required, default, extra, description) in _REQUEST_FIELDS.items():
        prop = {"type": list(types) if len(types) > 1 else types[0], "description": description, **extra}
        if default is not None:
            prop["default"] = default
        if name == "overrides":
            prop["properties"] = {
                "font": {"type": ["string", "null"], "description": "Font id from the catalog's fonts."},
                "highlight_font": {"type": ["string", "null"], "description": "Font id for highlighted words."},
                "text_color": {"type": ["string", "null"], "pattern": _COLOR},
                "highlight_color": {"type": ["string", "null"], "pattern": _COLOR},
                "border_color": {"type": ["string", "null"], "pattern": _COLOR},
            }
            prop["additionalProperties"] = False
        properties[name] = prop
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": REQUEST_SCHEMA,
            "title": "Caption render request", "type": "object", "properties": properties,
            "required": [n for n, f in _REQUEST_FIELDS.items() if f[1]], "additionalProperties": False}


def result_schema() -> dict:
    """JSON Schema for render-result.v1."""
    path = {"type": ["string", "null"]}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "$id": RESULT_SCHEMA,
        "title": "Caption render result", "type": "object", "additionalProperties": False,
        "required": ["schema", "status", "engine_version", "error"],
        "properties": {
            "schema": {"const": RESULT_SCHEMA},
            "status": {"enum": ["ok", "failed", "cancelled", "timed_out"]},
            "engine_version": {"type": "string"},
            "output_video": path, "srt": path, "plan": path,
            "template": {"type": ["string", "null"]}, "look": {"type": ["string", "null"]},
            "overrides": {"type": ["object", "null"]},
            "video_seconds": {"type": ["number", "null"]},
            "elapsed_seconds": {"type": "number", "description": "Wall time of the whole call."},
            "words": {"type": ["integer", "null"], "description": "Spoken words in the captions."},
            "speech_without_words": {"type": "array", "items": {"type": "array", "items": {"type": "number"}},
                                     "description": "(start, end) seconds of detected speech no caption covers."},
            "quality": {"type": ["object", "null"], "description":
                        "Final check of the sealed captions: passed, outside_frame (state start times "
                        "whose text leaves the frame), unshown_words ([word start, word] never drawn), "
                        "undrawable_words ([state start, word, missing characters] the font has no glyph for).",
                        "properties": {"passed": {"type": "boolean"},
                                       "outside_frame": {"type": "array", "items": {"type": "number"}},
                                       "unshown_words": {"type": "array", "items": {"type": "array"}},
                                       "undrawable_words": {"type": "array", "items": {"type": "array"}}}},
            "reused": {"type": "array", "items": {"enum": ["speech", "analysis"]},
                       "description": "Cached work this render reused instead of recomputing."},
            "warnings": {"type": "array", "items": {"type": "string"}},
            "error": {"type": ["object", "null"], "properties": {
                "code": {"enum": list(ERROR_CODES)}, "message": {"type": "string"}}},
        },
    }


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

def template_catalog() -> dict:
    """template-catalog.v1: what a website can offer on this worker."""
    from ._1_understanding.person_matte import missing_matte_weights
    from .provisioning import needs_person_matte
    from ._3_creative.style.caption_overrides import ALL_CONTROLS, OVERRIDE_FONTS, supported_overrides
    from ._3_creative.style.template_registry import (
        DRAFT_TEMPLATE_IDS, FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG, _require_template_fonts)
    templates = []
    for template_id in (*FINAL_TEMPLATE_IDS, *DRAFT_TEMPLATE_IDS):
        spec = TEMPLATE_CATALOG[template_id]
        unavailable = None
        try:
            _require_template_fonts(spec)
        except FileNotFoundError as exc:
            unavailable = {"code": "TEMPLATE_UNAVAILABLE", "message": str(exc)}
        if unavailable is None and needs_person_matte(spec):
            missing = missing_matte_weights(spec.background_card.matte_backend)
            if missing:
                unavailable = {"code": "MODEL_MISSING", "message": f"Missing person-matte weights: {', '.join(missing)}"}
        looks = [name for name, _look in spec.variants]
        allowed = supported_overrides(spec)
        templates.append({
            "id": template_id, "label": spec.label or template_id,
            "status": "final" if template_id in FINAL_TEMPLATE_IDS else "draft",
            "revision": spec.version, "looks": looks, "default_look": looks[0] if looks else None,
            "controls": [control for control in ALL_CONTROLS if control in allowed],
            "needs_person_matte": needs_person_matte(spec),
            "available": unavailable is None, "unavailable": unavailable,
        })
    return {"schema": CATALOG_SCHEMA, "engine_version": __version__, "templates": templates,
            "fonts": [{"id": font_id, "label": label} for font_id, (label, _key) in OVERRIDE_FONTS.items()],
            "platforms": ["tiktok", "reels", "shorts"]}


# ---------------------------------------------------------------------------
# Request validation and configuration
# ---------------------------------------------------------------------------

def parse_request(data: Any) -> RenderRequest:
    """A validated request, or ApiError naming the first problem."""
    from .core.models import CaptionOverrides
    from ._3_creative.style.caption_overrides import check_overrides
    from ._3_creative.style.template_registry import TEMPLATE_CATALOG, check_template_variant
    if not isinstance(data, dict):
        raise ApiError("INVALID_REQUEST", "The request must be a JSON object.")
    unknown = sorted(set(data) - set(_REQUEST_FIELDS))
    if unknown:
        raise ApiError("INVALID_REQUEST", f"Unknown request fields: {', '.join(unknown)}.")
    values = {}
    for name, (types, required, default, extra, _description) in _REQUEST_FIELDS.items():
        if name not in data:
            if required:
                raise ApiError("INVALID_REQUEST", f"Missing required field {name!r}.")
            values[name] = default
            continue
        value = data[name]
        ok = any(isinstance(value, _PY_TYPES[t]) and not (t != "boolean" and isinstance(value, bool))
                 for t in types if t != "number") or (
            "number" in types and isinstance(value, (int, float)) and not isinstance(value, bool))
        if not ok:
            raise ApiError("INVALID_REQUEST", f"Field {name!r} must be {' or '.join(types)}.")
        if "const" in extra and value != extra["const"]:
            raise ApiError("INVALID_REQUEST", f"Field {name!r} must be {extra['const']!r}.")
        if "enum" in extra and value not in extra["enum"]:
            raise ApiError("INVALID_REQUEST",
                           f"Field {name!r} must be one of {', '.join(str(e) for e in extra['enum'] if e)}.")
        if isinstance(value, str) and len(value) < extra.get("minLength", 0):
            raise ApiError("INVALID_REQUEST", f"Field {name!r} is too short.")
        if name in ("timeout_seconds", "max_video_seconds") and value is not None and not (
                math.isfinite(value) and value > 0):
            raise ApiError("INVALID_REQUEST", f"Field {name!r} must be a finite positive number.")
        values[name] = value

    spec = TEMPLATE_CATALOG.get(values["template"])
    if spec is None:
        raise ApiError("UNKNOWN_TEMPLATE", f"Unknown template {values['template']!r}; see the catalog for ids.")
    try:
        check_template_variant(spec, values["look"])
    except ValueError as exc:
        raise ApiError("UNKNOWN_LOOK", str(exc)) from exc
    overrides = None
    if values["overrides"]:
        unknown = sorted(set(values["overrides"]) - set(_OVERRIDE_FIELDS))
        if unknown:
            raise ApiError("INVALID_OVERRIDE", f"Unknown override fields: {', '.join(unknown)}.")
        try:
            overrides = CaptionOverrides(**values["overrides"])
            check_overrides(spec, overrides)
        except (TypeError, ValueError) as exc:
            raise ApiError("INVALID_OVERRIDE", str(exc)) from exc
    input_video, output_video = Path(values["input_video"]), Path(values["output_video"])
    if not input_video.is_file():
        raise ApiError("INPUT_NOT_FOUND", f"Input video not found: {input_video}")
    if input_video.resolve() == output_video.resolve():
        raise ApiError("INVALID_REQUEST", "input_video and output_video must be different files.")
    words_file = Path(values["words_file"]) if values["words_file"] else None
    if words_file is not None and not words_file.is_file():
        raise ApiError("INVALID_REQUEST", f"words_file not found: {words_file}")
    return RenderRequest(input_video, output_video, values["template"], values["look"], overrides,
                         values["platform"], values["language"], words_file, values["export_srt"],
                         values["device"], values["timeout_seconds"], values["max_video_seconds"])


def default_timeout_seconds(video_info) -> float:
    """The job limit used when a request does not set timeout_seconds."""
    load = video_info.width * video_info.height * video_info.fps / (1920 * 1080 * 30)
    return max(MIN_TIMEOUT_SECONDS, TIMEOUT_PER_VIDEO_SECOND * video_info.duration * max(1., load))


def build_style_and_layout(video_info, *, platform: str | None = None, font_path: str | None = None,
                           font_size: int | None = None, font_color: str | None = None,
                           highlight_color: str | None = None, outline_color: str | None = None,
                           outline_width: int | None = None, shadow_color: str | None = None,
                           shadow_offset: int | None = None, uppercase: bool = False,
                           highlight_size: int | None = None, no_highlight: bool = False,
                           mode: str | None = None, words_per_line: int | None = None,
                           max_lines: int | None = None, words_per_chunk: int | None = None,
                           position: str | None = None, margin_x: int | None = None,
                           margin_y: int | None = None):
    """(style, layout) for a video: platform preset defaults, then any manual settings.

    Shared by the command line and ``render`` so both build identical runs.
    Raises ValueError for margins that leave no subtitle area."""
    from ._3_creative.style.platform_presets import resolve_preset
    from ._4_layout.layout import resolve_visual_config
    from .core.contracts import CaptionStyleMode
    from .core.models import LayoutConfig, StyleConfig
    defaults = resolve_preset(platform, video_info.width, video_info.height) if platform else {}

    def value(explicit, key, fallback):
        return explicit if explicit is not None else defaults.get(key, fallback)

    resolved_font_size = max(1, value(font_size, "font_size", int(video_info.height * 0.05)))
    if font_size is None and not platform:
        resolved_font_size = 0  # Resolve typography responsively from video dimensions.
    style = StyleConfig(
        font_path=font_path or default_font_path(), font_size=resolved_font_size,
        font_color=value(font_color, "font_color", "#FFFFFF"),
        highlight_color=value(highlight_color, "highlight_color", "#FFD700"),
        outline_color=value(outline_color, "outline_color", "#000000"),
        outline_width=value(outline_width, "outline_width", 5),
        shadow_color=value(shadow_color, "shadow_color", "#000000"),
        shadow_offset=value(shadow_offset, "shadow_offset", 2),
        uppercase=uppercase, highlight_size=highlight_size if highlight_size is not None else 0,
        caption_style_mode=CaptionStyleMode.DYNAMIC)
    if no_highlight:
        style.highlight_color = style.font_color
    resolved_margin_x = value(margin_x, "margin_x", int(video_info.width * 0.10))
    if resolved_margin_x * 2 >= video_info.width:
        raise ValueError("--margin-x must leave a positive-width subtitle area.")
    resolved_margin_y = value(margin_y, "margin_y", int(video_info.height * 0.05))
    if resolved_margin_y >= video_info.height:
        raise ValueError("--margin-y must be less than the video height.")
    layout = LayoutConfig(
        mode=value(mode, "mode", "karaoke"), words_per_line=words_per_line,
        max_lines=value(max_lines, "max_lines", 3), words_per_chunk=value(words_per_chunk, "words_per_chunk", 3),
        position=value(position, "position", "bottom-center-safe"),
        margin_x=resolved_margin_x, margin_y=resolved_margin_y)
    return resolve_visual_config(video_info, style, layout)


def default_font_path() -> str:
    """The bundled default body face; FileNotFoundError when the checkout lacks it."""
    from ._3_creative.typography.typography import FONTS_DIR
    default = FONTS_DIR / "Inter" / "static" / "Inter_24pt-Medium.ttf"
    if default.is_file():
        return str(default)
    matches = list(FONTS_DIR.glob("**/SpaceGrotesk-Bold.ttf")) or list(FONTS_DIR.glob("**/Montserrat-Bold.ttf"))
    if matches:
        return str(matches[0])
    raise FileNotFoundError(f"Bundled font not found at {default}.")


def pipeline_config(request: RenderRequest, video_info):
    """The PipelineConfig the command line builds for the same template run."""
    from .core.models import PipelineConfig, VisionConfig
    style, layout = build_style_and_layout(video_info, platform=request.platform)
    return PipelineConfig(
        input_video=request.input_video, output_video=request.output_video, style=style, layout=layout,
        vision=VisionConfig(), language=request.language, timed_words_path=request.words_file,
        export_srt=request.export_srt, dynamic_captions=True, creative_style=True, profile_content=True,
        caption_style_preset=request.template, template_variant=request.look,
        caption_overrides=request.overrides, platform=request.platform,
        whisper_device=request.device, whisper_compute_type="float16" if request.device == "cuda" else "int8")


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def _summary(diagnostics) -> dict:
    """Reduce PipelineDiagnostics in the job process to what the result reports."""
    provenance = diagnostics.speech_plan.provenance if diagnostics.speech_plan is not None else None
    return {
        "words": len(diagnostics.words),
        "speech_without_words": [list(span) for span in (provenance.speech_without_words if provenance else ())],
        "requested_device": provenance.requested_device if provenance else None,
        # The main decode's device: recovery windows always re-decode on the CPU,
        # which is part of a normal run and not a fallback.
        "effective_device": (provenance.primary_device or provenance.effective_device) if provenance else None,
        "quality": None if diagnostics.final_checks is None else {
            "passed": not any(diagnostics.final_checks.values()),
            "outside_frame": diagnostics.final_checks["outside_frame"],
            "unshown_words": [list(item) for item in diagnostics.final_checks["unshown_words"]],
            "undrawable_words": [list(item) for item in diagnostics.final_checks["undrawable_words"]]},
        "reused": [name for name, hit in (("speech", diagnostics.speech_cache_hit),
                                          ("analysis", (diagnostics.analysis_cache or {}).get("hit") is True)) if hit],
    }


def _result(status: str, started: float, *, request: RenderRequest | None = None, error=None, **fields) -> dict:
    result = {"schema": RESULT_SCHEMA, "status": status, "engine_version": __version__,
              "output_video": None, "srt": None, "plan": None,
              "template": request.template if request else None, "look": request.look if request else None,
              "overrides": ({k: getattr(request.overrides, k) for k in request.overrides.requested()}
                            if request and request.overrides else None),
              "video_seconds": None, "elapsed_seconds": round(time.perf_counter() - started, 3),
              "words": None, "speech_without_words": [], "quality": None, "reused": [], "warnings": [],
              "error": error}
    result.update(fields)
    return result


def render(data: Any, *, progress: Callable[[str, int, int], None] | None = None,
           should_cancel: Callable[[], bool] | None = None) -> dict:
    """Run one render-request.v1 and return its render-result.v1; never raises for job problems."""
    from ._0_media.ffmpeg import get_video_info
    from ._1_understanding.person_matte import missing_matte_weights
    from ._3_creative.style.template_registry import resolve_production_template
    from .isolated import PipelineCancelled, PipelineFailed, run_pipeline_isolated
    from .provisioning import needs_person_matte
    started = time.perf_counter()
    try:
        request = parse_request(data)
    except ApiError as exc:
        return _result("failed", started, error={"code": exc.code, "message": str(exc)})

    def failed(code, message, status="failed"):
        return _result(status, started, request=request, error={"code": code, "message": message})

    try:
        selection = resolve_production_template(explicit_template=request.template, variant=request.look,
                                                overrides=request.overrides)
    except FileNotFoundError as exc:
        return failed("TEMPLATE_UNAVAILABLE", str(exc))
    spec = selection.template
    if needs_person_matte(spec):
        missing = missing_matte_weights(spec.background_card.matte_backend)
        if missing:
            return failed("MODEL_MISSING", f"Install the person-matte weights: {', '.join(missing)}")
    try:
        video_info = get_video_info(request.input_video)
    except (OSError, RuntimeError, ValueError) as exc:
        return failed("INPUT_UNREADABLE", str(exc))
    if request.max_video_seconds is not None and video_info.duration > request.max_video_seconds:
        return failed("INPUT_TOO_LONG", f"The video lasts {video_info.duration:.1f} s; this request allows "
                                        f"{request.max_video_seconds:g} s. Trim it or raise max_video_seconds.")
    try:
        config = pipeline_config(request, video_info)
    except ValueError as exc:
        return failed("INVALID_REQUEST", str(exc))

    summary: dict = {}
    try:
        limit = request.timeout_seconds or default_timeout_seconds(video_info)
        output = run_pipeline_isolated(config, timeout_seconds=limit,
                                       should_cancel=should_cancel, progress_callback=progress,
                                       diagnostics_summary=_summary, diagnostics_callback=summary.update)
    except TimeoutError as exc:
        return failed("TIMEOUT", f"{exc}; raise timeout_seconds or use a shorter video.", "timed_out")
    except PipelineCancelled as exc:
        return failed("CANCELLED", str(exc), "cancelled")
    except PipelineFailed as exc:
        return failed("RENDER_FAILED", str(exc))
    except Exception as exc:  # The JSON boundary reports every job failure as a result.
        return failed("RENDER_FAILED", f"{type(exc).__name__}: {exc}")

    output = Path(output)
    srt, plan = output.with_suffix(".srt"), output.with_suffix(".creative-plan.json")
    gaps = summary.get("speech_without_words", [])
    warnings = []
    if gaps:
        warnings.append("Speech with no captions (check for missed lines): "
                        + ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in gaps))
    quality = summary.get("quality")
    if quality and not quality["passed"]:
        warnings.append("Quality gate failed (review before delivery): "
                        + "; ".join(part for part in (
                            quality["outside_frame"] and f"text outside the frame at {quality['outside_frame'][:5]}s",
                            quality["unshown_words"] and f"words never shown: {quality['unshown_words'][:5]}",
                            quality["undrawable_words"] and "words the font cannot draw (shown as boxes or "
                            f"blank): {quality['undrawable_words'][:5]}") if part))
    if summary.get("effective_device") and summary.get("effective_device") != summary.get("requested_device"):
        warnings.append(f"Speech ran on {summary['effective_device']} instead of {summary['requested_device']}.")
    return _result("ok", started, request=request, output_video=str(output),
                   srt=str(srt) if srt.is_file() else None, plan=str(plan) if plan.is_file() else None,
                   video_seconds=round(video_info.duration, 3), words=summary.get("words"),
                   speech_without_words=gaps, quality=quality, reused=summary.get("reused", []), warnings=warnings)


# ---------------------------------------------------------------------------
# Command line: python -m magic_hour_subtitles.api
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    parser = argparse.ArgumentParser(prog="python -m magic_hour_subtitles.api", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="Print template-catalog.v1.")
    schema = commands.add_parser("schema", help="Print the JSON Schema of the request or result.")
    schema.add_argument("which", choices=["request", "result"])
    run = commands.add_parser("render", help="Run a render-request.v1 file and print render-result.v1.")
    run.add_argument("request", type=Path, help="Request JSON file.")
    run.add_argument("--result", type=Path, help="Also write the result to this file.")
    commands.add_parser("check", help="Print worker-check.v1: what this worker can render. Exit 1 if not ready.")
    fetch = commands.add_parser("provision", help="Download missing model weights, then print worker-check.v1.")
    fetch.add_argument("models", nargs="*", help="Model ids (default: all). See 'check' for the ids.")
    args = parser.parse_args(argv)
    if args.command in ("check", "provision"):
        from .provisioning import MODELS, check, provision
        if args.command == "provision":
            unknown = sorted(set(args.models) - {m.id for m in MODELS})
            if unknown:
                parser.error(f"unknown model ids: {', '.join(unknown)}")
            provision(args.models or None, log=lambda line: print(line, file=sys.stderr, flush=True))
        payload = check()
        print(json.dumps(payload, indent=2))
        return 0 if payload["ready"] else 1
    if args.command == "catalog":
        payload = template_catalog()
    elif args.command == "schema":
        payload = request_schema() if args.which == "request" else result_schema()
    else:
        try:
            data = json.loads(args.request.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            data = None
            payload = _result("failed", time.perf_counter(),
                              error={"code": "INVALID_REQUEST", "message": f"Could not read {args.request}: {exc}"})
        if data is not None:
            payload = render(data, progress=lambda stage, done, total: print(
                f"{stage} {done}/{total}", file=sys.stderr, flush=True))
        if args.result:
            args.result.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("status", "ok") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
