"""Audit template exports and, separately, opt-in Gemini contextual planning.

Manual templates and NORMAL retain their own styling and suppress contextual
planning. Only the template-free case verifies Gemini responses and applied
planning. Export checks do not establish subjective typography/media quality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._5_render.export import check_has_audio, validate_exported_video
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._3_creative.style.template_registry import MANUAL_TEMPLATE_IDS, TEMPLATE_CATALOG

# Behind-the-person templates are left out: a real run loads the SAM 2 and
# BiRefNet person matte, too heavy to run beside the other templates on a 4 GB
# GPU, and it never uses contextual planning, which is what this script audits.
# scripts/diagnostics/template_smoke.py covers the behind-the-person templates' plan, replay and export with
# a mocked matte.
TEMPLATES_TO_TEST = ("normal-subtitle", *(t for t in MANUAL_TEMPLATE_IDS
                                           if not (TEMPLATE_CATALOG[t].background_card
                                                   and TEMPLATE_CATALOG[t].background_card.behind)))


def run_audit(input_video: Path, output_dir: Path, *, include_gemini=True, whisper_device="cuda") -> int:
    info = get_video_info(input_video)
    require_audio = check_has_audio(input_video)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    cases = [*TEMPLATES_TO_TEST, *(["contextual-gemini"] if include_gemini else [])]
    for name in cases:
        contextual = name == "contextual-gemini"
        normal = name == "normal-subtitle"
        output = output_dir / f"{name}.mp4"
        config = PipelineConfig(input_video=input_video, output_video=output,
            style=StyleConfig(), layout=LayoutConfig(), subtitle_mode="normal" if normal else "creative",
            caption_style_preset=None if normal or contextual else name,
            ai_creative=True, ai_vision=False, ai_palette=False,
            creative_local_model="gemini-3.5-flash", creative_local_vision_model="",
            prosody_enabled=False, whisper_device=whisper_device)
        started = time.perf_counter()
        captured = []
        result = dict(case=name, expected_route="gemini-contextual" if contextual else "contextual-suppressed")
        try:
            exported = run_pipeline(config, diagnostics_callback=captured.append)
            validate_exported_video(exported, info, require_audio=require_audio)
            if len(captured) != 1:
                raise ValueError("Pipeline did not emit exactly one diagnostics result")
            diag = captured[0]
            if not diag.caption_plans or not diag.subtitle_states:
                raise ValueError("Export contains no caption plans or subtitle states")
            report = diag.creative_diagnostics.get("contextual", {})
            events = report.get("requests", [])
            gemini = [e for e in events if e.get("backend") == "gemini"]
            result.update(caption_count=len(diag.caption_plans), subtitle_state_count=len(diag.subtitle_states),
                          planning_status=report.get("status", "suppressed"),
                          gemini_requests=sum(not e.get("cached", False) for e in gemini),
                          gemini_cached_responses=sum(bool(e.get("cached")) for e in gemini),
                          effective_models=sorted({e["model"] for e in gemini}))
            if contextual and (report.get("status") != "applied" or not gemini):
                raise ValueError("Gemini contextual planning was not applied: " + report.get("error", "no successful Gemini responses"))
            if not contextual and events:
                raise ValueError("Contextual requests ran despite manual-template/NORMAL authority")
            result["status"] = "passed"
        except Exception as exc:
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        result["elapsed_seconds"] = round(time.perf_counter()-started, 3)
        results.append(result)
        print(json.dumps(result), flush=True)
    (output_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if all(r["status"] == "passed" for r in results) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/template_gemini_audit"))
    parser.add_argument("--skip-gemini", action="store_true", help="Verify only deterministic template routes")
    parser.add_argument("--whisper-device", choices=("cuda", "cpu", "auto"), default="cuda")
    args = parser.parse_args(argv)
    return run_audit(args.input, args.output, include_gemini=not args.skip_gemini, whisper_device=args.whisper_device)


if __name__ == "__main__":
    sys.exit(main())
