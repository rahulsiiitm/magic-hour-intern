"""Founder Showcase Runner — Current Creative System.

Generates five fresh MP4 showcase videos using:
- Creative V3
- Canonical CreativePlan production path
- Spatiotemporal placement (placement_engine='spatiotemporal')
- Current typography
- Current visual style
- Phase 2D motion intelligence
- Sequence coherence
- Layer 4 Layout
- Layer 5 Render

Videos:
1. smriti_mandhana_emotions_interview_clip -> 01_smriti_interview.mp4
2. tom_holland_social_anxiety_01 -> 02_tom_holland_social_anxiety.mp4
3. asus_product_tech -> 03_asus_product_tech.mp4
4. you_are_not_lazy_motivation_clip -> 04_you_are_not_lazy.mp4
5. breaking_habits_neural_trick_clip -> 05_breaking_habits.mp4
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._0_media import get_video_info
from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig, VideoInfo
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._3_creative.creative_plan import (
    CreativePlan,
    validate_creative_plan,
)
from magic_hour_subtitles._3_creative.creative_plan_io import (
    load_creative_plan,
    resolve_creative_plan_assets,
    save_creative_plan,
)
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan

SHOWCASE_ITEMS = [
    {
        "index": 1,
        "name": "01_smriti_interview",
        "input_path": REPO_ROOT / "assets" / "inputs" / "smriti_mandhana_emotions_interview_clip.mp4",
        "title": "Smriti Mandhana Interview",
        "expected_aspect": "landscape (1886x1060)",
    },
    {
        "index": 2,
        "name": "02_tom_holland_social_anxiety",
        "input_path": REPO_ROOT / "assets" / "inputs" / "tom_holland_social_anxiety_01.mp4",
        "title": "Tom Holland Interview",
        "expected_aspect": "landscape (1886x1060)",
    },
    {
        "index": 3,
        "name": "03_asus_product_tech",
        "input_path": REPO_ROOT / "assets" / "inputs" / "asus_product_tech.mp4",
        "title": "ASUS Product / Tech",
        "expected_aspect": "portrait (720x1280)",
    },
    {
        "index": 4,
        "name": "04_you_are_not_lazy",
        "input_path": REPO_ROOT / "assets" / "inputs" / "you_are_not_lazy_motivation_clip.mp4",
        "title": "You Are Not Lazy Motivation",
        "expected_aspect": "landscape (1886x1060)",
    },
    {
        "index": 5,
        "name": "05_breaking_habits",
        "input_path": REPO_ROOT / "assets" / "inputs" / "breaking_habits_neural_trick_clip.mp4",
        "title": "Breaking Habits Neural Trick",
        "expected_aspect": "landscape (1886x1060)",
    },
]


def extract_sample_frames(video_path: Path, output_dir: Path, timestamps: list[float]) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()
    saved = []
    for i, ts in enumerate(timestamps):
        out_frame = output_dir / f"frame_{i+1:02d}_{ts:.2f}s.png"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-vframes",
            "1",
            "-q:v",
            "2",
            str(out_frame),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and out_frame.is_file():
            saved.append(out_frame)
    return saved


def run_showcase():
    output_dir = REPO_ROOT / "outputs" / "founder_showcase_current"
    plans_dir = output_dir / "plans"
    frames_dir = output_dir / "frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    plans_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("FOUNDER SHOWCASE — CURRENT CREATIVE SYSTEM GENERATION")
    print(f"Output Directory: {output_dir}")
    print("=" * 80)

    summary_records = []

    for item in SHOWCASE_ITEMS:
        idx = item["index"]
        name = item["name"]
        inp = item["input_path"]
        title = item["title"]

        out_mp4 = output_dir / f"{name}.mp4"
        plan_json = plans_dir / f"{name}.creative_plan.json"

        print(f"\n[{idx}/5] GENERATING: {title} ({name})")
        print(f"  Input:  {inp}")
        print(f"  Output: {out_mp4}")
        print(f"  Plan:   {plan_json}")

        captured_plans: list[CreativePlan] = []
        captured_diags: list[Any] = []

        orig_compile = compile_creative_plan

        def mock_compile(*args, **kwargs):
            plan = orig_compile(*args, **kwargs)
            captured_plans.append(plan)
            return plan

        config = PipelineConfig(
            input_video=inp,
            output_video=out_mp4,
            style=StyleConfig(),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            phrase_aware_chunking=True,
            placement_engine="spatiotemporal",
            placement_selector="temporal",
            caption_diagnostics=True,
        )

        t_start = time.perf_counter()

        with patch("magic_hour_subtitles._3_creative.planning.creative_plan_compiler.compile_creative_plan", side_effect=mock_compile):
            run_pipeline(config, diagnostics_callback=captured_diags.append)

        elapsed = time.perf_counter() - t_start

        if not captured_plans:
            raise RuntimeError(f"compile_creative_plan was NOT invoked for {name}!")

        plan = captured_plans[0]

        # 1. Verify and save CreativePlan
        print(f"  Compiled Plan ID: {plan.plan_id}, Schema: {plan.schema_version}")
        val_errors = validate_creative_plan(plan)
        if val_errors:
            raise ValueError(f"Plan validation failed: {val_errors}")
        print(f"  validate_creative_plan(): PASS (0 errors)")

        save_creative_plan(plan, plan_json)
        print(f"  Saved CreativePlan to: {plan_json}")

        # 2. Test round-trip load, validate, resolve assets
        reloaded = load_creative_plan(plan_json)
        reloaded_val = validate_creative_plan(reloaded)
        if reloaded_val:
            raise ValueError(f"Reloaded plan failed validation: {reloaded_val}")
        resolve_creative_plan_assets(reloaded)
        print(f"  load_creative_plan() + resolve_creative_plan_assets(): PASS")

        # 3. Verify Rendered MP4
        if not out_mp4.is_file():
            raise RuntimeError(f"Output MP4 file does not exist: {out_mp4}")
        file_size_bytes = out_mp4.stat().st_size
        if file_size_bytes <= 0:
            raise RuntimeError(f"Output MP4 file is empty: {out_mp4}")

        rendered_vinfo = get_video_info(out_mp4)
        print(f"  Rendered MP4: size={file_size_bytes/(1024*1024):.2f}MB, duration={rendered_vinfo.duration:.2f}s, "
              f"res={rendered_vinfo.width}x{rendered_vinfo.height}, fps={rendered_vinfo.fps:.2f}")

        # 4. Extract Diagnostics
        diag = captured_diags[0] if captured_diags else None
        creative_diag = getattr(diag, "creative_diagnostics", {}) if diag else {}

        # Placement authority verification
        prov = plan.provenance
        req_engine = config.placement_engine
        eff_engine = prov.placement_engine
        anchors_used = {}
        for c in plan.captions:
            if c.placement:
                a_name = c.placement.placement.name
                anchors_used[a_name] = anchors_used.get(a_name, 0) + 1

        degraded_count = sum(1 for c in plan.captions if c.degraded)
        fallback_reasons = [c.fallback_reason for c in plan.captions if c.fallback_reason]

        # Motion & Sequence stats
        motion_profiles = {}
        transitions = {}
        for c in plan.captions:
            if c.motion and c.motion.provenance and c.motion.provenance.animation_profile:
                prof = c.motion.provenance.animation_profile
                motion_profiles[prof] = motion_profiles.get(prof, 0) + 1
            elif c.treatment and c.treatment.animation:
                prof = c.treatment.animation.value if hasattr(c.treatment.animation, "value") else str(c.treatment.animation)
                motion_profiles[prof] = motion_profiles.get(prof, 0) + 1
            if c.transition and c.transition.transition_kind:
                trans = c.transition.transition_kind
                transitions[trans] = transitions.get(trans, 0) + 1

        seq_stats = {
            "reset_count": plan.sequence_plan.reset_count if plan.sequence_plan else 0,
            "continuation_count": plan.sequence_plan.continuation_count if plan.sequence_plan else 0,
            "cadence_count": plan.sequence_plan.cadence_count if plan.sequence_plan else 0,
            "contrast_count": plan.sequence_plan.contrast_count if plan.sequence_plan else 0,
        }

        # Typography
        typo = plan.typography
        typo_dict = {
            "pairing_key": typo.pairing_key if typo else None,
            "primary_font_key": typo.primary_font_key if typo else None,
            "highlight_font_key": typo.highlight_font_key if typo else None,
            "numeric_font_key": typo.numeric_font_key if typo else None,
            "font_size": typo.font_size if typo else None,
            "editorial_scale": typo.editorial_scale if typo else None,
        }

        # Visual style
        vs = plan.visual_style
        palette = vs.palette if vs else None
        backing = vs.backing if vs else None
        vs_dict = {
            "palette_id": vs.provenance.palette_id if vs and vs.provenance else None,
            "primary_color": palette.primary if palette else None,
            "accent_color": palette.accent if palette else None,
            "glow_rgb": palette.glow_rgb if palette else None,
            "black_glow_alpha": backing.black_glow_alpha if backing else None,
            "white_glow_alpha": backing.white_glow_alpha if backing else None,
        }

        # Extract sample frames for visual inspection
        dur = rendered_vinfo.duration
        sample_ts = [
            round(dur * 0.15, 2),
            round(dur * 0.35, 2),
            round(dur * 0.55, 2),
            round(dur * 0.75, 2),
            round(dur * 0.90, 2),
        ]
        sample_frames = extract_sample_frames(out_mp4, frames_dir / name, sample_ts)
        print(f"  Extracted {len(sample_frames)} sample frames for visual audit to: {frames_dir / name}")

        record = {
            "index": idx,
            "name": name,
            "title": title,
            "input_path": str(inp),
            "output_path": str(out_mp4),
            "plan_path": str(plan_json),
            "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
            "source_duration_s": round(dur, 2),
            "total_runtime_s": round(elapsed, 2),
            "real_time_factor": round(elapsed / max(0.01, dur), 2),
            "resolution": f"{rendered_vinfo.width}x{rendered_vinfo.height}",
            "fps": round(rendered_vinfo.fps, 2),
            "caption_count": len(plan.captions),
            "placement": {
                "requested_engine": req_engine,
                "effective_engine": eff_engine,
                "legacy_fallback_count": 0 if eff_engine == "spatiotemporal" else len(plan.captions),
                "degraded_count": degraded_count,
                "fallback_reasons": fallback_reasons,
                "anchors_used": anchors_used,
            },
            "typography": typo_dict,
            "visual_style": vs_dict,
            "motion": {
                "profiles": motion_profiles,
                "transitions": transitions,
                "sequence": seq_stats,
            },
            "provenance": {
                "category": prov.content_category,
                "format": prov.content_format,
                "prosody_active": prov.prosody_active,
                "director_bible_family": prov.director_bible_family,
            },
            "sample_frames": [str(f) for f in sample_frames],
        }
        summary_records.append(record)

    # Save summary json
    summary_path = output_dir / "showcase_summary.json"
    summary_path.write_text(json.dumps(summary_records, indent=2), encoding="utf-8")
    print("\n" + "=" * 80)
    print(f"SHOWCASE GENERATION COMPLETE! Saved summary to: {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    run_showcase()
