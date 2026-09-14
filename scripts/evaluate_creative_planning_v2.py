"""
Creative Planning V2 Real-Video Evaluation
===========================================

Generates 3 real videos (tech/product, podcast/interview, cinematic/social)
with both deterministic baseline and Creative Planning V2 (AI creative + VLM
+ review enabled). Saves all artefacts and produces a structured evaluation
report without modifying production architecture.

Usage:
    cd d:/magic-hour-intern
    .venv/Scripts/python scripts/evaluate_creative_planning_v2.py

Prerequisites:
    - Ollama running locally with a multimodal model (e.g. llava:7b or
      llava-llama3) AND a text model (e.g. llama3.2 or mistral).
    - Set EVAL_TEXT_MODEL and EVAL_VISION_MODEL env vars, or edit defaults below.
    - Source videos present in benchmarks/inputs/genre_expansion/.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

# ── repo root on sys.path ──────────────────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from magic_hour_subtitles.ffmpeg import get_video_info
from magic_hour_subtitles.models import (
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.typography import FONT_REGISTRY

# ── configuration ─────────────────────────────────────────────────────────
TEXT_MODEL  = os.environ.get("EVAL_TEXT_MODEL",  "llama3.2")
VISION_MODEL = os.environ.get("EVAL_VISION_MODEL", "moondream")

INPUTS = Path(REPO / "benchmarks" / "inputs")
GENRE_INPUTS = INPUTS / "genre_expansion"

EVAL_ROOT = Path(REPO / "outputs" / "creative_eval_v2")
EVAL_ROOT.mkdir(parents=True, exist_ok=True)

# Three representative video files (must exist in genre_expansion/)
# ContentCategory enum values: product-tech, podcast-interview, cinematic-story,
# social-entertainment, talking-head, educational-tutorial, gaming-stream, sports, other
VIDEOS = {
    "tech_product": {
        "file": INPUTS / "asus_product_tech.mp4",
        "label": "Tech / Product Review",
        "expected_category": "product-tech",
        "content_category": None,
    },
    "podcast_interview": {
        "file": GENRE_INPUTS / "podcast_interview_01.webm",
        "label": "Podcast / Interview",
        "expected_category": "podcast-interview",
        "content_category": None,
    },
    "talking_head": {
        "file": GENRE_INPUTS / "talking_head_explainer_01.webm",
        "label": "Talking Head / Explainer",
        "expected_category": "educational-tutorial",
        "content_category": None,
    },
    "social_reaction": {
        "file": GENRE_INPUTS / "social_reaction_01.webm",
        "label": "Social Reaction",
        "expected_category": "social-entertainment",
        "content_category": None,
    },
}

# ── helpers ───────────────────────────────────────────────────────────────

def _style_v3() -> StyleConfig:
    """Minimal V3 style that lets creative planning engage."""
    from magic_hour_subtitles.typography import FONTS_DIR
    # Prefer Bold from the bundled Montserrat; fall back to any available face.
    font_path = FONTS_DIR / "Montserrat" / "static" / "Montserrat-Bold.ttf"
    if not font_path.is_file():
        for key, fc in FONT_REGISTRY.items():
            if fc.path.is_file():
                font_path = fc.path
                break
    return StyleConfig(font_path=str(font_path), font_size=0, style_v3=True)


def _layout() -> LayoutConfig:
    return LayoutConfig(margin_x=24, margin_y=28, position="bottom-center-safe")


def _run_variant(
    video_key: str,
    video_path: Path,
    out_dir: Path,
    ai_creative: bool,
    *,
    content_category=None,
) -> dict[str, Any]:
    """
    Run one pipeline variant (baseline or AI-creative) and return the
    diagnostics report dictionary.
    """
    label = "ai" if ai_creative else "baseline"
    out_video = out_dir / f"{video_key}_{label}.mp4"
    plan_dir  = out_dir / f"{video_key}_{label}.creative"

    style  = _style_v3()
    layout = _layout()

    config = PipelineConfig(
        input_video=str(video_path),
        output_video=str(out_video),
        style=style,
        layout=layout,
        dynamic_captions=True,
        auto_classify_content=(content_category is None),
        ai_creative=ai_creative,
        ai_vision=ai_creative,
        ai_review=ai_creative,
        creative_local_model=TEXT_MODEL  if ai_creative else None,
        creative_local_vision_model=VISION_MODEL if ai_creative else None,
    )
    if content_category:
        from magic_hour_subtitles.style_profiles import ContentCategory
        config = replace(config, content_category=ContentCategory(content_category),
                         auto_classify_content=False)

    started = time.perf_counter()
    try:
        run_pipeline(config)
        elapsed = time.perf_counter() - started
        status = "ok"
    except Exception as exc:
        elapsed = time.perf_counter() - started
        status = f"error: {exc}"
        print(f"  [!] {label} pipeline error for {video_key}: {exc}")

    # ── load saved creative diagnostics if available ──────────────────────
    diag_file = plan_dir / "diagnostics.json"
    plan_file = plan_dir / "plan.json"
    diag = {}
    plan = {}
    if diag_file.is_file():
        diag = json.loads(diag_file.read_text(encoding="utf-8"))
    if plan_file.is_file():
        plan = json.loads(plan_file.read_text(encoding="utf-8"))

    return {
        "variant": label,
        "video": str(out_video),
        "elapsed_s": round(elapsed, 2),
        "status": status,
        "diagnostics": diag,
        "plan": plan,
    }


def _extract_per_caption_treatments(plan: dict) -> list[dict]:
    """Flatten plan.json treatments into per-caption rows for analysis."""
    direction = plan.get("direction", {})
    rows = []
    for t in plan.get("treatments", []):
        row = {
            "caption_id": t.get("caption_id"),
            "role": t.get("role", "SUPPORT"),
            "anchor": t.get("anchor"),
            "uppercase": t.get("uppercase"),
            "animation": t.get("animation"),
            "emphasis": t.get("emphasis", []),
            "lines": t.get("lines", []),
            "reason": t.get("reason", ""),
        }
        # Resolve font names from direction
        for line in row["lines"]:
            for role in ("primary_font", "keyword_font"):
                key = line.get(role, "")
                fc = FONT_REGISTRY.get(key)
                line[f"{role}_display"] = fc.display_name if fc else key
                line[f"{role}_family"]  = fc.family      if fc else ""
                line[f"{role}_category"] = fc.category   if fc else ""
        rows.append(row)
    return rows


def _font_usage_stats(treatments: list[dict]) -> dict:
    """Count how often each font family and key appears across all lines."""
    family_counter: Counter = Counter()
    key_counter:    Counter = Counter()
    for t in treatments:
        for line in t.get("lines", []):
            for role in ("primary_font", "keyword_font"):
                key = line.get(role, "")
                if key:
                    key_counter[key] += 1
                    fc = FONT_REGISTRY.get(key)
                    if fc:
                        family_counter[fc.family] += 1
    return {
        "by_key":    dict(key_counter.most_common()),
        "by_family": dict(family_counter.most_common()),
    }


def _evaluate_caption(treatment: dict, observations: list[dict]) -> dict:
    """
    Lightweight rule-based per-caption quality assessment.
    Returns a dict with scores and failure classifications.
    """
    issues: list[str] = []
    failure_category: str | None = None

    lines = treatment.get("lines", [])
    emphasis = treatment.get("emphasis", [])
    animation = treatment.get("animation", "none")

    # 1. Over-styling: every caption as hero (many emphasis words + scaling)
    for line in lines:
        ps = line.get("primary_scale", 1.0)
        ks = line.get("keyword_scale", 1.0)
        if ps > 1.3 and ks > 1.5:
            issues.append("excessive_scale_on_non_emphasis_line")
            failure_category = failure_category or "LLM creative decision"

    # 2. Font repetition within a caption (only problematic if words are emphasized)
    if lines and emphasis:
        first_line = lines[0]
        if first_line.get("primary_font") == first_line.get("keyword_font"):
            issues.append("primary_keyword_same_font")
            failure_category = failure_category or "LLM creative decision"

    # 3. Inappropriate category for context
    for line in lines:
        for role in ("primary_font", "keyword_font"):
            cat = line.get(f"{role}_category", "")
            family = line.get(f"{role}_family", "")
            key = line.get(role, "")
            fc = FONT_REGISTRY.get(key)
            if fc:
                cautions = (fc.cautions or "").lower()
                if "avoid" in cautions and "subtitle" in cautions:
                    issues.append(f"font_has_subtitle_caution: {key}")
                    failure_category = failure_category or "font metadata/catalog"

    # 4. Empty emphasis with emphasis animation
    if not emphasis and animation == "emphasis":
        issues.append("emphasis_animation_without_emphasis_words")
        failure_category = failure_category or "LLM creative decision"

    # 5. Missing reason
    if not treatment.get("reason", "").strip():
        issues.append("missing_reason")

    return {
        "caption_id": treatment.get("caption_id"),
        "issues": issues,
        "failure_category": failure_category,
        "lines": len(lines),
        "emphasis_count": len(emphasis),
        "animation": animation,
        "anchor": treatment.get("anchor"),
    }


def _compute_visual_quality_metrics(treatments: list[dict], direction: dict, observations: list[dict], duration: float) -> dict[str, Any]:
    """Compute Day 14 quantitative metrics on visual decision quality, consistency, and restraint."""
    if not treatments:
        return {
            "percent_primary_color": 0.0,
            "percent_accent_color": 0.0,
            "unique_colors_rendered": 0,
            "unique_fonts_used": 0,
            "anchor_transitions": 0,
            "role_distribution": {"SUPPORT": 0, "EMPHASIS": 0, "HERO": 0},
            "percent_preferred_zone": 0.0,
            "placement_changes_per_min": 0.0,
        }
    palette = direction.get("palette", [])
    prim_c = palette[0].upper() if palette else ""
    acc_c = palette[1].upper() if len(palette) > 1 else ""

    role_counts = Counter(t.get("role", "SUPPORT") for t in treatments)
    all_colors = set()
    all_fonts = set()
    primary_hits = 0
    accent_hits = 0
    total_color_slots = 0

    for t in treatments:
        for line in t.get("lines", []):
            for role_field in ("primary_font", "keyword_font"):
                f = line.get(role_field)
                if f:
                    all_fonts.add(f)
            pc = line.get("primary_color", "").upper()
            kc = line.get("keyword_color", "").upper()
            if pc:
                all_colors.add(pc)
                total_color_slots += 1
                if pc == prim_c:
                    primary_hits += 1
                elif pc == acc_c:
                    accent_hits += 1
            if kc:
                all_colors.add(kc)
                total_color_slots += 1
                if kc == prim_c:
                    primary_hits += 1
                elif kc == acc_c:
                    accent_hits += 1

    pct_prim = round((primary_hits / total_color_slots * 100.0), 1) if total_color_slots else 0.0
    pct_acc = round((accent_hits / total_color_slots * 100.0), 1) if total_color_slots else 0.0

    anchor_trans = 0
    for i in range(1, len(treatments)):
        if treatments[i].get("anchor") != treatments[i-1].get("anchor"):
            anchor_trans += 1

    obs_preferred = set()
    for o in observations:
        for pz in o.get("preferred_zones", ()):
            obs_preferred.add(pz)

    pref_hits = 0
    for t in treatments:
        a = t.get("anchor")
        if a and (not obs_preferred or a in obs_preferred or "safe" in a):
            pref_hits += 1
    pct_pref = round(pref_hits / len(treatments) * 100.0, 1)

    changes_per_min = round((anchor_trans / max(1.0, duration)) * 60.0, 2)

    return {
        "percent_primary_color": pct_prim,
        "percent_accent_color": pct_acc,
        "unique_colors_rendered": len(all_colors),
        "unique_fonts_used": len(all_fonts),
        "anchor_transitions": anchor_trans,
        "role_distribution": {
            "SUPPORT": role_counts.get("SUPPORT", 0),
            "EMPHASIS": role_counts.get("EMPHASIS", 0),
            "HERO": role_counts.get("HERO", 0),
        },
        "percent_preferred_zone": pct_pref,
        "placement_changes_per_min": changes_per_min,
    }


def _compute_acceptance_metrics(baseline: dict, ai: dict) -> dict[str, Any]:
    diag = ai.get("diagnostics", {})
    val = diag.get("validation", {})
    summary = diag.get("summary", {})
    caption_diags = diag.get("caption_diagnostics", [])

    total_captions = summary.get("requested") or len(caption_diags) or diag.get("planned_count", 0) + diag.get("fallback_count", 0)
    if total_captions == 0:
        total_captions = len(val.get("applied", [])) + len(val.get("rejected", []))

    planner_counts = summary.get("planner", {})
    if not planner_counts and caption_diags:
        planner_counts = Counter(d.get("planner_status") for d in caption_diags)

    valid_count = planner_counts.get("valid", 0)
    normalized_count = planner_counts.get("provider_normalization", 0)
    missing_count = planner_counts.get("missing_from_model_response", 0)
    malformed_count = planner_counts.get("malformed", 0)
    duplicate_count = planner_counts.get("duplicate", 0)
    invalid_id_count = planner_counts.get("invalid_caption_id", 0)
    batch_failure_count = planner_counts.get("batch_failure", 0)

    val_applied = len(val.get("applied", []))
    val_rejected = len(val.get("rejected", []))
    val_by_type = {}
    for r in val.get("rejected", []):
        rtype = r.get("rejection_type") or "other"
        val_by_type[rtype] = val_by_type.get(rtype, 0) + 1

    final_v2 = val_applied
    final_fallback = total_captions - final_v2
    acceptance_rate = (final_v2 / total_captions * 100.0) if total_captions > 0 else 0.0

    requests = diag.get("requests", [])
    vision_requests = [r for r in requests if r.get("stage") == "vision"]
    vision_fallbacks = diag.get("vision_fallback", [])
    vision_fallback_count = len(vision_fallbacks)
    observations = diag.get("observations", [])
    if vision_requests:
        vision_success_count = max(0, len(vision_requests) - vision_fallback_count)
    else:
        vision_success_count = 1 if (observations and not vision_fallbacks) else 0

    rejection_reasons = []
    for d in caption_diags:
        if d.get("final_status") == "v3_fallback":
            rejection_reasons.append({
                "caption_id": d.get("caption_id"),
                "planner_status": d.get("planner_status"),
                "error": d.get("validation_error") or d.get("error") or d.get("planner_status"),
                "stage": "validation" if d.get("validation_status") == "rejected" else "planner",
            })

    return {
        "total_captions": total_captions,
        "planner": {
            "valid": valid_count,
            "provider_normalization": normalized_count,
            "missing_from_model_response": missing_count,
            "malformed": malformed_count,
            "duplicate": duplicate_count,
            "invalid_caption_id": invalid_id_count,
            "batch_failure": batch_failure_count,
            "total_planned": valid_count + normalized_count,
            "total_failed": missing_count + malformed_count + duplicate_count + invalid_id_count + batch_failure_count,
        },
        "validation": {
            "applied": val_applied,
            "rejected": val_rejected,
            "by_rejection_type": val_by_type,
        },
        "final": {
            "creative_v2": final_v2,
            "v3_fallback": final_fallback,
        },
        "accepted_treatments": final_v2,
        "rejected_treatments": val_rejected + (missing_count + malformed_count + duplicate_count + invalid_id_count + batch_failure_count),
        "fallback_count": final_fallback,
        "vision_success_count": vision_success_count,
        "vision_fallback_count": vision_fallback_count,
        "treatment_acceptance_rate": round(acceptance_rate, 1),
        "rejection_reasons": rejection_reasons,
    }


def _compare_variants(baseline: dict, ai: dict) -> dict:
    """High-level delta between baseline and AI variant reports."""
    b_diag = baseline.get("diagnostics", {})
    a_diag = ai.get("diagnostics", {})
    metrics = _compute_acceptance_metrics(baseline, ai)
    return {
        "baseline_elapsed_s": baseline.get("elapsed_s"),
        "ai_elapsed_s":       ai.get("elapsed_s"),
        "ai_status":          a_diag.get("status"),
        "ai_applied":         metrics["final"]["creative_v2"],
        "ai_fallback":        metrics["final"]["v3_fallback"],
        "baseline_video":     baseline.get("video"),
        "ai_video":           ai.get("video"),
        "direction":          a_diag.get("direction"),
        "metrics":            metrics,
    }


# ── main evaluation loop ──────────────────────────────────────────────────

def main() -> None:
    print("\n+======================================================+")
    print("|  Creative Planning V2  -  Real-Video Evaluation      |")
    print("+======================================================+\n")
    print(f"  Text model  : {TEXT_MODEL}")
    print(f"  Vision model: {VISION_MODEL}")
    print(f"  Output root : {EVAL_ROOT}\n")

    all_results: dict[str, Any] = {}
    failure_tally: Counter = Counter()

    target_keys = [a for a in sys.argv[1:] if not a.startswith("-")]
    selected_videos = {k: v for k, v in VIDEOS.items() if k in target_keys} if target_keys else VIDEOS

    for video_key, meta in selected_videos.items():
        video_path = Path(meta["file"])
        if not video_path.is_file():
            print(f"  [skip] {video_key}: {video_path} not found")
            continue

        label = meta["label"]
        cat   = meta.get("content_category")
        out_dir = EVAL_ROOT / video_key
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"-- {label} ({video_key}) ----------------------------------")

        # 1. Deterministic baseline
        print("  [1/2] Running baseline ...")
        baseline = _run_variant(video_key, video_path, out_dir,
                                ai_creative=False, content_category=cat)
        print(f"        -> {baseline['status']}  ({baseline['elapsed_s']}s)")

        # 2. AI Creative V2 (ai_creative + VLM + review)
        print("  [2/2] Running Creative Planning V2 ...")
        ai = _run_variant(video_key, video_path, out_dir,
                          ai_creative=True, content_category=cat)
        print(f"        -> {ai['status']}  ({ai['elapsed_s']}s)")

        # ── per-caption analysis ──────────────────────────────────────────
        treatments  = _extract_per_caption_treatments(ai.get("plan", {}))
        caption_evals = [_evaluate_caption(t, ai["diagnostics"].get("observations", []))
                         for t in treatments]
        font_stats  = _font_usage_stats(treatments)
        comparison  = _compare_variants(baseline, ai)
        vid_info    = get_video_info(video_path)
        vq_metrics  = _compute_visual_quality_metrics(treatments, comparison.get("direction") or {},
                                                      ai["diagnostics"].get("observations", []),
                                                      vid_info.duration)

        # ── accumulate failure categories ─────────────────────────────────
        for ev in caption_evals:
            if ev["failure_category"]:
                failure_tally[ev["failure_category"]] += 1

        # ── save per-video artefacts ──────────────────────────────────────
        result = {
            "video_key":      video_key,
            "label":          label,
            "baseline":       baseline,
            "ai":             ai,
            "comparison":     comparison,
            "treatments":     treatments,
            "caption_evals":  caption_evals,
            "font_stats":     font_stats,
            "visual_quality": vq_metrics,
        }
        all_results[video_key] = result
        artefact = out_dir / "eval_result.json"
        artefact.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"  Saved: {artefact}")

        # ── console summary ───────────────────────────────────────────────
        m = comparison.get("metrics", {})
        p = m.get("planner", {})
        val = m.get("validation", {})
        fin = m.get("final", {})
        print(f"  Requested: {m.get('total_captions', 0)}")
        print(f"  Planner: {p.get('valid', 0)} valid, {p.get('provider_normalization', 0)} normalized, "
              f"{p.get('missing_from_model_response', 0)} missing, {p.get('malformed', 0)} malformed, "
              f"{p.get('duplicate', 0)} duplicate, {p.get('invalid_caption_id', 0)} invalid_id, "
              f"{p.get('batch_failure', 0)} batch_failure")
        print(f"  Validation: {val.get('applied', 0)} applied, {val.get('rejected', 0)} rejected "
              f"({val.get('by_rejection_type', {})})")
        print(f"  Final: {fin.get('creative_v2', 0)} Creative V2, {fin.get('v3_fallback', 0)} V3 Fallback\n")

        direction = comparison.get("direction") or {}
        print(f"  Direction mood : {direction.get('mood', '–')}")
        print(f"  Direction fonts: {direction.get('fonts', [])}")
        print(f"  Direction palette: {direction.get('palette', [])}")
        issues_count = sum(len(e["issues"]) for e in caption_evals)
        print(f"  Caption issues detected: {issues_count} across "
              f"{len(caption_evals)} captions")

        print("  Visual Quality Diagnostics:")
        roles = vq_metrics["role_distribution"]
        print(f"    Roles: SUPPORT={roles['SUPPORT']}, EMPHASIS={roles['EMPHASIS']}, HERO={roles['HERO']}")
        print(f"    Primary color usage: {vq_metrics['percent_primary_color']}%, Accent color usage: {vq_metrics['percent_accent_color']}%")
        print(f"    Unique colors rendered: {vq_metrics['unique_colors_rendered']}, Unique fonts: {vq_metrics['unique_fonts_used']}")
        print(f"    Anchor transitions: {vq_metrics['anchor_transitions']} ({vq_metrics['placement_changes_per_min']}/min)")
        print(f"    Preferred zone alignment: {vq_metrics['percent_preferred_zone']}%\n")

        # ── per-font stats ────────────────────────────────────────────────
        print("  Font families used:")
        for fam, cnt in list(font_stats["by_family"].items())[:8]:
            print(f"    {fam}: {cnt}")
        print()

    # ── global failure category ranking ──────────────────────────────────
    print("======================================================")
    print("  Top Recurring Failure Categories")
    print("======================================================")
    if failure_tally:
        for rank, (cat_name, count) in enumerate(failure_tally.most_common(), 1):
            print(f"  {rank}. {cat_name}: {count}")
    else:
        print("  (no failures detected)")
    print()

    # ── write master evaluation report ───────────────────────────────────
    report = {
        "eval_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "text_model": TEXT_MODEL,
        "vision_model": VISION_MODEL,
        "videos": {k: {
            "label":       v["label"],
            "comparison":  v["comparison"],
            "font_stats":  v["font_stats"],
            "visual_quality": v.get("visual_quality", {}),
            "issues_total": sum(len(e["issues"]) for e in v["caption_evals"]),
            "captions_evaluated": len(v["caption_evals"]),
            "captions_with_issues": sum(1 for e in v["caption_evals"] if e["issues"]),
        } for k, v in all_results.items()},
        "failure_ranking": failure_tally.most_common(),
    }
    report_path = EVAL_ROOT / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    # ── markdown report ───────────────────────────────────────────────────
    _write_markdown_report(all_results, failure_tally, report_path.with_suffix(".md"))

    print(f"  Master report: {report_path}")
    print(f"  Markdown:      {report_path.with_suffix('.md')}")
    print("\nDone.\n")


def _write_markdown_report(results: dict, failure_tally: Counter, path: Path) -> None:
    lines = [
        "# Creative Planning V2 — Real-Video Evaluation Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}  ",
        f"Text model: `{TEXT_MODEL}`  Vision model: `{VISION_MODEL}`",
        "",
        "## Summary",
        "",
        "| Video | Requested | Planned | Applied (V2) | Val Rejected | Fallbacks (V3) | Accept Rate | Vision OK/Err | Direction Mood |",
        "|-------|-----------|---------|--------------|--------------|----------------|-------------|---------------|----------------|",
    ]
    for vk, v in results.items():
        c = v["comparison"]
        m = c.get("metrics", {})
        p = m.get("planner", {})
        val = m.get("validation", {})
        fin = m.get("final", {})
        mood = (c.get("direction") or {}).get("mood", "–")[:35]
        lines.append(
            f"| {v['label']} | {m.get('total_captions', '-')} | {p.get('total_planned', '-')} "
            f"| {fin.get('creative_v2', c.get('ai_applied', '-'))} | {val.get('rejected', '-')} "
            f"| {fin.get('v3_fallback', c.get('ai_fallback', '-'))} | {m.get('treatment_acceptance_rate', '-')}% "
            f"| {m.get('vision_success_count', 0)}/{m.get('vision_fallback_count', 0)} | {mood} |"
        )
    lines += ["", "---", ""]

    for vk, v in results.items():
        m = v["comparison"].get("metrics", {})
        p = m.get("planner", {})
        val = m.get("validation", {})
        fin = m.get("final", {})
        lines += [
            f"## {v['label']}",
            "",
            f"**Baseline video:** `{Path(v['baseline']['video']).name}`  ",
            f"**AI video:** `{Path(v['ai']['video']).name}`  ",
            f"**Baseline time:** {v['baseline']['elapsed_s']}s  ",
            f"**AI time:** {v['ai']['elapsed_s']}s  ",
            "",
            "### Pipeline Funnel",
            "",
            f"- **Requested Captions:** {m.get('total_captions', 0)}",
            "",
            "**Planner Results:**",
            f"- Valid (pristine): {p.get('valid', 0)}",
            f"- Provider Normalization: {p.get('provider_normalization', 0)}",
            f"- Missing from Model: {p.get('missing_from_model_response', 0)}",
            f"- Malformed: {p.get('malformed', 0)}",
            f"- Duplicate: {p.get('duplicate', 0)}",
            f"- Invalid Caption ID: {p.get('invalid_caption_id', 0)}",
            f"- Batch Failure: {p.get('batch_failure', 0)}",
            f"- Total Planned for Validation: {p.get('total_planned', 0)}",
            "",
            "**Validation Results:**",
            f"- Applied: {val.get('applied', 0)}",
            f"- Rejected: {val.get('rejected', 0)}",
        ]
        for rtype, rcnt in val.get("by_rejection_type", {}).items():
            lines.append(f"  - {rtype}: {rcnt}")
        lines += [
            "",
            "**Final Outcomes:**",
            f"- Creative V2 Applied: {fin.get('creative_v2', 0)}",
            f"- V3 Fallback: {fin.get('v3_fallback', 0)}",
            f"- Acceptance Rate: {m.get('treatment_acceptance_rate', 0.0)}%",
            "",
        ]
        direction = (v["comparison"].get("direction") or {})
        lines += [
            "### VideoDirection",
            "",
            f"- **Fonts:** {direction.get('fonts', [])}",
            f"- **Palette:** {direction.get('palette', [])}",
            f"- **Mood:** {direction.get('mood', '–')}",
            "",
        ]
        vq = v.get("visual_quality", {})
        if vq:
            roles = vq.get("role_distribution", {})
            lines += [
                "### Visual Decision Quality",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Role: SUPPORT | {roles.get('SUPPORT', 0)} |",
                f"| Role: EMPHASIS | {roles.get('EMPHASIS', 0)} |",
                f"| Role: HERO | {roles.get('HERO', 0)} |",
                f"| Primary Color Usage | {vq.get('percent_primary_color', 0.0)}% |",
                f"| Accent Color Usage | {vq.get('percent_accent_color', 0.0)}% |",
                f"| Unique Colors Rendered | {vq.get('unique_colors_rendered', 0)} |",
                f"| Unique Fonts Used | {vq.get('unique_fonts_used', 0)} |",
                f"| Anchor Transitions | {vq.get('anchor_transitions', 0)} ({vq.get('placement_changes_per_min', 0.0)}/min) |",
                f"| Preferred Zone Match | {vq.get('percent_preferred_zone', 0.0)}% |",
                "",
            ]
        lines += [
            "### Font Family Usage",
            "",
            "| Family | Uses |",
            "|--------|------|",
        ]
        for fam, cnt in list(v["font_stats"]["by_family"].items())[:12]:
            lines.append(f"| {fam} | {cnt} |")
        lines += ["", "### Fallback and Failure Diagnostics", ""]
        reasons = m.get("rejection_reasons", [])
        if not reasons:
            lines.append("_No fallback captions (100% accepted)._")
        else:
            lines += [
                "| Caption ID | Stage | Status / Error |",
                "|-----------|-------|----------------|",
            ]
            for r in reasons[:35]:
                err_clean = str(r.get("error", "")).replace("|", "\\|")[:90]
                lines.append(
                    f"| {r.get('caption_id')} | {r.get('stage')} | {err_clean} |"
                )
            if len(reasons) > 35:
                lines.append(f"| ... | ... | and {len(reasons) - 35} more |")
        lines += ["", "---", ""]

    lines += [
        "## Failure Category Ranking",
        "",
        "| Rank | Category | Count |",
        "|------|----------|-------|",
    ]
    for rank, (cat_name, count) in enumerate(failure_tally.most_common(), 1):
        lines.append(f"| {rank} | {cat_name} | {count} |")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
