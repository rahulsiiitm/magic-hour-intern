#!/usr/bin/env python3
"""Evaluation-only caption-lag audit.

This script observes the existing pipeline and renderer.  It deliberately
does not alter production defaults or import its results back into runtime
code.  The optional A/B variants rebuild Layer 4 states from the captured
plans and use the existing compositor only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from magic_hour_subtitles._0_media import get_video_info
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles._5_render import compose
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.core.contracts import CaptionStyleMode


CLIPS = {
    "asus_product_tech": ROOT / "assets" / "inputs" / "asus_product_tech.mp4",
    "tom_holland_social_anxiety_01": ROOT / "assets" / "inputs" / "tom_holland_social_anxiety_01.mp4",
    "you_are_not_lazy_motivation_clip": ROOT / "assets" / "inputs" / "you_are_not_lazy_motivation_clip.mp4",
}


class NoPrefixLayoutEngine(LayoutEngine):
    """Evaluation-only Layer 4 variant with V3 prefix coalescing disabled."""

    def _emit_v3_prefix(self, words: list[Any], active_index: int) -> bool:
        del words, active_index
        return True


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "__dataclass_fields__"):
        return {name: _jsonable(getattr(value, name)) for name in value.__dataclass_fields__}
    return str(value)


def _caption_key(plan: Any) -> tuple[str, float, float]:
    caption = plan.caption
    return (caption.text, round(caption.start, 4), round(caption.end, 4))


def _clone_for_variant(plans: list[Any], placements: list[Any], variant: str) -> tuple[list[Any], list[Any]]:
    """Clone only evaluation inputs; the captured production objects are untouched."""
    cloned: list[Any] = []
    for plan in plans:
        motion = plan.motion_style_plan
        if motion is not None:
            changes: dict[str, Any] = {}
            if variant == "zero_offset":
                changes["perceptual_word_offset_ms"] = 0
            elif variant == "faster_entrance":
                changes.update(
                    caption_enter_duration_ms=min(80.0, motion.caption_enter_duration_ms),
                    caption_enter_scale_start=max(0.99, motion.caption_enter_scale_start),
                    caption_enter_y_offset_ratio=0.0,
                )
            if changes:
                motion = replace(motion, **changes)
        cloned.append(replace(plan, motion_style_plan=motion))
    by_key = {_caption_key(original): clone for original, clone in zip(plans, cloned)}
    cloned_placements = [
        replace(item, caption_plan=by_key[_caption_key(item.caption_plan)])
        for item in placements
        if _caption_key(item.caption_plan) in by_key
    ]
    return cloned, cloned_placements


def _build_variant_states(diag: Any, variant: str) -> list[Any]:
    if variant == "current":
        return list(diag.subtitle_states)
    plans, placements = _clone_for_variant(list(diag.caption_plans), list(diag.placement_plans), variant)
    engine_type = NoPrefixLayoutEngine if variant == "no_prefix_suppression" else LayoutEngine
    engine = engine_type(diag.video_info, diag.resolved_style, diag.resolved_layout)
    return engine.build_dynamic_states(plans, placements or None)


def _word_matches(rendered: Any, word: Any) -> bool:
    return (
        rendered.text == word.text
        and abs(float(rendered.aligned_start) - float(word.aligned_start or word.start)) <= 1e-4
    )


def _word_state_metrics(word: Any, states: list[Any]) -> dict[str, Any]:
    matching: list[tuple[Any, Any]] = []
    for state in states:
        for rendered in state.rendered_words:
            if _word_matches(rendered, word) and rendered.opacity > 0:
                matching.append((state, rendered))
    if not matching:
        return {
            "state_start": None,
            "first_visible_prefix_time": None,
            "first_state_opacity": None,
            "time_to_50_opacity": None,
            "time_to_75_opacity": None,
            "time_to_full_opacity": None,
        }
    first_state, first_rendered = matching[0]

    def first_at(threshold: float) -> float | None:
        for state, rendered in matching:
            if rendered.opacity >= threshold - 1e-6:
                return float(state.start)
        return None

    return {
        "state_start": float(first_state.start),
        "first_visible_prefix_time": float(first_state.start),
        "first_state_opacity": float(first_rendered.opacity),
        "time_to_50_opacity": first_at(0.50),
        "time_to_75_opacity": first_at(0.75),
        "time_to_full_opacity": first_at(0.999),
    }


def _placements_by_caption(diag: Any) -> dict[tuple[str, float, float], tuple[int, int, int, int]]:
    result: dict[tuple[str, float, float], tuple[int, int, int, int]] = {}
    for plan, placed in zip(diag.caption_plans, diag.placement_plans):
        item = next(
            (
                row for row in diag.creative_diagnostics.get("placements", [])
                if row.get("text") == plan.caption.text
                and abs(float(row.get("visual_bbox", (0, 0, 0, 0))[1]) - placed.placement.y) < diag.video_info.height
            ),
            None,
        )
        if item:
            result[_caption_key(plan)] = tuple(int(x) for x in item["visual_bbox"])
        else:
            p = placed.placement
            result[_caption_key(plan)] = (p.x, p.y, p.x + p.width, p.y + p.height)
    # Manual/fixed layout intentionally has no PlacementPlan.  Derive a
    # conservative raster probe from the actual Layer 4 word centers so the
    # encoded-frame audit still observes the real rendered region.
    if not result:
        for plan in diag.caption_plans:
            caption_words = set((word.text, round(float(word.aligned_start or word.start), 4)) for word in plan.caption.words)
            points = [
                (rendered.x, rendered.y)
                for state in diag.subtitle_states
                for rendered in state.rendered_words
                if (rendered.text, round(float(rendered.aligned_start), 4)) in caption_words
            ]
            if points:
                xs, ys = zip(*points)
                result[_caption_key(plan)] = (
                    max(0, min(xs) - 240),
                    max(0, min(ys) - 140),
                    min(diag.video_info.width, max(xs) + 240),
                    min(diag.video_info.height, max(ys) + 140),
                )
    return result


def _encoded_signals(source: Path, output: Path, bbox: tuple[int, int, int, int]) -> tuple[list[float], list[float], float]:
    """Return per-frame mean and changed-pixel signals in one caption bbox."""
    import cv2
    import numpy as np

    src_cap = cv2.VideoCapture(str(source))
    out_cap = cv2.VideoCapture(str(output))
    fps = float(out_cap.get(cv2.CAP_PROP_FPS) or 30.0)
    means: list[float] = []
    fractions: list[float] = []
    left, top, right, bottom = bbox
    while True:
        ok_src, src = src_cap.read()
        ok_out, out = out_cap.read()
        if not ok_src or not ok_out:
            break
        h, w = src.shape[:2]
        x0, y0 = max(0, min(w - 1, left)), max(0, min(h - 1, top))
        x1, y1 = max(x0 + 1, min(w, right)), max(y0 + 1, min(h, bottom))
        diff = cv2.absdiff(src[y0:y1, x0:x1], out[y0:y1, x0:x1])
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        means.append(float(gray.mean()))
        fractions.append(float((gray > 18).mean()))
    src_cap.release()
    out_cap.release()
    return means, fractions, fps


def _encoded_signals_multi(
    source: Path,
    output: Path,
    boxes: list[tuple[int, int, int, int]],
) -> dict[tuple[int, int, int, int], tuple[list[float], list[float], float]]:
    """Decode source/output once while collecting all caption probes."""
    import cv2
    import numpy as np

    if not boxes:
        return {}
    src_cap = cv2.VideoCapture(str(source))
    out_cap = cv2.VideoCapture(str(output))
    fps = float(out_cap.get(cv2.CAP_PROP_FPS) or 30.0)
    means = {box: [] for box in boxes}
    fractions = {box: [] for box in boxes}
    while True:
        ok_src, src = src_cap.read()
        ok_out, out = out_cap.read()
        if not ok_src or not ok_out:
            break
        h, w = src.shape[:2]
        for box in boxes:
            left, top, right, bottom = box
            x0, y0 = max(0, min(w - 1, left)), max(0, min(h - 1, top))
            x1, y1 = max(x0 + 1, min(w, right)), max(y0 + 1, min(h, bottom))
            diff = cv2.absdiff(src[y0:y1, x0:x1], out[y0:y1, x0:x1])
            gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            means[box].append(float(gray.mean()))
            fractions[box].append(float((gray > 18).mean()))
    src_cap.release()
    out_cap.release()
    return {box: (means[box], fractions[box], fps) for box in boxes}


def _encoded_first_frame(means: list[float], fractions: list[float], fps: float, state_start: float | None) -> float | None:
    if state_start is None or not means:
        return None
    start = max(0, int(math.floor((state_start - 0.12) * fps)))
    end = min(len(means), int(math.ceil((state_start + 0.9) * fps)))
    baseline = means[start:max(start + 1, min(end, int(math.floor(state_start * fps))))]
    base_m = statistics.mean(baseline) if baseline else 0.0
    base_s = statistics.pstdev(baseline) if len(baseline) > 1 else 0.0
    base_f = statistics.mean(fractions[start:max(start + 1, min(end, int(math.floor(state_start * fps))))]) if baseline else 0.0
    # The ASUS source begins with a picture fade, so a pre-onset baseline can
    # be much larger than the actual caption signal.  Use a conservative
    # absolute local-patch threshold after the expected onset and retain the
    # changed-pixel guard.  This is a detector for encoded visibility, not a
    # substitute for the state clock.
    del base_m, base_s, base_f
    mean_threshold = 1.5
    fraction_threshold = 0.01
    for index in range(max(0, int(math.ceil(state_start * fps))), end):
        if means[index] >= mean_threshold and fractions[index] >= fraction_threshold:
            return index / fps
    return None


def _rows_for_diag(diag: Any, states: list[Any], encoded_output: Path | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    placement_boxes = _placements_by_caption(diag)
    encoded_cache: dict[tuple[int, int, int, int], tuple[list[float], list[float], float]] = {}
    if encoded_output and encoded_output.exists():
        encoded_cache = _encoded_signals_multi(
            CLIP_SOURCE,
            encoded_output,
            list(dict.fromkeys(placement_boxes.values())),
        )
    source_word_index = 0
    for caption_index, plan in enumerate(diag.caption_plans):
        box = placement_boxes.get(_caption_key(plan))
        for word_index, word in enumerate(plan.caption.words):
            # CreativePlan projection intentionally uses the canonical aligned
            # onset as the Layer 4 ``Word.start``.  Keep the original ASR
            # fields from the pre-projection diagnostics for the audit's raw
            # clock, while matching rendered words against the projected word.
            source_word = diag.words[source_word_index] if source_word_index < len(diag.words) else word
            source_word_index += 1
            aligned = word.aligned_start if word.aligned_start is not None else word.start
            desired = aligned + (diag.resolved_style.perceptual_word_offset_ms / 1000.0)
            state_metrics = _word_state_metrics(word, states)
            first_encoded = None
            if box in encoded_cache:
                means, fractions, fps = encoded_cache[box]
                first_encoded = _encoded_first_frame(means, fractions, fps, state_metrics["state_start"])
            full_time = state_metrics["time_to_full_opacity"]
            row = {
                "caption_index": caption_index,
                "caption": plan.caption.text,
                "word_index": word_index,
                "word": word.text,
                "raw_asr_start": source_word.raw_start,
                "aligned_onset": aligned,
                "alignment_delta_ms": (aligned - source_word.raw_start) * 1000.0,
                "alignment_source": source_word.alignment_source,
                "alignment_confidence": source_word.alignment_score,
                "desired_visual_start": desired,
                **state_metrics,
                "prefix_suppressed": state_metrics["state_start"] is not None and state_metrics["state_start"] > desired + 0.001,
                "prefix_delay_ms": ((state_metrics["state_start"] - desired) * 1000.0 if state_metrics["state_start"] is not None else None),
                "animation_to_50_ms": ((state_metrics["time_to_50_opacity"] - state_metrics["state_start"]) * 1000.0 if state_metrics["time_to_50_opacity"] is not None else None),
                "animation_to_75_ms": ((state_metrics["time_to_75_opacity"] - state_metrics["state_start"]) * 1000.0 if state_metrics["time_to_75_opacity"] is not None else None),
                "animation_to_full_ms": ((full_time - state_metrics["state_start"]) * 1000.0 if full_time is not None else None),
                "first_encoded_visible_frame": first_encoded,
                "frame_encoding_delay_ms": ((first_encoded - state_metrics["state_start"]) * 1000.0 if first_encoded is not None and state_metrics["state_start"] is not None else None),
                "total_perceived_delay_ms": ((first_encoded - source_word.raw_start) * 1000.0 if first_encoded is not None else None),
            }
            causes: list[str] = []
            if row["alignment_delta_ms"] > 50:
                causes.append("alignment")
            if row["prefix_delay_ms"] is not None and row["prefix_delay_ms"] > 50:
                causes.append("prefix_coalescing")
            if row["animation_to_75_ms"] is not None and row["animation_to_75_ms"] > 50:
                causes.append("entrance_animation")
            if row["frame_encoding_delay_ms"] is not None and row["frame_encoding_delay_ms"] > 40:
                causes.append("encoding_or_frame_quantization")
            row["primary_cause"] = "+".join(causes) if causes else "none_or_under_50ms"
            rows.append(row)
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def values(key: str) -> list[float]:
        return [float(row[key]) for row in rows if row.get(key) is not None]

    perceived = values("total_perceived_delay_ms")
    return {
        "word_count": len(rows),
        "measured_encoded_words": len(perceived),
        "mean_perceived_delay_ms": round(statistics.mean(perceived), 3) if perceived else None,
        "median_perceived_delay_ms": round(statistics.median(perceived), 3) if perceived else None,
        "p90_perceived_delay_ms": round(_percentile(perceived, 0.90), 3) if perceived else None,
        "p95_perceived_delay_ms": round(_percentile(perceived, 0.95), 3) if perceived else None,
        "max_perceived_delay_ms": round(max(perceived), 3) if perceived else None,
        "alignment_contribution_mean_ms": round(statistics.mean(values("alignment_delta_ms")), 3) if values("alignment_delta_ms") else None,
        "perceptual_offset_ms": round(statistics.mean([(float(row["desired_visual_start"]) - float(row["aligned_onset"])) * 1000 for row in rows]), 3) if rows else None,
        "prefix_coalescing_mean_ms": round(statistics.mean([max(0.0, float(v)) for v in values("prefix_delay_ms")]), 3) if values("prefix_delay_ms") else None,
        "animation_to_75_mean_ms": round(statistics.mean(values("animation_to_75_ms")), 3) if values("animation_to_75_ms") else None,
        "frame_encoding_mean_ms": round(statistics.mean(values("frame_encoding_delay_ms")), 3) if values("frame_encoding_delay_ms") else None,
        "prefix_suppressed_count": sum(bool(row["prefix_suppressed"]) for row in rows),
        "alignment_over_50ms_count": sum(float(row["alignment_delta_ms"]) > 50 for row in rows),
    }


def _run_clip(clip_id: str, output_root: Path, variants: bool) -> dict[str, Any]:
    global CLIP_SOURCE
    source = CLIPS[clip_id]
    CLIP_SOURCE = source
    clip_dir = output_root / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    current_output = clip_dir / "current.mp4"
    captured: list[Any] = []
    original_compile = compile_creative_plan

    def capture(*args: Any, **kwargs: Any) -> Any:
        plan = original_compile(*args, **kwargs)
        captured.append(plan)
        return plan

    # Manual fixed geometry prevents unavailable optional detector weights from
    # affecting this timing-only audit. Speech, CreativePlan, Layer 4 and the
    # existing renderer remain the production implementations.
    config = PipelineConfig(
        input_video=source,
        output_video=current_output,
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(position="bottom-center-safe"),
        dynamic_captions=True,
        layout_position_is_manual=True,
        smart_placement=False,
        ai_vision=False,
        ai_creative=False,
        caption_diagnostics=False,
    )
    from unittest.mock import patch
    with patch("magic_hour_subtitles._3_creative.planning.creative_plan_compiler.compile_creative_plan", side_effect=capture):
        run_pipeline(config, video_info=get_video_info(source), diagnostics_callback=lambda d: captured.append(d))
    diag = next(item for item in reversed(captured) if hasattr(item, "subtitle_states"))
    plan = next(item for item in captured if hasattr(item, "schema_version") and hasattr(item, "captions"))

    result: dict[str, Any] = {
        "clip": clip_id,
        "source": str(source),
        "video": _jsonable(diag.video_info),
        "style": {
            "speech_anchored_reveal": diag.resolved_style.speech_anchored_reveal,
            "perceptual_word_offset_ms": diag.resolved_style.perceptual_word_offset_ms,
            "word_reveal_delay_ms": diag.resolved_style.word_reveal_delay_ms,
        },
        "speech_provenance": _jsonable(diag.speech_plan.provenance) if diag.speech_plan else None,
        "counts": {
            "words": len(diag.words),
            "captions": len(diag.caption_plans),
            "states": len(diag.subtitle_states),
        },
        "placement_boxes": {
            str(key): list(box)
            for key, box in _placements_by_caption(diag).items()
        },
        "variants": {},
    }
    variant_names = ["current", "zero_offset", "no_prefix_suppression", "faster_entrance"] if variants else ["current"]
    for variant in variant_names:
        states = _build_variant_states(diag, variant)
        output = current_output if variant == "current" else clip_dir / f"{variant}.mp4"
        if variant != "current":
            compose(source, output, states, diag.video_info, diag.resolved_style)
        # Encoded-frame visibility is measured for the current production
        # output.  A/B variants use the same state-level timing fields; this
        # avoids decoding the full clip once per caption box per variant.
        rows = _rows_for_diag(diag, states, output if variant == "current" else None)
        result["variants"][variant] = {
            "output": str(output),
            "state_count": len(states),
            "aggregate": _aggregate(rows),
            "words": rows,
        }
    (clip_dir / "report.json").write_text(json.dumps(result, indent=2, default=_jsonable), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", choices=[*CLIPS, "all"], default="asus_product_tech")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "caption_lag_audit")
    parser.add_argument("--no-ab", action="store_true", help="Skip evaluation-only rendered variants")
    parser.add_argument("--csv", action="store_true", help="Also write word-level CSV files")
    args = parser.parse_args()
    selected = list(CLIPS) if args.clip == "all" else [args.clip]
    all_results = []
    for clip_id in selected:
        print(f"AUDIT {clip_id}: {CLIPS[clip_id].name}", flush=True)
        result = _run_clip(clip_id, args.output_root, variants=not args.no_ab)
        all_results.append(result)
        for variant, data in result["variants"].items():
            print(f"  {variant}: {data['aggregate']}", flush=True)
        if args.csv:
            for variant, data in result["variants"].items():
                rows = data["words"]
                if rows:
                    csv_path = args.output_root / clip_id / f"{variant}.csv"
                    with csv_path.open("w", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                        writer.writeheader()
                        writer.writerows(rows)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(all_results, indent=2, default=_jsonable), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
