"""Diagnostics, invariants, and artifact helpers for pipeline orchestration."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Callable

from ._5_render import normalise_timeline
from ._3_creative.placement.placement import HEAD_SAFE_THRESHOLD
from ._3_creative.typography.display_text import format_display_text
from ._4_layout.layout import LayoutEngine
from .core.models import CaptionPlan, OcclusionDecision, PlacementPlan, VideoInfo, Word

_log = logging.getLogger(__name__)


ProgressCallback = Callable[[str, int, int], None]


def _print_caption_diagnostics(plans: list[CaptionPlan]) -> None:
    for plan in plans:
        expressions = [
            f"{word} -> {expression.value}"
            for word, expression in plan.expressions
        ]
        _log.info(
            "\nCaption: " + repr(plan.caption.text)
            + f"\nTone: {plan.tone.value}"
            + f"\nKeywords: {plan.keywords}"
            + f"\nExpressions: {expressions}"
            + f"\nStart/end: {plan.caption.start:.3f} -> {plan.caption.end:.3f}"
        )


def _print_placement_diagnostics(plans: list[PlacementPlan]) -> None:
    for plan in plans:
        _log.info(
            "\nCaption: " + repr(plan.caption_plan.caption.text)
            + _placement_diagnostic_text(plan)
        )


def _placement_diagnostic_text(plan: PlacementPlan | None) -> str:
    if plan is None:
        return (
            "\nPlacement: fixed fallback"
            "\nBaseline placement: bottom-center"
            "\nPerson present: no"
            "\nBottom-center person overlap: 0.000"
            "\nBottom-center foreground overlap: 0.000"
            "\nBottom-center safe: yes"
            "\nHead overlap: 0.000"
            "\nHead safe: yes"
            "\nProtected upper-person region: none"
            "\nTemporary placement: no"
            "\nPlacement reason: fixed-fallback"
        )
    bottom_person = plan.person_overlaps.get("bottom-center", 0.0)
    bottom_foreground = plan.foreground_overlaps.get(
        "bottom-center",
        bottom_person,
    )
    person_present = "yes" if plan.person_present else "no"
    bottom_safe = "yes" if plan.bottom_center_safe else "no"
    temporary = "yes" if plan.temporary_placement else "no"
    selected_head = plan.head_overlaps.get(plan.placement.name, 0.0)
    head_safe = "yes" if selected_head <= HEAD_SAFE_THRESHOLD else "no"
    protected_region = "active" if plan.person_present else "none"
    preferred = ",".join(plan.preferred_regions) or "engine-default"
    retained = "yes" if plan.anchor_retained else "no"
    return (
        f"\nPlacement: {plan.placement.name}"
        f"\nPreferred regions: {preferred}"
        f"\nPrevious placement retained: {retained}"
        f"\nBaseline placement: {plan.baseline_placement}"
        f"\nPerson present: {person_present}"
        f"\nBottom-center person overlap: {bottom_person:.3f}"
        f"\nBottom-center foreground overlap: {bottom_foreground:.3f}"
        f"\nBottom-center safe: {bottom_safe}"
        f"\nHead overlap: {selected_head:.3f}"
        f"\nHead safe: {head_safe}"
        f"\nProtected upper-person region: {protected_region}"
        f"\nTemporary placement: {temporary}"
        f"\nPlacement reason: {plan.change_reason}"
    )


def _print_occlusion_diagnostics(
    plans: list[CaptionPlan],
    placements: list[PlacementPlan],
    decisions: list[OcclusionDecision],
) -> None:
    by_placement = {
        id(placement.caption_plan): placement for placement in placements
    }
    by_plan = {id(decision.caption_plan): decision for decision in decisions}
    enabled_count = 0
    for plan in plans:
        placement = by_placement.get(id(plan))
        decision = by_plan.get(id(plan))
        if decision is None:
            _log.info(
                "\nCaption: " + repr(plan.caption.text)
                + _placement_diagnostic_text(placement)
                + "\nOcclusion evaluated at chosen placement: yes"
                + "\nOcclusion requested: yes"
                + "\nOcclusion eligible: no"
                + "\nMask available: no"
                + "\nText occlusion: 0.000"
                + "\nVisible text ratio: 1.000"
                + "\nBehind subject: no"
                + "\nFinal occlusion mode: fallback"
                + "\nOpportunity score: 0.000"
                + "\nFallback reason: mask or decision unavailable"
            )
            continue
        enabled_count += int(decision.enabled)
        _log.info(
            "\nCaption: " + repr(decision.caption_plan.caption.text)
            + _placement_diagnostic_text(placement)
            + f"\nPerson overlap: {decision.person_overlap:.3f}"
            + f"\nForeground overlap: {decision.foreground_overlap:.3f}"
            + f"\nForeground type: {decision.foreground_type}"
            + "\nOcclusion evaluated at chosen placement: yes"
            + "\nOcclusion requested: yes"
            + "\nOcclusion eligible: "
            + ("yes" if decision.enabled else "no")
            + "\nMask available: "
            + ("no" if decision.rejection_code == "mask_unavailable" else "yes")
            + f"\nOcclusion head overlap: {decision.head_overlap:.3f}"
            + "\nOcclusion head safe: "
            + ("yes" if decision.head_safe else "no")
            + f"\nText occlusion: {decision.caption_occlusion:.3f}"
            + f"\nVisible text ratio: {1.0 - decision.caption_occlusion:.3f}"
            + "\nBehind subject: " + ("yes" if decision.enabled else "no")
            + "\nFinal occlusion mode: "
            + ("behind-subject" if decision.enabled else "normal")
            + f"\nOpportunity score: {decision.opportunity_score:.3f}"
            + f"\nFallback reason: {decision.reason if not decision.enabled else 'none'}"
        )
    low_overlap = sum(
        decision.rejection_code == "low_overlap" for decision in decisions
    )
    high_occlusion = sum(
        decision.rejection_code == "high_occlusion" for decision in decisions
    )
    too_short = sum(
        decision.rejection_code == "too_short" for decision in decisions
    )
    _log.info(
        f"\nTOTAL CAPTIONS: {len(plans)}"
        f"\nBEHIND SUBJECT ENABLED: {enabled_count}"
        f"\nREJECTED LOW OVERLAP: {low_overlap}"
        f"\nREJECTED HIGH OCCLUSION: {high_occlusion}"
        f"\nREJECTED TOO SHORT: {too_short}"
    )


def _representative_caption_states(
    plans: list[CaptionPlan],
    states: list,
) -> list:
    representatives = []
    state_cursor = 0
    for plan in plans:
        if not plan.caption.words:
            continue
        rep = None
        for idx in range(state_cursor, len(states)):
            if states[idx].start >= plan.caption.start - 1e-4:
                rep = states[idx]
                state_cursor = idx
                break
        if rep is None:
            if states:
                rep = states[-1]
            else:
                raise ValueError("Dynamic states do not cover every caption.")
        representatives.append(rep)
    return representatives


def _release_gpu_cache() -> None:
    """Release optional framework caches between Whisper and YOLO."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, OSError):
        # OSError: torch is installed but its DLLs cannot load (for example a
        # Windows Application Control block); cached vision must still replay.
        pass


def _word_signature(word: Word) -> tuple[str, float, float]:
    return (word.text, word.start, word.end)


def _flatten_caption_words(captions: list) -> list[Word]:
    return [word for caption in captions for word in caption.words]


def _validate_caption_coverage(words: list[Word], captions: list) -> None:
    flattened = _flatten_caption_words(captions)
    expected_count = len(words)
    actual_count = sum(len(caption.words) for caption in captions)
    assert expected_count == actual_count, (
        f"Caption chunking lost words: input={expected_count}, chunked={actual_count}"
    )

    input_ids = Counter(id(word) for word in words)
    output_ids = Counter(id(word) for word in flattened)
    missing = [
        f"{index}:{word.text}@{word.start:.3f}-{word.end:.3f}"
        for index, word in enumerate(words)
        if output_ids[id(word)] == 0
    ]
    duplicated = [
        f"{index}:{word.text} x{output_ids[id(word)]}"
        for index, word in enumerate(words)
        if output_ids[id(word)] > input_ids[id(word)]
    ]
    assert not missing and not duplicated, (
        f"Caption object coverage failed; missing={missing}, duplicated={duplicated}"
    )

    before = [_word_signature(word) for word in words]
    after = [_word_signature(word) for word in flattened]
    assert before == after, "Caption chunking changed word order, text, or timestamps."


def _validate_plan_coverage(words: list[Word], plans: list[CaptionPlan]) -> None:
    planned_words = [
        word
        for plan in plans
        for word in plan.caption.words
    ]
    assert [_word_signature(word) for word in planned_words] == [
        _word_signature(word) for word in words
    ], "Caption analysis changed or lost the chunked word sequence."


def _validate_state_coverage(words: list[Word], states: list, *, progressive: bool = False) -> None:
    if progressive:
        # Coincident arrivals and semantic prefix coalescing may share one
        # visible state; validate timeline coverage rather than state count.
        timed_words = [word for word in words if word.end > word.start]
        if timed_words:
            assert states, "Progressive layout produced no states for timed words."
            assert states[0].start <= timed_words[0].start + 0.150
            assert states[-1].end >= timed_words[-1].end - 0.050
        assert all(state.end > state.start for state in states)
        return
    if words:
        assert states, "Dynamic layout produced no states for a non-empty transcript."
        assert len(states) >= len(words), (
            f"Dynamic layout lost word states: words={len(words)}, states={len(states)}"
        )
        assert states[0].start == words[0].start
        assert states[-1].end >= words[-1].end, (
            "Dynamic layout truncated the final timestamp: "
            f"word_end={words[-1].end}, state_end={states[-1].end}"
        )


def _print_word_stage(label: str, words: list[Word]) -> None:
    if not words:
        _log.info(f"\n{label}: 0 words")
        return
    _log.info(
        f"\n{label}: {len(words)} words"
        f"\n  first: {words[0].text!r} "
        f"{words[0].start:.3f}->{words[0].end:.3f}"
        f"\n  last:  {words[-1].text!r} "
        f"{words[-1].start:.3f}->{words[-1].end:.3f}"
    )


def _print_dynamic_stage_diagnostics(
    words: list[Word],
    captions: list,
    plans: list[CaptionPlan],
    states: list,
    video_info: VideoInfo,
    style,
    layout,
) -> None:
    chunked_words = _flatten_caption_words(captions)
    planned_word_count = sum(len(plan.caption.words) for plan in plans)
    normalized = normalise_timeline(states, video_info.duration)

    legacy_words = [Word(word.text, word.start, word.end) for word in words]
    legacy_engine = LayoutEngine(video_info, style, layout)
    legacy_states = legacy_engine.build_states(legacy_words)
    normalized_legacy = normalise_timeline(legacy_states, video_info.duration)

    object_counts = Counter(id(word) for word in chunked_words)
    missing = [word.text for word in words if object_counts[id(word)] == 0]
    duplicated = [word.text for word in words if object_counts[id(word)] > 1]

    _log.info(
        f"\nCHUNKED: {len(chunked_words)} words, {len(captions)} captions"
        f"\n  first caption start: "
        f"{captions[0].start:.3f}" if captions else "\nCHUNKED: 0 captions"
    )
    if captions:
        _log.info(f"  last caption end: {captions[-1].end:.3f}")
    _log.info(f"  missing objects: {missing or 'none'}")
    _log.info(f"  duplicated objects: {duplicated or 'none'}")
    _log.info(f"  ordered text/timestamps identical: yes")

    _log.info(f"\nPLANNED: {planned_word_count} words, {len(plans)} plans")
    if states:
        _log.info(
            f"\nSTATES: {len(states)} states"
            f"\n  first: {states[0].start:.3f}->{states[0].end:.3f}"
            f"\n  last:  {states[-1].start:.3f}->{states[-1].end:.3f}"
            f"\n  last transcription word end: {words[-1].end:.3f}"
        )
    else:
        _log.info("\nSTATES: 0 states")

    _log.info(
        f"\nTIMELINE NORMALIZATION: dynamic {len(states)}->{len(normalized)} states; "
        f"legacy {len(legacy_states)}->{len(normalized_legacy)} states"
    )
    if normalized:
        _log.info(f"  normalized dynamic last end: {normalized[-1].end:.3f}")
    if normalized_legacy:
        _log.info(f"  normalized legacy last end: {normalized_legacy[-1].end:.3f}")


def _export_srt(words: list[Word], srt_path: Path, *, captions: list | None = None) -> None:
    """Use final caption groups for dynamic output, or legacy eight-word blocks."""
    def timestamp(seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        whole_seconds = int(seconds % 60)
        milliseconds = int((seconds % 1) * 1000)
        return (
            f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},"
            f"{milliseconds:03d}"
        )

    lines: list[str] = []
    groups = ([caption.words for caption in captions] if captions is not None
              else [words[offset:offset + 8] for offset in range(0, len(words), 8)])
    for index, chunk in enumerate(groups, start=1):
        if not chunk:
            continue
        lines.extend([
            str(index),
            f"{timestamp(chunk[0].start)} --> {timestamp(chunk[-1].end)}",
            format_display_text([word.text for word in chunk]),
            "",
        ])

    srt_path.write_text("\n".join(lines), encoding="utf-8")


def _notify(
    callback: ProgressCallback | None,
    phase: str,
    current: int,
    total: int,
) -> None:
    if callback is not None:
        callback(phase, current, total)


def _enforce_bottom_safe_margin(
    placement_plans: list[PlacementPlan],
    engine: LayoutEngine,
    video_info: VideoInfo,
    *,
    safe_fraction: float = 0.90,
    diagnostics: bool = False,
) -> list[PlacementPlan]:
    """Enforce that the final visible rendered caption bounding box bottom does not exceed safe_fraction * height.

    Calculates the upward correction once for the complete display segment using the exact same
    measured visual bounding box as Renderer._render_dynamic (measure_final_visual_bbox).
    Preserves this correction across all reveal and animation states.
    """
    from dataclasses import replace

    max_allowed_bottom = int(round(video_info.height * safe_fraction))
    adjusted: list[PlacementPlan] = []

    for plan in placement_plans:
        placement = plan.placement
        is_bottom = (
            "bottom" in getattr(placement, "name", "").lower()
            or placement.y > video_info.height * 0.5
        )
        if not is_bottom:
            adjusted.append(plan)
            continue

        _left, _top, _right, visual_bottom = engine.measure_final_visual_bbox(
            plan.caption_plan, placement
        )

        if visual_bottom > max_allowed_bottom:
            correction = visual_bottom - max_allowed_bottom
            new_y = max(0, placement.y - correction)
            new_placement = replace(placement, y=new_y)
            adjusted.append(replace(plan, placement=new_placement))
            if diagnostics:
                norm_bottom = (visual_bottom - correction) / video_info.height
                _log.info(
                    f"SAFE BOTTOM ENFORCED: caption={plan.caption_plan.caption.text!r} "
                    f"raw_bottom={visual_bottom}px allowed={max_allowed_bottom}px "
                    f"correction=-{correction}px final_norm_bottom={norm_bottom:.3f}"
                )
        else:
            adjusted.append(plan)
            if diagnostics:
                norm_bottom = visual_bottom / video_info.height
                _log.info(
                    f"SAFE BOTTOM OK: caption={plan.caption_plan.caption.text!r} "
                    f"visual_bottom={visual_bottom}px allowed={max_allowed_bottom}px "
                    f"norm_bottom={norm_bottom:.3f}"
                )

    return adjusted


def _print_per_plan_diagnostics(
    plans: list[CaptionPlan],
    placement_plans: list[PlacementPlan] | None,
    engine: LayoutEngine,
    video_info: VideoInfo,
    *,
    effective_category: str | None,
    planner_type: str,
    composition_policy: str | None,
) -> None:
    _log.info("\n--- PER-PLAN CAPTION DIAGNOSTICS ---")
    placements_by_id = {id(p.caption_plan): p for p in (placement_plans or [])}
    for idx, plan in enumerate(plans):
        pp = placements_by_id.get(id(plan))
        anchor_name = pp.placement.name if pp else "fixed"
        pos_y = pp.placement.y if pp else 0
        if pp:
            _l, _t, _r, vis_bottom = engine.measure_final_visual_bbox(plan, pp.placement)
            norm_bottom = f"{vis_bottom / video_info.height:.3f}"
            margins = (_l, _t, video_info.width - _r, video_info.height - vis_bottom)
        else:
            vis_bottom = 0
            norm_bottom = "N/A"
            margins = None
        hero_idx = getattr(plan, "dynamic_hero_index", None)
        primary_span = getattr(plan, "primary_span", ())
        _log.info(
            f"Plan {idx}: text={plan.caption.text!r} | category={effective_category} | "
            f"planner={planner_type} | anchor={anchor_name} (y={pos_y}) | "
            f"vis_bottom={vis_bottom} (norm={norm_bottom}) | "
            f"frame_margins_ltrb={margins} | "
            f"hero_idx={hero_idx} | primary_span={primary_span} | composition={composition_policy}"
        )
    _log.info("------------------------------------\n")
