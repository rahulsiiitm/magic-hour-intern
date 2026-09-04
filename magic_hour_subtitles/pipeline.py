"""End-to-end subtitle pipeline with optional content-aware enhancements."""

from __future__ import annotations

import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Callable

from .caption_analysis import analyze_captions
from .caption_chunker import (
    chunk_words,
    fit_captions_to_line_limit,
    merge_micro_captions,
    refine_phrase_boundaries,
)
from .compositor import _normalise_timeline, compose
from .display_text import format_display_text
from .ffmpeg import extract_audio, get_video_info
from .forced_alignment import align_words
from .layout import (
    LayoutEngine,
    is_portrait,
    resolve_caption_style,
    resolve_visual_config,
)
from .models import (
    CaptionPlan,
    FrameAnalysis,
    OcclusionDecision,
    PipelineConfig,
    PipelineDiagnostics,
    PlacementPlan,
    VideoInfo,
    Word,
)
from .occlusion import OcclusionPlanner
from .placement import HEAD_SAFE_THRESHOLD, PlacementPlanner
from .transcriber import transcribe
from .vision import VisionAnalyzer


ProgressCallback = Callable[[str, int, int], None]
DiagnosticsCallback = Callable[[PipelineDiagnostics], None]


def run_pipeline(
    config: PipelineConfig,
    *,
    video_info: VideoInfo | None = None,
    progress_callback: ProgressCallback | None = None,
    diagnostics_callback: DiagnosticsCallback | None = None,
) -> Path:
    """Run the configured pipeline and return the final captioned MP4 path."""
    pipeline_started = time.perf_counter()
    if config.style_v3 or config.style.style_v3:
        config = replace(config, style_v3=True, style_v2=False, style_v1=False,
                         style=replace(config.style, style_v3=True, style_v2=False, style_v1=False),
                         dynamic_captions=True, smart_placement=True, behind_subject=False)
    elif config.style_v2 or config.style.style_v2:
        # Resolve locally so callers and all legacy/V1 configurations stay intact.
        config = replace(config, style_v2=True, style_v1=False,
                         style=replace(config.style, style_v2=True, style_v1=False),
                         dynamic_captions=True, behind_subject=False)
    input_path = Path(config.input_video)
    output_path = Path(config.output_video)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output video paths must be different.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if video_info is None:
        _notify(progress_callback, "Reading video metadata", 0, 1)
        video_info = get_video_info(input_path)
        _notify(progress_callback, "Reading video metadata", 1, 1)

    speech_timing = config.style_v3 and config.style.speech_anchored_reveal is not False
    with tempfile.TemporaryDirectory(prefix="magic_hour_subtitles_") as tmp:
        if speech_timing:
            # PyAV decodes the original audio directly. Re-encoding to MP3
            # changes acoustic boundaries and can move ASR words into pauses.
            audio_path = input_path
        else:
            audio_path = Path(tmp) / "audio.mp3"
            _notify(progress_callback, "Extracting audio", 0, 1)
            extract_audio(input_path, audio_path)
            _notify(progress_callback, "Extracting audio", 1, 1)

        _notify(progress_callback, "Transcribing with faster-whisper", 0, 1)
        words = transcribe(
            audio_path,
            language=config.language,
            prompt=config.whisper_prompt,
            model_size=config.whisper_model,
            device=config.whisper_device,
            compute_type=config.whisper_compute_type,
            cpu_model_size=config.cpu_model,
            **({"speech_timing": True} if speech_timing else {}),
        )
        _notify(progress_callback, "Transcribing with faster-whisper", 1, 1)

    if config.caption_diagnostics:
        _print_word_stage("TRANSCRIBED", words)

    if config.transcript_path and words:
        from .transcript_align import align_to_script

        _notify(progress_callback, "Aligning to transcript", 0, 1)
        words = align_to_script(words, config.transcript_path)
        _notify(progress_callback, "Aligning to transcript", 1, 1)

    if speech_timing and words:
        _notify(progress_callback, "Aligning words to audio", 0, 1)
        words = align_words(input_path, words, language=config.language)
        _notify(progress_callback, "Aligning words to audio", 1, 1)

    if config.style_v3 and words:
        # Capitalize the first alphabetic character, preserving acronyms and
        # punctuation. Plan the opening highlight before measuring any caption.
        first = words[0].text
        for index, character in enumerate(first):
            if character.isalpha():
                first = first[:index] + character.upper() + first[index + 1:]
                break
        words = [replace(words[0], text=first), *words[1:]]
    analysis_options = {"opening_word": words[0]} if config.style_v3 and words else {}

    if config.style_v1:
        config = replace(config, style=replace(config.style, style_v1=True))

    resolved_style, resolved_layout = resolve_visual_config(
        video_info,
        config.style,
        config.layout,
    )
    portrait = is_portrait(video_info)
    if config.caption_diagnostics:
        print(
            f"\nVIDEO ASPECT RATIO: {'portrait' if portrait else 'landscape'} "
            f"({video_info.width}x{video_info.height})"
            f"\nRESOLVED FONT SIZE: {resolved_style.font_size}px"
            f"\nRESOLVED OUTLINE WIDTH: {resolved_style.outline_width}px"
            f"\nRESOLVED SHADOW OFFSET: {resolved_style.shadow_offset}px"
            f"\nRESOLVED MAX CAPTION LINES: {resolved_layout.max_lines}"
        )

    engine = LayoutEngine(video_info, resolved_style, resolved_layout)
    _notify(progress_callback, "Calculating layout", 0, 1)
    analyses: list[FrameAnalysis] = []
    captions = []
    plans: list[CaptionPlan] = []
    placement_plans: list[PlacementPlan] = []
    occlusion_decisions: list[OcclusionDecision] = []
    if config.dynamic_captions or config.smart_placement or config.behind_subject:
        if resolved_style.style_v3 and getattr(config, 'phrase_aware_chunking', False):
            # PHRASE_AWARE_CHUNKING_V2: global DP optimisation.
            from .caption_chunker_v2 import phrase_chunk_words
            line_count = lambda caption: engine.dynamic_line_count(
                analyze_captions([caption], **analysis_options)[0]
            )
            captions = phrase_chunk_words(
                words,
                portrait=portrait,
                measure_width=engine.measure_words_width,
                safe_width=float(engine.area_width),
                line_count=line_count,
                max_lines=resolved_layout.max_lines,
            )
            captions = fit_captions_to_line_limit(
                captions,
                max_lines=resolved_layout.max_lines,
                line_count=line_count,
            )
        else:
            captions = chunk_words(
                words, portrait=portrait,
                **({"phrase_polish": True} if (resolved_style.style_v2 or resolved_style.style_v3) else {}),
            )
            if (resolved_style.style_v2 or resolved_style.style_v3):
                captions = refine_phrase_boundaries(captions, portrait=portrait)
            if portrait or resolved_style.style_v2 or resolved_style.style_v3:
                line_count = lambda caption: engine.dynamic_line_count(
                    analyze_captions([caption], **analysis_options)[0]
                )
                captions = fit_captions_to_line_limit(
                    captions,
                    max_lines=resolved_layout.max_lines,
                    line_count=line_count,
                )
                captions = merge_micro_captions(
                    captions,
                    line_count=line_count,
                    max_lines=resolved_layout.max_lines,
                    **({"max_words": 6} if (resolved_style.style_v2 or resolved_style.style_v3) else {}),
                )
        _validate_caption_coverage(words, captions)
        plans = analyze_captions(captions, **analysis_options)
        if portrait:
            plans = [
                replace(
                    plan,
                    style=resolve_caption_style(video_info, plan.style),
                )
                if isinstance(plan, CaptionPlan)
                else plan
                for plan in plans
            ]
        _validate_plan_coverage(words, plans)
        vision_summary: tuple[str, int, float] | None = None
        if (config.smart_placement or config.behind_subject) and plans:
            _notify(progress_callback, "Analyzing video frames", 0, 1)
            try:
                _release_gpu_cache()
                analyzer = VisionAnalyzer(config.vision)
                analyses = analyzer.analyze(input_path, video_info)
                planner_kwargs = {"hysteresis": config.vision.hysteresis}
                if resolved_style.style_v3:
                    from .styles import MAGIC_HOUR_STYLE_V3
                    planner_kwargs["person_safe_threshold"] = MAGIC_HOUR_STYLE_V3.person_safe_threshold
                    planner_kwargs["adaptive"] = True
                    planner_kwargs["reveal_offset"] = max(0, resolved_style.perceptual_word_offset_ms) / 1000.0
                planner = PlacementPlanner(
                    video_info,
                    resolved_layout,
                    **planner_kwargs,
                )
                caption_sizes = [
                    engine.measure_dynamic_caption(plan) for plan in plans
                ]
                placement_plans = planner.plan(plans, analyses, caption_sizes)
                vision_summary = (
                    analyzer.device,
                    len(analyses),
                    analyzer.elapsed_seconds,
                )
            except Exception as exc:
                print(
                    "\nSmart placement unavailable; using fixed caption position: "
                    f"{exc}"
                )
            finally:
                _notify(progress_callback, "Analyzing video frames", 1, 1)

        if placement_plans:
            states = engine.build_dynamic_states(plans, placement_plans)
        else:
            states = engine.build_dynamic_states(plans)
        if resolved_style.style_v3:
            _validate_state_coverage(words, states, progressive=True)
        else:
            _validate_state_coverage(words, states)
        if config.behind_subject and analyses and placement_plans:
            try:
                representative_states = _representative_caption_states(
                    plans,
                    states,
                )
                occlusion_decisions = OcclusionPlanner(
                    video_info,
                    resolved_style,
                    analyses,
                    min_overlap=config.behind_subject_min_overlap,
                    max_occlusion=config.behind_subject_max_occlusion,
                ).plan(placement_plans, representative_states)
            except Exception as exc:
                print(
                    "\nBehind-subject decisions unavailable; "
                    f"using normal captions: {exc}"
                )
        if config.caption_diagnostics:
            _print_dynamic_stage_diagnostics(
                words,
                captions,
                plans,
                states,
                video_info,
                resolved_style,
                resolved_layout,
            )
            _print_caption_diagnostics(plans)
            if vision_summary is not None:
                device, frame_count, elapsed = vision_summary
                print(
                    f"\nVISION: device={device}, analyzed_frames={frame_count}, "
                    f"analyzed_masks={frame_count}, elapsed={elapsed:.2f}s"
                )
                _print_placement_diagnostics(placement_plans)
            if config.behind_subject:
                _print_occlusion_diagnostics(
                    plans,
                    placement_plans,
                    occlusion_decisions,
                )
    else:
        states = engine.build_states(words)
    _notify(progress_callback, "Calculating layout", 1, 1)

    compose_kwargs = dict(
        source_video=input_path,
        output_path=output_path,
        states=states,
        video_info=video_info,
        style=resolved_style,
        progress_callback=progress_callback,
    )
    if config.behind_subject:
        compose_kwargs.update({
            "behind_subject": True,
            "frame_analyses": analyses,
            "occlusion_decisions": occlusion_decisions,
            "mask_dilate": config.behind_subject_mask_dilate,
            "mask_blur": config.behind_subject_mask_blur,
        })
    compose(**compose_kwargs)

    if config.caption_diagnostics:
        print(
            f"\nTOTAL PROCESSING TIME: "
            f"{time.perf_counter() - pipeline_started:.2f}s"
        )

    if config.export_srt:
        _export_srt(words, output_path.with_suffix(".srt"), captions=captions if plans else None)

    if diagnostics_callback is not None:
        diagnostics_callback(PipelineDiagnostics(
            video_info=video_info,
            words=tuple(words),
            caption_plans=tuple(plans),
            placement_plans=tuple(placement_plans),
            occlusion_decisions=tuple(occlusion_decisions),
            resolved_style=resolved_style,
            resolved_layout=resolved_layout,
            processing_seconds=time.perf_counter() - pipeline_started,
        ))

    return output_path


def _print_caption_diagnostics(plans: list[CaptionPlan]) -> None:
    for plan in plans:
        expressions = [
            f"{word} -> {expression.value}"
            for word, expression in plan.expressions
        ]
        print(
            "\nCaption: " + repr(plan.caption.text)
            + f"\nTone: {plan.tone.value}"
            + f"\nKeywords: {plan.keywords}"
            + f"\nExpressions: {expressions}"
            + f"\nStart/end: {plan.caption.start:.3f} -> {plan.caption.end:.3f}"
        )


def _print_placement_diagnostics(plans: list[PlacementPlan]) -> None:
    for plan in plans:
        print(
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
    return (
        f"\nPlacement: {plan.placement.name}"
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
            print(
                "\nCaption: " + repr(plan.caption.text)
                + _placement_diagnostic_text(placement)
                + "\nOcclusion evaluated at chosen placement: yes"
                + "\nText occlusion: 0.000"
                + "\nBehind subject: no"
                + "\nOpportunity score: 0.000"
                + "\nOcclusion reason: mask or decision unavailable"
            )
            continue
        enabled_count += int(decision.enabled)
        print(
            "\nCaption: " + repr(decision.caption_plan.caption.text)
            + _placement_diagnostic_text(placement)
            + f"\nPerson overlap: {decision.person_overlap:.3f}"
            + f"\nForeground overlap: {decision.foreground_overlap:.3f}"
            + f"\nForeground type: {decision.foreground_type}"
            + "\nOcclusion evaluated at chosen placement: yes"
            + f"\nOcclusion head overlap: {decision.head_overlap:.3f}"
            + "\nOcclusion head safe: "
            + ("yes" if decision.head_safe else "no")
            + f"\nText occlusion: {decision.caption_occlusion:.3f}"
            + "\nBehind subject: " + ("yes" if decision.enabled else "no")
            + f"\nOpportunity score: {decision.opportunity_score:.3f}"
            + f"\nOcclusion reason: {decision.reason}"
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
    print(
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
    except ImportError:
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
        # Coincident arrivals share one visible state; zero-length tail tokens
        # cannot extend the chunk. Keep the old count invariant for older styles.
        timed_words = [word for word in words if word.end > word.start]
        if timed_words:
            assert states, "Progressive layout produced no states for timed words."
            assert len(states) >= len({word.start for word in timed_words})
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
        print(f"\n{label}: 0 words")
        return
    print(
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
    normalized = _normalise_timeline(states, video_info.duration)

    legacy_words = [Word(word.text, word.start, word.end) for word in words]
    legacy_engine = LayoutEngine(video_info, style, layout)
    legacy_states = legacy_engine.build_states(legacy_words)
    normalized_legacy = _normalise_timeline(legacy_states, video_info.duration)

    object_counts = Counter(id(word) for word in chunked_words)
    missing = [word.text for word in words if object_counts[id(word)] == 0]
    duplicated = [word.text for word in words if object_counts[id(word)] > 1]

    print(
        f"\nCHUNKED: {len(chunked_words)} words, {len(captions)} captions"
        f"\n  first caption start: "
        f"{captions[0].start:.3f}" if captions else "\nCHUNKED: 0 captions"
    )
    if captions:
        print(f"  last caption end: {captions[-1].end:.3f}")
    print(f"  missing objects: {missing or 'none'}")
    print(f"  duplicated objects: {duplicated or 'none'}")
    print(f"  ordered text/timestamps identical: yes")

    print(f"\nPLANNED: {planned_word_count} words, {len(plans)} plans")
    if states:
        print(
            f"\nSTATES: {len(states)} states"
            f"\n  first: {states[0].start:.3f}->{states[0].end:.3f}"
            f"\n  last:  {states[-1].start:.3f}->{states[-1].end:.3f}"
            f"\n  last transcription word end: {words[-1].end:.3f}"
        )
    else:
        print("\nSTATES: 0 states")

    print(
        f"\nTIMELINE NORMALIZATION: dynamic {len(states)}->{len(normalized)} states; "
        f"legacy {len(legacy_states)}->{len(normalized_legacy)} states"
    )
    if normalized:
        print(f"  normalized dynamic last end: {normalized[-1].end:.3f}")
    if normalized_legacy:
        print(f"  normalized legacy last end: {normalized_legacy[-1].end:.3f}")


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
