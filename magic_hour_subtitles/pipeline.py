"""End-to-end subtitle pipeline with optional content-aware enhancements."""

from __future__ import annotations

import tempfile
import time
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
from .compositor import compose
from .content_classification import (
    GenreFusion,
)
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
)
from .occlusion import OcclusionPlanner
from .placement import PlacementPlanner
from .pipeline_support import (
    _export_srt,
    _notify,
    _print_caption_diagnostics,
    _print_dynamic_stage_diagnostics,
    _print_occlusion_diagnostics,
    _print_placement_diagnostics,
    _print_word_stage,
    _release_gpu_cache,
    _representative_caption_states,
    _validate_caption_coverage,
    _validate_plan_coverage,
    _validate_state_coverage,
)
from .style_resolver import resolve_pipeline_style
from .style_profiles import PlacementPolicyType, resolve_style_profile
from .styles import apply_style_profile
from .semantic_genre import build_transcript_classifier
from .visual_genre import classify_video_visual
from .transcriber import transcribe
from .transcript_normalizer import normalize_transcript_words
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
    config, style_behavior = resolve_pipeline_style(config)
    profile = None
    content_classification = None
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

    speech_timing = (
        style_behavior.progressive_reveal
        and config.style.speech_anchored_reveal is not False
    )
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

    words = normalize_transcript_words(words)

    effective_category = config.content_category
    if effective_category is None and config.auto_classify_content:
        transcript_prediction = build_transcript_classifier(
            config.content_classifier_mode,
        ).classify(words)
        visual_prediction = classify_video_visual(input_path, video_info.duration)
        content_classification = GenreFusion().fuse(
            transcript_prediction,
            visual_prediction,
        )
        effective_category = content_classification.category
        if config.caption_diagnostics:
            for label, prediction in (("Transcript", transcript_prediction), ("Visual", visual_prediction)):
                print(f"\n{label}: genre={prediction.genre.value}, score={prediction.confidence:.3f}")
            print(
                "\nCONTENT CLASSIFICATION: "
                f"genre={content_classification.genre.value}, "
                f"category={content_classification.category.value}, "
                f"score={content_classification.confidence:.3f}"
            )
            if content_classification.evidence:
                print("EVIDENCE: " + ", ".join(content_classification.evidence))
            candidates = transcript_prediction.candidates
            if candidates:
                print(
                    "TOP GENRE CANDIDATES: "
                    + ", ".join(
                        f"{candidate.genre.value}={candidate.score:.3f}"
                        for candidate in candidates
                    )
                )

    if effective_category is not None:
        profile = resolve_style_profile(effective_category)
        if profile.placement_policy is not PlacementPolicyType.BOTTOM_CENTER_SAFE:
            raise ValueError(f"Placement policy not implemented: {profile.placement_policy.value}")
        # Static policy wins over spatial feature flags, without changing the
        # caller's config or any legacy style behavior. Layout owns geometry.
        config = replace(
            config,
            layout=replace(config.layout, position=profile.placement_policy.value),
            smart_placement=False,
            behind_subject=False,
        )

    if style_behavior.progressive_reveal and words:
        # Capitalize the first alphabetic character, preserving acronyms and
        # punctuation. Plan the opening highlight before measuring any caption.
        first = words[0].text
        for index, character in enumerate(first):
            if character.isalpha():
                first = first[:index] + character.upper() + first[index + 1:]
                break
        words = [replace(words[0], text=first), *words[1:]]
    analysis_options = (
        {"opening_word": words[0]}
        if style_behavior.progressive_reveal and words
        else {}
    )

    resolved_style, resolved_layout = resolve_visual_config(
        video_info,
        config.style,
        config.layout,
    )
    resolved_style = apply_style_profile(resolved_style, profile)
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
        if style_behavior.progressive_reveal and config.phrase_aware_chunking:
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
                **({"phrase_polish": True} if style_behavior.phrase_polish else {}),
            )
            if style_behavior.phrase_polish:
                captions = refine_phrase_boundaries(captions, portrait=portrait)
            if portrait or style_behavior.phrase_polish:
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
                    **({"max_words": 6} if style_behavior.phrase_polish else {}),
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
                if style_behavior.adaptive_placement:
                    planner_kwargs["person_safe_threshold"] = (
                        style_behavior.person_safe_threshold
                    )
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
        if style_behavior.progressive_reveal:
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
            style_profile=profile,
            content_classification=content_classification,
        ))

    return output_path
